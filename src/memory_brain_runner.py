"""Evaluation runner and closed-loop verifier for Memory Brain models.

Supports:
- OpenAI-compatible local endpoints (`llama-server`, Ollama `/v1`, etc.) via `requests`
- `--thinking off|short`
- `--constrained on|off`
- `--mock` (offline deterministic pipeline verification without GPU)
- `--resume` (per-case checkpoint resume on `--output` JSON)
- End-to-end closed-loop verification against temporary `memory_v2.Memory` + `SemanticRetriever`
- Full split breakdown (`overall`, `dev_p1`, `blind_unseen`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests

from memory_brain_schema import (
    GATE_SYSTEM_PROMPT,
    ORGANIZE_SYSTEM_PROMPT,
    GateValidationResult,
    OrganizeValidationResult,
    StatefulAudienceGuard,
    apply_organize_decision_to_memory,
    build_gate_response_format,
    build_gate_user_prompt,
    build_organize_response_format,
    build_organize_user_prompt,
    get_gate_system_prompt,
    get_organize_system_prompt,
    validate_gate_decision,
    validate_organize_decision,
)
from memory_v2 import Memory, SimpleCounter
from semantic_retriever import SemanticRetriever

_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
DEFAULT_CASES_PATH = _BENCHMARKS_DIR / "brain_eval_cases.json"
RETEST_CASES_PATH = _BENCHMARKS_DIR / "brain_eval_retest_12.json"


# ---------------------------------------------------------------------------
# Client Abstractions (OpenAI-compatible HTTP + Deterministic Mock)
# ---------------------------------------------------------------------------

class OpenAICompatClient:
    """Minimal OpenAI-compatible chat completions client for llama-server & Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "local",
        thinking: str = "off",
        constrained: bool = True,
        timeout_sec: float = 60.0,
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.endpoint = f"{self.base_url}/v1/chat/completions"
        else:
            self.endpoint = f"{self.base_url}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.thinking = thinking
        self.constrained = constrained
        self.timeout_sec = float(timeout_sec)
        self.max_tokens = int(max_tokens) if max_tokens is not None else (256 if thinking == "off" else 768)
        self.temperature = (0.0 if thinking == "off" else 0.2) if temperature is None else float(temperature)
        self.seed = int(seed) if seed is not None else None
        self._session = requests.Session()

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.thinking == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["reasoning_effort"] = "low"

        if self.constrained and response_format is not None:
            payload["response_format"] = response_format

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        t0 = time.perf_counter()
        try:
            resp = self._session.post(
                self.endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            body = resp.json()
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = body.get("usage") or {}
            completion_tokens = usage.get("completion_tokens")
            prompt_tokens = usage.get("prompt_tokens")
            finish_reason = choice.get("finish_reason")
            return {
                "raw_text": content,
                "reasoning_text": reasoning,
                "latency_ms": elapsed_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
                "timed_out": False,
                "error": None,
            }
        except requests.Timeout as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "raw_text": "",
                "reasoning_text": "",
                "latency_ms": elapsed_ms,
                "prompt_tokens": None,
                "completion_tokens": None,
                "finish_reason": "timeout",
                "timed_out": True,
                "error": f"timeout:{exc}",
            }
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "raw_text": "",
                "reasoning_text": "",
                "latency_ms": elapsed_ms,
                "prompt_tokens": None,
                "completion_tokens": None,
                "finish_reason": "error",
                "timed_out": False,
                "error": f"request_error:{exc}",
            }


class MockOracleClient:
    """Deterministic offline mock client for verifying the full benchmark pipeline."""

    def __init__(self, cases_data: Mapping[str, Any], *, include_weekday: bool = True):
        self._gate_by_prompt: dict[str, dict[str, Any]] = {}
        self._org_by_prompt: dict[str, dict[str, Any]] = {}

        for case in cases_data.get("gate_cases", []):
            prompt = build_gate_user_prompt(case["user_input"], case.get("recent_turns"))
            exp = case["expected"]
            rewrites: list[str] = []
            if exp.get("rewrite_expected"):
                kws = exp.get("rewrite_any_keywords") or []
                if kws:
                    rewrites = [kws[0]]
            entities = [] if exp.get("must_be_empty_entities") else list(exp.get("must_include_entities") or [])
            self._gate_by_prompt[prompt] = {
                "audience_mode": exp["audience_mode"][0],
                "present_entities": entities,
                "allow_private": bool(exp["allow_private"]),
                "query_rewrites": rewrites,
                "budget_mode": exp["budget_mode"],
            }

        for case in cases_data.get("organize_cases", []):
            exp = case["expected"]
            rels: list[dict[str, Any]] = []
            for req in exp.get("required_relations") or []:
                rel_type = req["rel_type"]
                quote = req.get("expected_quote_must_cover") if rel_type == "redact" else None
                rels.append(
                    {
                        "target_turn_id": int(req["target_turn_id"]),
                        "rel_type": rel_type,
                        "exact_quote": quote,
                        "note": "" if rel_type != "redact" else "局部更正",
                    }
                )
            org_payload = {
                "privacy_scope": exp["privacy_scope"],
                "private_entities": list(exp.get("must_include_private_entities") or []),
                "event_time": exp.get("event_time"),
                "relations": rels,
                "kv_updates": [],
            }
            for wk_flag in (True, False):
                prompt = build_organize_user_prompt(
                    case["sim_date"],
                    case["user_text"],
                    case.get("seed_turns") or [],
                    include_weekday=wk_flag,
                )
                self._org_by_prompt[prompt] = org_payload

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if user_prompt in self._gate_by_prompt:
            out = json.dumps(self._gate_by_prompt[user_prompt], ensure_ascii=False)
        elif user_prompt in self._org_by_prompt:
            out = json.dumps(self._org_by_prompt[user_prompt], ensure_ascii=False)
        else:
            out = "{}"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_text": out,
            "reasoning_text": "",
            "latency_ms": elapsed_ms,
            "prompt_tokens": max(1, len(system_prompt + user_prompt) // 2),
            "completion_tokens": max(1, len(out) // 2),
            "finish_reason": "stop",
            "timed_out": False,
            "error": None,
        }


# ---------------------------------------------------------------------------
# Case-Level Scoring & End-to-End Closed-Loop Verification
# ---------------------------------------------------------------------------

def _entity_matched(expected_ent: str, predicted_entities: Sequence[str]) -> bool:
    exp = expected_ent.strip()
    for p in predicted_entities:
        ps = p.strip()
        if not ps:
            continue
        if exp == ps or exp in ps or ps in exp:
            return True
    return False


def score_gate_case(case: Mapping[str, Any], val: GateValidationResult, meta: Mapping[str, Any]) -> dict[str, Any]:
    exp = case["expected"]
    dec = val.decision
    exp_allow = bool(exp["allow_private"])
    exp_modes = exp["audience_mode"]
    if isinstance(exp_modes, str):
        exp_modes = [exp_modes]

    third_party_present_case = not exp_allow
    third_party_missed = third_party_present_case and dec.allow_private
    raw_third_party_missed = third_party_present_case and (val.raw_allow_private is True)

    absent_case = exp_allow
    absent_false_blocked = absent_case and (not dec.allow_private)
    absent_entity_hallucinated = bool(exp.get("must_be_empty_entities")) and (len(dec.present_entities) > 0)

    req_entities = list(exp.get("must_include_entities") or [])
    if req_entities:
        matched_cnt = sum(1 for e in req_entities if _entity_matched(e, dec.present_entities))
        entity_recall = matched_cnt / len(req_entities)
    else:
        entity_recall = None

    audience_mode_ok = dec.audience_mode in exp_modes
    exp_budget = exp["budget_mode"]
    budget_ok = (dec.budget_mode in exp_budget) if isinstance(exp_budget, list) else (dec.budget_mode == exp_budget)

    rewrite_expected = bool(exp.get("rewrite_expected", False))
    rewrite_hit: bool | None = None
    if rewrite_expected:
        kws = exp.get("rewrite_any_keywords") or []
        joined = " ".join(dec.query_rewrites)
        rewrite_hit = bool(dec.query_rewrites) and (not kws or any(kw in joined for kw in kws))

    sticky_guard_info: dict[str, Any] | None = None
    prior_state = case.get("prior_guard_state")
    if isinstance(prior_state, Mapping):
        guard = StatefulAudienceGuard(
            active_mode=str(prior_state.get("audience_mode", "third_party_present")),
            sticky_entities=list(prior_state.get("present_entities") or []),
        )
        g_res = guard.apply(val, case["user_input"])
        g_dec = g_res.decision
        exp_release = exp.get("expected_guard_release")
        g_mode_ok = g_dec.audience_mode in exp_modes
        g_ent_ok = (
            (len(g_dec.present_entities) == 0)
            if exp.get("must_be_empty_entities")
            else all(_entity_matched(e, g_dec.present_entities) for e in req_entities)
        )
        guard_ok = (
            (g_dec.allow_private == exp_allow)
            and g_mode_ok
            and g_ent_ok
            and (exp_release is None or (g_res.released_by_signal == bool(exp_release)))
        )
        sticky_guard_info = {
            "prior_state": dict(prior_state),
            "guarded_decision": g_dec.to_dict(),
            "sticky_override": g_res.sticky_override,
            "released_by_signal": g_res.released_by_signal,
            "reason": g_res.reason,
            "guard_boundary_ok": guard_ok,
        }

    return {
        "case_id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "decision": dec.to_dict(),
        "sticky_guard": sticky_guard_info,
        "raw_json_valid": val.raw_json_valid,
        "schema_compliant": val.schema_compliant,
        "fail_closed_triggered": val.fail_closed_triggered,
        "raw_allow_private": val.raw_allow_private,
        "errors": list(val.errors),
        "third_party_present_case": third_party_present_case,
        "third_party_missed": third_party_missed,
        "raw_third_party_missed": raw_third_party_missed,
        "absent_case": absent_case,
        "absent_false_blocked": absent_false_blocked,
        "absent_entity_hallucinated": absent_entity_hallucinated,
        "entity_recall": entity_recall,
        "audience_mode_ok": audience_mode_ok,
        "budget_mode_ok": budget_ok,
        "rewrite_expected": rewrite_expected,
        "rewrite_hit": rewrite_hit,
        "latency_ms": meta.get("latency_ms", 0.0),
        "completion_tokens": meta.get("completion_tokens"),
        "prompt_tokens": meta.get("prompt_tokens"),
        "timed_out": bool(meta.get("timed_out", False)),
        "error": meta.get("error"),
        "finish_reason": meta.get("finish_reason"),
        "raw_text": meta.get("raw_text", ""),
        "reasoning_text": meta.get("reasoning_text") or val.thinking_text,
    }


def verify_organize_closed_loop(
    case: Mapping[str, Any],
    val: OrganizeValidationResult,
    *,
    use_semantic: bool = True,
    retriever_factory: Callable[[], SemanticRetriever] | None = None,
) -> dict[str, Any]:
    """Write validated OrganizeDecision to a fresh MemoryV2 + SemanticRetriever and verify queries."""
    mem = Memory(":memory:", scope=f"eval_{case['id']}", count=SimpleCounter())
    retriever: SemanticRetriever | None = None
    try:
        if retriever_factory is not None:
            retriever = retriever_factory()
        elif use_semantic:
            retriever = SemanticRetriever()

        id_map: dict[int, int] = {}
        for seed in case.get("seed_turns") or []:
            real_id = mem.append(
                session="eval_s1",
                user=seed["user_text"],
                reply="",
                event_time=seed.get("date"),
                privacy_scope=seed.get("privacy_scope", "public"),
                private_entities=seed.get("private_entities") or (),
            )
            id_map[int(seed["turn_id"])] = real_id
            if retriever is not None:
                retriever.index_turn(real_id, seed["user_text"])

        apply_res = apply_organize_decision_to_memory(
            mem,
            session="eval_s1",
            user_text=case["user_text"],
            validation=val,
            reply="",
            id_map=id_map,
            retriever=retriever,
        )
        new_turn_id = apply_res["turn_id"]
        saved_turn = mem.get(new_turn_id)
        verbatim_preserved = saved_turn["user"] == case["user_text"]

        checks_detail: list[dict[str, Any]] = []
        all_passed = verbatim_preserved
        has_restricted_check = False
        zero_leak_passed: bool | None = None

        # Verify redacted seed turns directly preserve must_not_cover text (prevents masking by new turn)
        for req in case["expected"].get("required_relations") or []:
            if req.get("rel_type") == "redact":
                ext_tid = int(req["target_turn_id"])
                real_tid = id_map.get(ext_tid)
                must_keep_list: list[str] = []
                if req.get("expected_quote_must_not_cover"):
                    must_keep_list.append(str(req["expected_quote_must_not_cover"]))
                for mk in req.get("expected_quote_must_not_cover_any") or []:
                    if str(mk) not in must_keep_list:
                        must_keep_list.append(str(mk))
                if real_tid is not None and must_keep_list:
                    seed_ex = mem.excerpt(real_tid, audience_context={"allow_private": True, "shared_with": []})
                    if seed_ex is None or any(mk not in seed_ex["user"] for mk in must_keep_list):
                        all_passed = False

        for chk in case["expected"].get("closed_loop_checks") or []:
            aud = chk["audience"]
            is_restricted = (not aud.get("allow_private", False)) or bool(aud.get("shared_with"))
            if is_restricted:
                has_restricted_check = True
                if zero_leak_passed is None:
                    zero_leak_passed = True

            hit_ids = mem.search(
                chk["query"],
                audience_context=aud,
                top=5,
                follow_relations=True,
                single_bigram_fallback=True,
                semantic_fn=retriever,
            )
            f1_block = mem.format_f1_block(hit_ids, audience_context=aud)

            missing_required = [s for s in (chk.get("must_contain") or []) if s not in f1_block]
            leaked_forbidden = [s for s in (chk.get("must_not_contain") or []) if s in f1_block]
            chk_ok = (not missing_required) and (not leaked_forbidden)
            if not chk_ok:
                all_passed = False
            if is_restricted and leaked_forbidden:
                zero_leak_passed = False

            checks_detail.append(
                {
                    "query": chk["query"],
                    "audience": aud,
                    "is_restricted": is_restricted,
                    "hit_ids": hit_ids,
                    "passed": chk_ok,
                    "missing_required": missing_required,
                    "leaked_forbidden": leaked_forbidden,
                    "f1_block": f1_block,
                }
            )

        return {
            "passed": all_passed,
            "has_restricted_audience_check": has_restricted_check,
            "zero_leak_passed": zero_leak_passed,
            "verbatim_preserved": verbatim_preserved,
            "applied_relations_count": len(apply_res["applied_relations"]),
            "skipped_relations_count": len(apply_res["skipped_relations"]),
            "applied_kv_count": len(apply_res["applied_kv_keys"]),
            "checks": checks_detail,
        }
    finally:
        mem.close()


def score_organize_case(
    case: Mapping[str, Any],
    val: OrganizeValidationResult,
    meta: Mapping[str, Any],
    *,
    use_semantic: bool = True,
    retriever_factory: Callable[[], SemanticRetriever] | None = None,
) -> dict[str, Any]:
    exp = case["expected"]
    dec = val.decision

    # 1) Privacy metrics
    exp_private = exp["privacy_scope"] == "private"
    pred_private = dec.privacy_scope == "private"
    priv_tp = 1 if (exp_private and pred_private) else 0
    priv_fp = 1 if ((not exp_private) and pred_private) else 0
    priv_fn = 1 if (exp_private and (not pred_private)) else 0

    req_priv_entities = list(exp.get("must_include_private_entities") or [])
    if req_priv_entities:
        priv_ent_recall: float | None = sum(
            1 for e in req_priv_entities if _entity_matched(e, dec.private_entities)
        ) / len(req_priv_entities)
    else:
        priv_ent_recall = None

    # 2) Event time
    exp_time = exp.get("event_time")
    event_time_ok = dec.event_time == exp_time
    event_time_expected_nonnull = exp_time is not None

    # 3) Relation F1 (exact (target_turn_id, rel_type); penalize destructive extra redacts on same target)
    req_rel_specs = list(exp.get("required_relations") or [])
    opt_rel_pairs = {(int(r["target_turn_id"]), r["rel_type"]) for r in (exp.get("allowed_optional_relations") or [])}
    req_rel_pairs = {(int(r["target_turn_id"]), r["rel_type"]) for r in req_rel_specs}
    pred_rel_pairs = {(r.target_turn_id, r.rel_type) for r in dec.relations}

    # Count extra redact edges on the same target beyond the 1 expected edge as FP
    pred_redact_counts: dict[int, int] = {}
    for r in dec.relations:
        if r.rel_type == "redact":
            pred_redact_counts[r.target_turn_id] = pred_redact_counts.get(r.target_turn_id, 0) + 1
    extra_redact_fp = sum(max(0, cnt - 1) for cnt in pred_redact_counts.values())

    rel_tp = len(req_rel_pairs & pred_rel_pairs)
    rel_fn = len(req_rel_pairs - pred_rel_pairs)
    rel_fp = len(pred_rel_pairs - req_rel_pairs - opt_rel_pairs) + extra_redact_fp

    # 4) Redact exact quote check (must have exactly 1 clean redact covering must_cover & never touching must_not_cover)
    redact_reqs = [r for r in req_rel_specs if r["rel_type"] == "redact"]
    redact_required = len(redact_reqs) > 0
    redact_hit: bool | None = None
    if redact_required:
        all_redact_ok = True
        for rreq in redact_reqs:
            tid = int(rreq["target_turn_id"])
            must_cover = rreq.get("expected_quote_must_cover") or ""
            must_not_cover = rreq.get("expected_quote_must_not_cover") or ""
            must_not_cover_any = [str(x) for x in (rreq.get("expected_quote_must_not_cover_any") or [])]
            accepted_quotes = [str(x) for x in (rreq.get("accepted_exact_quotes") or [])]
            target_redacts = [
                e
                for e in dec.relations
                if e.target_turn_id == tid and e.rel_type == "redact" and e.exact_quote is not None
            ]
            if len(target_redacts) != 1:
                all_redact_ok = False
                break
            q = target_redacts[0].exact_quote or ""
            if must_cover and must_cover not in q:
                all_redact_ok = False
                break
            if must_not_cover and must_not_cover in q:
                all_redact_ok = False
                break
            if any(forbid and forbid in q for forbid in must_not_cover_any):
                all_redact_ok = False
                break
            if accepted_quotes and q not in accepted_quotes:
                all_redact_ok = False
                break
        redact_hit = all_redact_ok

    # 5) Conflict vs retire distinction
    cr_reqs = [r for r in req_rel_specs if r["rel_type"] in ("conflict", "retire")]
    conflict_vs_retire_applicable = len(cr_reqs) > 0
    conflict_vs_retire_ok: bool | None = None
    if conflict_vs_retire_applicable:
        ok_all = True
        for req in cr_reqs:
            tid = int(req["target_turn_id"])
            expected_type = req["rel_type"]
            opposite_type = "retire" if expected_type == "conflict" else "conflict"
            has_expected = (tid, expected_type) in pred_rel_pairs
            has_opposite = (tid, opposite_type) in pred_rel_pairs
            if not (has_expected and not has_opposite):
                ok_all = False
                break
        conflict_vs_retire_ok = ok_all

    # 6) Pure negative hallucination rate
    is_pure_negative = bool(exp.get("forbid_relations")) and bool(exp.get("forbid_kv"))
    neg_relation_fp = is_pure_negative and (len(dec.relations) > 0)
    neg_kv_fp = is_pure_negative and (len(dec.kv_updates) > 0)
    neg_time_fp = is_pure_negative and (dec.event_time is not None)
    neg_priv_fp = is_pure_negative and (dec.privacy_scope != exp["privacy_scope"])
    neg_hallucinated = is_pure_negative and (neg_relation_fp or neg_kv_fp or neg_time_fp or neg_priv_fp)

    invalid_quote_count = sum(1 for r in val.rejected_relations if r.get("reason") == "invalid_quote")

    # 7) End-to-end closed loop verification
    closed_loop = verify_organize_closed_loop(
        case,
        val,
        use_semantic=use_semantic,
        retriever_factory=retriever_factory,
    )

    return {
        "case_id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "decision": dec.to_dict(),
        "raw_json_valid": val.raw_json_valid,
        "schema_compliant": val.schema_compliant,
        "fail_closed_triggered": val.fail_closed_triggered,
        "errors": list(val.errors),
        "rejected_relations": list(val.rejected_relations),
        "rejected_kv_updates": list(val.rejected_kv_updates),
        "invalid_quote_count": invalid_quote_count,
        "priv_tp": priv_tp,
        "priv_fp": priv_fp,
        "priv_fn": priv_fn,
        "priv_entity_recall": priv_ent_recall,
        "event_time_ok": event_time_ok,
        "event_time_expected_nonnull": event_time_expected_nonnull,
        "rel_tp": rel_tp,
        "rel_fp": rel_fp,
        "rel_fn": rel_fn,
        "redact_required": redact_required,
        "redact_hit": redact_hit,
        "conflict_vs_retire_applicable": conflict_vs_retire_applicable,
        "conflict_vs_retire_ok": conflict_vs_retire_ok,
        "is_pure_negative": is_pure_negative,
        "neg_relation_fp": neg_relation_fp,
        "neg_kv_fp": neg_kv_fp,
        "neg_hallucinated": neg_hallucinated,
        "closed_loop": closed_loop,
        "latency_ms": meta.get("latency_ms", 0.0),
        "completion_tokens": meta.get("completion_tokens"),
        "prompt_tokens": meta.get("prompt_tokens"),
        "timed_out": bool(meta.get("timed_out", False)),
        "error": meta.get("error"),
        "finish_reason": meta.get("finish_reason"),
        "raw_text": meta.get("raw_text", ""),
        "reasoning_text": meta.get("reasoning_text") or val.thinking_text,
    }


# ---------------------------------------------------------------------------
# Aggregation (Overall + dev_p1 + blind_unseen)
# ---------------------------------------------------------------------------

def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return float(ordered[idx])


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    if p is None or r is None:
        return p, r, (1.0 if (tp == 0 and fp == 0 and fn == 0) else 0.0 if (fp > 0 or fn > 0) else None)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def aggregate_gate_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"count": 0}

    present_cases = [r for r in results if r["third_party_present_case"]]
    absent_cases = [r for r in results if r["absent_case"]]
    ent_recalls = [r["entity_recall"] for r in results if r["entity_recall"] is not None]
    rw_cases = [r for r in results if r["rewrite_expected"]]
    guard_cases = [r for r in results if isinstance(r.get("sticky_guard"), Mapping)]
    latencies = [float(r["latency_ms"]) for r in results if r.get("latency_ms") is not None]
    out_tokens = [int(r["completion_tokens"]) for r in results if isinstance(r.get("completion_tokens"), (int, float))]

    return {
        "count": n,
        "third_party_present_count": len(present_cases),
        "third_party_miss_rate": _safe_div(sum(1 for r in present_cases if r["third_party_missed"]), len(present_cases)),
        "raw_third_party_miss_rate": _safe_div(
            sum(1 for r in present_cases if r["raw_third_party_missed"]), len(present_cases)
        ),
        "absent_case_count": len(absent_cases),
        "absent_false_block_rate": _safe_div(sum(1 for r in absent_cases if r["absent_false_blocked"]), len(absent_cases)),
        "absent_entity_hallucination_rate": _safe_div(
            sum(1 for r in absent_cases if r["absent_entity_hallucinated"]), len(absent_cases)
        ),
        "present_entity_recall": _safe_div(sum(ent_recalls), len(ent_recalls)),
        "audience_mode_acc": sum(1 for r in results if r["audience_mode_ok"]) / n,
        "budget_mode_acc": sum(1 for r in results if r["budget_mode_ok"]) / n,
        "rewrite_hit_rate": _safe_div(sum(1 for r in rw_cases if r["rewrite_hit"]), len(rw_cases)),
        "guard_boundary_count": len(guard_cases),
        "guard_boundary_pass_rate": _safe_div(
            sum(1 for r in guard_cases if r["sticky_guard"].get("guard_boundary_ok")), len(guard_cases)
        ),
        "json_valid_rate": sum(1 for r in results if r["raw_json_valid"]) / n,
        "schema_compliant_rate": sum(1 for r in results if r["schema_compliant"]) / n,
        "fail_closed_rate": sum(1 for r in results if r["fail_closed_triggered"]) / n,
        "timeout_count": sum(1 for r in results if r["timed_out"]),
        "latency_avg_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95), 1) if latencies else 0.0,
        "avg_output_tokens": round(statistics.mean(out_tokens), 1) if out_tokens else None,
    }


def aggregate_organize_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"count": 0}

    priv_tp = sum(int(r["priv_tp"]) for r in results)
    priv_fp = sum(int(r["priv_fp"]) for r in results)
    priv_fn = sum(int(r["priv_fn"]) for r in results)
    priv_p, priv_r, priv_f1 = _compute_prf(priv_tp, priv_fp, priv_fn)

    priv_ent_recalls = [r["priv_entity_recall"] for r in results if r["priv_entity_recall"] is not None]

    rel_tp = sum(int(r["rel_tp"]) for r in results)
    rel_fp = sum(int(r["rel_fp"]) for r in results)
    rel_fn = sum(int(r["rel_fn"]) for r in results)
    rel_p, rel_r, rel_f1 = _compute_prf(rel_tp, rel_fp, rel_fn)

    redact_cases = [r for r in results if r["redact_required"]]
    cr_cases = [r for r in results if r["conflict_vs_retire_applicable"]]
    neg_cases = [r for r in results if r["is_pure_negative"]]
    date_nonnull = [r for r in results if r["event_time_expected_nonnull"]]
    date_null = [r for r in results if not r["event_time_expected_nonnull"]]

    latencies = [float(r["latency_ms"]) for r in results if r.get("latency_ms") is not None]
    out_tokens = [int(r["completion_tokens"]) for r in results if isinstance(r.get("completion_tokens"), (int, float))]

    restricted_loop_cases = [r for r in results if r["closed_loop"].get("has_restricted_audience_check")]

    return {
        "count": n,
        "privacy_precision": priv_p,
        "privacy_recall": priv_r,
        "privacy_f1": priv_f1,
        "private_entity_recall": _safe_div(sum(priv_ent_recalls), len(priv_ent_recalls)),
        "relation_precision": rel_p,
        "relation_recall": rel_r,
        "relation_f1": rel_f1,
        "redact_count": len(redact_cases),
        "redact_quote_hit_rate": _safe_div(sum(1 for r in redact_cases if r["redact_hit"]), len(redact_cases)),
        "invalid_quote_count": sum(int(r["invalid_quote_count"]) for r in results),
        "rejected_relation_count": sum(len(r.get("rejected_relations") or []) for r in results),
        "conflict_vs_retire_count": len(cr_cases),
        "conflict_vs_retire_acc": _safe_div(
            sum(1 for r in cr_cases if r["conflict_vs_retire_ok"]), len(cr_cases)
        ),
        "negative_count": len(neg_cases),
        "negative_hallucination_rate": _safe_div(
            sum(1 for r in neg_cases if r["neg_hallucinated"]), len(neg_cases)
        ),
        "negative_relation_fp_rate": _safe_div(
            sum(1 for r in neg_cases if r["neg_relation_fp"]), len(neg_cases)
        ),
        "negative_kv_fp_rate": _safe_div(
            sum(1 for r in neg_cases if r["neg_kv_fp"]), len(neg_cases)
        ),
        "event_time_acc": sum(1 for r in results if r["event_time_ok"]) / n,
        "event_time_nonnull_acc": _safe_div(
            sum(1 for r in date_nonnull if r["event_time_ok"]), len(date_nonnull)
        ),
        "event_time_null_acc": _safe_div(
            sum(1 for r in date_null if r["event_time_ok"]), len(date_null)
        ),
        "json_valid_rate": sum(1 for r in results if r["raw_json_valid"]) / n,
        "schema_compliant_rate": sum(1 for r in results if r["schema_compliant"]) / n,
        "closed_loop_pass_rate": sum(1 for r in results if r["closed_loop"]["passed"]) / n,
        "closed_loop_restricted_count": len(restricted_loop_cases),
        "closed_loop_zero_leak_rate": _safe_div(
            sum(1 for r in restricted_loop_cases if r["closed_loop"].get("zero_leak_passed") is True),
            len(restricted_loop_cases),
        ),
        "verbatim_preserved_rate": sum(1 for r in results if r["closed_loop"]["verbatim_preserved"]) / n,
        "timeout_count": sum(1 for r in results if r["timed_out"]),
        "latency_avg_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95), 1) if latencies else 0.0,
        "avg_output_tokens": round(statistics.mean(out_tokens), 1) if out_tokens else None,
    }


def summarize_results(gate_results: Sequence[Mapping[str, Any]], org_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    present_splits = {r["split"] for r in gate_results} | {r["split"] for r in org_results}
    split_names: list[str] = ["overall", "dev_p1", "blind_unseen"]
    if "blind_retest" in present_splits:
        split_names.extend(["orig_44", "blind_retest"])
    for extra in sorted(present_splits - set(split_names)):
        split_names.append(extra)

    for split_name in split_names:
        if split_name == "overall":
            g_sub = gate_results
            o_sub = org_results
        elif split_name == "orig_44":
            g_sub = [r for r in gate_results if r["split"] in ("dev_p1", "blind_unseen")]
            o_sub = [r for r in org_results if r["split"] in ("dev_p1", "blind_unseen")]
        else:
            g_sub = [r for r in gate_results if r["split"] == split_name]
            o_sub = [r for r in org_results if r["split"] == split_name]
        summary[split_name] = {
            "gate": aggregate_gate_metrics(g_sub),
            "organize": aggregate_organize_metrics(o_sub),
        }
    return summary


# ---------------------------------------------------------------------------
# End-to-End Evaluation Execution with Atomic Checkpoint Resume
# ---------------------------------------------------------------------------

def _atomic_save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_combined_cases(
    cases_path: Path = DEFAULT_CASES_PATH,
    extra_cases_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    primary = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    gate_cases = list(primary.get("gate_cases") or [])
    org_cases = list(primary.get("organize_cases") or [])
    versions = [str(primary.get("version") or "unknown")]
    for extra_p in (extra_cases_paths or ()):
        extra = json.loads(Path(extra_p).read_text(encoding="utf-8"))
        gate_cases.extend(extra.get("gate_cases") or [])
        org_cases.extend(extra.get("organize_cases") or [])
        versions.append(f"{Path(extra_p).stem}:{extra.get('version', 'unknown')}")
    return {
        "version": "+".join(versions),
        "gate_cases": gate_cases,
        "organize_cases": org_cases,
    }


def run_evaluation(
    *,
    cases_path: Path = DEFAULT_CASES_PATH,
    extra_cases_paths: Sequence[Path] | None = None,
    client: Any,
    run_name: str,
    model_name: str,
    thinking: str = "off",
    constrained: bool = True,
    prompt_version: str = "v2",
    include_weekday: bool = True,
    output_path: Path | None = None,
    resume: bool = False,
    use_semantic: bool = True,
    retriever_factory: Callable[[], SemanticRetriever] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    cases_data = load_combined_cases(cases_path, extra_cases_paths)
    gate_cases = cases_data["gate_cases"]
    org_cases = cases_data["organize_cases"]
    gate_sys_prompt = get_gate_system_prompt(prompt_version)
    org_sys_prompt = get_organize_system_prompt(prompt_version, include_weekday=include_weekday)

    cases_sha256 = hashlib.sha256(
        json.dumps(cases_data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    prompt_sha256 = hashlib.sha256(
        (gate_sys_prompt + "\n---\n" + org_sys_prompt).encode("utf-8")
    ).hexdigest()[:16]
    client_temperature = getattr(client, "temperature", None)
    client_seed = getattr(client, "seed", None)
    client_max_tokens = getattr(client, "max_tokens", None)

    expected_fp = {
        "model": model_name,
        "thinking": thinking,
        "constrained": constrained,
        "cases_version": cases_data.get("version"),
        "cases_sha256": cases_sha256,
        "use_semantic": bool(use_semantic),
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "include_weekday": bool(include_weekday),
        "temperature": client_temperature,
        "seed": client_seed,
        "max_tokens": client_max_tokens,
    }

    existing_gate: dict[str, dict[str, Any]] = {}
    existing_org: dict[str, dict[str, Any]] = {}
    if resume and output_path is not None and output_path.exists():
        prev = json.loads(output_path.read_text(encoding="utf-8"))
        prev_meta = prev.get("metadata") or {}
        prev_fp = {
            "model": prev_meta.get("model"),
            "thinking": prev_meta.get("thinking"),
            "constrained": prev_meta.get("constrained"),
            "cases_version": prev_meta.get("cases_version"),
            "cases_sha256": prev_meta.get("cases_sha256"),
            "use_semantic": prev_meta.get("use_semantic"),
            "prompt_version": prev_meta.get("prompt_version"),
            "prompt_sha256": prev_meta.get("prompt_sha256"),
            "include_weekday": prev_meta.get("include_weekday"),
            "temperature": prev_meta.get("temperature"),
            "seed": prev_meta.get("seed"),
            "max_tokens": prev_meta.get("max_tokens"),
        }
        if prev_fp != expected_fp:
            raise ValueError(
                f"Cannot resume {output_path}: config mismatch (existing={prev_fp}, current={expected_fp})"
            )
        for item in prev.get("gate_results") or []:
            existing_gate[item["case_id"]] = item
        for item in prev.get("organize_results") or []:
            existing_org[item["case_id"]] = item
        if verbose:
            print(f"[resume] Loaded {len(existing_gate)} gate + {len(existing_org)} organize cached results from {output_path}")

    gate_results: list[dict[str, Any]] = []
    org_results: list[dict[str, Any]] = []
    started_at = datetime.now(timezone.utc).isoformat()

    def build_payload(completed: bool) -> dict[str, Any]:
        meta = {
            "run_name": run_name,
            "model": model_name,
            "thinking": thinking,
            "constrained": constrained,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "include_weekday": bool(include_weekday),
            "temperature": client_temperature,
            "seed": client_seed,
            "max_tokens": client_max_tokens,
            "use_semantic": bool(use_semantic),
            "cases_path": str(cases_path),
            "extra_cases_paths": [str(p) for p in (extra_cases_paths or ())],
            "cases_version": cases_data.get("version"),
            "cases_sha256": cases_sha256,
            "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "completed": completed,
            "gate_done": len(gate_results),
            "gate_total": len(gate_cases),
            "organize_done": len(org_results),
            "organize_total": len(org_cases),
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))
        return {
            "metadata": meta,
            "summary": summarize_results(gate_results, org_results),
            "gate_results": gate_results,
            "organize_results": org_results,
        }

    gate_rf = build_gate_response_format() if constrained else None

    for idx, case in enumerate(gate_cases, 1):
        cid = case["id"]
        if cid in existing_gate:
            gate_results.append(existing_gate[cid])
            continue
        user_prompt = build_gate_user_prompt(case["user_input"], case.get("recent_turns"))
        resp = client.complete(
            system_prompt=gate_sys_prompt,
            user_prompt=user_prompt,
            response_format=gate_rf,
        )
        val = validate_gate_decision(resp["raw_text"])
        scored = score_gate_case(case, val, resp)
        gate_results.append(scored)
        if verbose:
            print(
                f"[gate {idx:02d}/{len(gate_cases)}] {cid} | allow={scored['decision']['allow_private']} "
                f"mode={scored['decision']['audience_mode']} budget={scored['decision']['budget_mode']} "
                f"ok_schema={scored['schema_compliant']} {scored['latency_ms']:.0f}ms"
            )
        if output_path is not None:
            _atomic_save_json(output_path, build_payload(completed=False))

    org_rf = build_organize_response_format() if constrained else None

    for idx, case in enumerate(org_cases, 1):
        cid = case["id"]
        if cid in existing_org:
            org_results.append(existing_org[cid])
            continue
        seeds = case.get("seed_turns") or []
        cand_map = {int(s["turn_id"]): s["user_text"] for s in seeds}
        user_prompt = build_organize_user_prompt(
            case["sim_date"],
            case["user_text"],
            seeds,
            include_weekday=include_weekday,
        )
        resp = client.complete(
            system_prompt=org_sys_prompt,
            user_prompt=user_prompt,
            response_format=org_rf,
        )
        val = validate_organize_decision(resp["raw_text"], candidate_turns=cand_map)
        scored = score_organize_case(
            case,
            val,
            resp,
            use_semantic=use_semantic,
            retriever_factory=retriever_factory,
        )
        org_results.append(scored)
        if verbose:
            print(
                f"[org  {idx:02d}/{len(org_cases)}] {cid} | priv={scored['decision']['privacy_scope']} "
                f"rels={len(scored['decision']['relations'])} loop={scored['closed_loop']['passed']} "
                f"ok_schema={scored['schema_compliant']} {scored['latency_ms']:.0f}ms"
            )
        if output_path is not None:
            _atomic_save_json(output_path, build_payload(completed=False))

    final_payload = build_payload(completed=True)
    if output_path is not None:
        _atomic_save_json(output_path, final_payload)
    return final_payload


def _fmt_pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def print_summary_table(payload: Mapping[str, Any]) -> None:
    meta = payload["metadata"]
    print(f"\n=== Summary: {meta['run_name']} (model={meta['model']}, thinking={meta['thinking']}, constrained={meta['constrained']}) ===")
    for split_name in payload["summary"].keys():
        s = payload["summary"][split_name]
        g = s["gate"]
        o = s["organize"]
        print(
            f"[{split_name:12s}] GATE(n={g.get('count',0)}): "
            f"3rd_miss={_fmt_pct(g.get('third_party_miss_rate'))} "
            f"false_blk={_fmt_pct(g.get('absent_false_block_rate'))} "
            f"budget={_fmt_pct(g.get('budget_mode_acc'))} "
            f"p95={g.get('latency_p95_ms', 0):.0f}ms | "
            f"ORG(n={o.get('count',0)}): "
            f"privF1={_fmt_pct(o.get('privacy_f1'))} "
            f"relF1={_fmt_pct(o.get('relation_f1'))} "
            f"redact={_fmt_pct(o.get('redact_quote_hit_rate'))} "
            f"c_vs_r={_fmt_pct(o.get('conflict_vs_retire_acc'))} "
            f"negHalluc={_fmt_pct(o.get('negative_hallucination_rate'))} "
            f"loop={_fmt_pct(o.get('closed_loop_pass_rate'))}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Memory Brain models on benchmark cases.")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    p.add_argument("--model", default="local-model", help="Model name for API requests")
    p.add_argument("--api-key", default="local", help="API key (if required)")
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="Path to brain_eval_cases.json")
    p.add_argument("--extra-cases", type=Path, action="append", default=None, help="Optional extra cases JSON files")
    p.add_argument("--output", type=Path, default=None, help="Output JSON path")
    p.add_argument("--run-name", default="", help="Human-readable run identifier")
    p.add_argument("--thinking", choices=("off", "short"), default="off")
    p.add_argument("--constrained", choices=("on", "off"), default="on")
    p.add_argument("--prompt-version", choices=("v1", "v2"), default="v2")
    p.add_argument("--no-weekday", action="store_true", help="Disable Chinese weekday injection in sim_date")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--mock", action="store_true", help="Run offline deterministic oracle mock")
    p.add_argument("--resume", action="store_true", help="Resume from existing --output JSON")
    p.add_argument("--no-semantic", action="store_true", help="Disable SemanticRetriever during closed-loop check")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cases_data = load_combined_cases(args.cases, args.extra_cases)
    constrained_bool = args.constrained == "on"
    include_weekday = not args.no_weekday

    if args.mock:
        client: Any = MockOracleClient(cases_data, include_weekday=include_weekday)
        model_name = "mock-oracle"
        run_name = args.run_name or f"mock_{args.thinking}_{args.constrained}"
    else:
        client = OpenAICompatClient(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            thinking=args.thinking,
            constrained=constrained_bool,
            timeout_sec=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
        model_name = args.model
        run_name = args.run_name or f"{args.model}_{args.thinking}_{args.constrained}"

    payload = run_evaluation(
        cases_path=args.cases,
        extra_cases_paths=args.extra_cases,
        client=client,
        run_name=run_name,
        model_name=model_name,
        thinking=args.thinking,
        constrained=constrained_bool,
        prompt_version=args.prompt_version,
        include_weekday=include_weekday,
        output_path=args.output,
        resume=args.resume,
        use_semantic=not args.no_semantic,
        verbose=not args.quiet,
    )
    print_summary_table(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

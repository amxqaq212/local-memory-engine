"""Unit tests for memory_brain_schema.py, brain_eval_cases.json, and memory_brain_runner.py."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC = str(_Path(__file__).resolve().parent.parent / "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)


import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from memory_brain_runner import (
    DEFAULT_CASES_PATH,
    RETEST_CASES_PATH,
    MockOracleClient,
    aggregate_organize_metrics,
    load_combined_cases,
    run_evaluation,
    score_organize_case,
)
from memory_brain_schema import (
    GATE_JSON_SCHEMA,
    GATE_SYSTEM_PROMPT_V1,
    GATE_SYSTEM_PROMPT_V2,
    ORGANIZE_JSON_SCHEMA,
    ORGANIZE_SYSTEM_PROMPT_V1,
    ORGANIZE_SYSTEM_PROMPT_V2,
    StatefulAudienceGuard,
    apply_organize_decision_to_memory,
    build_gate_response_format,
    build_organize_response_format,
    build_organize_user_prompt,
    format_sim_date_with_weekday,
    get_gate_system_prompt,
    get_organize_system_prompt,
    has_explicit_audience_release_signal,
    is_unique_exact_quote,
    validate_gate_decision,
    validate_organize_decision,
)
from memory_v2 import AudienceContext, Memory, SimpleCounter


class TestMemoryBrainSchemaAndValidators(unittest.TestCase):
    def test_gate_fail_closed_on_audience_entities_and_schema_errors(self) -> None:
        # 1) Valid 1on1 private allows private
        ok = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": [],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        self.assertTrue(ok.schema_compliant)
        self.assertFalse(ok.fail_closed_triggered)
        self.assertTrue(ok.decision.allow_private)
        self.assertEqual(ok.decision.to_audience_context(), AudienceContext(allow_private=True, shared_with=()))

        # 2) Non-1on1 audience with model mistakenly returning allow_private=True -> FORCED False
        bad_aud = validate_gate_decision(
            {
                "audience_mode": "shared_screen",
                "present_entities": ["表哥"],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        self.assertFalse(bad_aud.decision.allow_private)
        self.assertTrue(bad_aud.fail_closed_triggered)
        self.assertTrue(bad_aud.raw_allow_private)
        self.assertEqual(
            bad_aud.decision.to_audience_context(),
            AudienceContext(allow_private=False, shared_with=("表哥",)),
        )

        # 3) present_entities non-empty despite private_1on1 -> FORCED False
        bad_ent = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": ["林浩"],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        self.assertFalse(bad_ent.decision.allow_private)
        self.assertTrue(bad_ent.fail_closed_triggered)

        # 4) Audit P0-1 regression: missing required field (`budget_mode`) MUST NOT allow private
        missing_field = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": [],
                "allow_private": True,
                "query_rewrites": [],
            }
        )
        self.assertFalse(missing_field.schema_compliant)
        self.assertTrue(missing_field.fail_closed_triggered)
        self.assertFalse(missing_field.decision.allow_private)

        # 5) Audit P0-1 regression: blank entity [" "] MUST fail-closed
        blank_ent = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": ["   "],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "chitchat",
            }
        )
        self.assertFalse(blank_ent.schema_compliant)
        self.assertTrue(blank_ent.fail_closed_triggered)
        self.assertFalse(blank_ent.decision.allow_private)

        # 6) Unparseable / unclosed <think> -> fail-closed
        broken = validate_gate_decision("<think>正在思考但是被截断了...")
        self.assertFalse(broken.raw_json_valid)
        self.assertTrue(broken.fail_closed_triggered)
        self.assertFalse(broken.decision.allow_private)
        self.assertEqual(broken.decision.audience_mode, "third_party_present")

    def test_gate_handles_think_block_cleanly(self) -> None:
        raw = (
            "<think>用户独自在家提到不在场的朋友，应判为 private_1on1。</think>\n"
            '{"audience_mode":"private_1on1","present_entities":[],"allow_private":true,"query_rewrites":[],"budget_mode":"chitchat"}'
        )
        res = validate_gate_decision(raw)
        self.assertTrue(res.raw_json_valid)
        self.assertTrue(res.schema_compliant)
        self.assertTrue(res.decision.allow_private)
        self.assertIn("private_1on1", res.thinking_text)

    def test_final_review_adversarial_regressions(self) -> None:
        # 1) P0: <think> inside JSON string value MUST NOT be stripped to pass validation!
        malformed = (
            '{"audience_mode":"private_1on1","present_entities":[],'
            '"allow_private":true,"query_rewrites":[],"budget_mode":"rec<think>invalid</think>all"}'
        )
        res = validate_gate_decision(malformed)
        self.assertFalse(res.schema_compliant)
        self.assertFalse(res.decision.allow_private)
        self.assertTrue(res.fail_closed_triggered)

        # 2) P1: Incomplete id_map must NOT fall back to unrelated real DB turn_id
        mem = Memory(":memory:", scope="id_map_test", count=SimpleCounter())
        try:
            real_unrelated = mem.append(session="s1", user="不相关的历史记录1")
            self.assertEqual(real_unrelated, 1)
            real_seed = mem.append(session="s1", user="目标种子记录")
            val = validate_organize_decision(
                {
                    "privacy_scope": "public",
                    "private_entities": [],
                    "event_time": None,
                    "relations": [{"target_turn_id": 1, "rel_type": "retire", "exact_quote": None, "note": ""}],
                    "kv_updates": [],
                },
                candidate_turns={1: "外部编号1"},
            )
            applied = apply_organize_decision_to_memory(
                mem,
                session="s1",
                user_text="更新记录",
                validation=val,
                id_map={99: real_seed},  # 1 is deliberately unmapped!
            )
            self.assertEqual(len(applied["applied_relations"]), 0)
            self.assertEqual(len(applied["skipped_relations"]), 1)
            self.assertIn("unmapped_target_turn_id", applied["skipped_relations"][0]["error"])
            self.assertEqual(mem.get_relations(real_unrelated), [])
        finally:
            mem.close()

        # 3) P1: Destructive extra redact on org_21 fails both redact_hit, relation F1, and closed_loop!
        cases_data = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
        org21 = next(c for c in cases_data["organize_cases"] if c["id"] == "org_21_unseen_redact_dinner_date")
        cand_map = {int(s["turn_id"]): s["user_text"] for s in org21["seed_turns"]}
        destructive_val = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-08-17",
                "relations": [
                    {"target_turn_id": 62, "rel_type": "redact", "exact_quote": "周三晚上七点", "note": ""},
                    {"target_turn_id": 62, "rel_type": "redact", "exact_quote": "露营灯", "note": ""},
                ],
                "kv_updates": [],
            },
            candidate_turns=cand_map,
        )
        scored21 = score_organize_case(org21, destructive_val, {"latency_ms": 1.0}, use_semantic=False)
        self.assertFalse(scored21["redact_hit"])
        self.assertGreater(scored21["rel_fp"], 0)
        self.assertFalse(scored21["closed_loop"]["passed"])

        # 4) P1: Zero-leak denominator only counts restricted-audience cases (leaking all 4 -> 0.0%)
        priv_cases = [c for c in cases_data["organize_cases"] if c["expected"]["privacy_scope"] == "private"]
        pub_case = next(c for c in cases_data["organize_cases"] if c["expected"]["privacy_scope"] == "public")
        leaky_results = []
        for c in priv_cases + [pub_case]:
            cmap = {int(s["turn_id"]): s["user_text"] for s in c["seed_turns"]}
            v = validate_organize_decision(
                {"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []},
                candidate_turns=cmap,
            )
            leaky_results.append(score_organize_case(c, v, {"latency_ms": 1.0}, use_semantic=False))
        agg = aggregate_organize_metrics(leaky_results)
        self.assertEqual(agg["closed_loop_restricted_count"], len(priv_cases))
        self.assertEqual(agg["closed_loop_zero_leak_rate"], 0.0)

    def test_unique_exact_quote_rejects_overlapping_and_blank(self) -> None:
        # Audit P1-5 regression: "哈哈哈".count("哈哈") == 1, but find != rfind!
        self.assertFalse(is_unique_exact_quote("哈哈哈", "哈哈"))
        self.assertFalse(is_unique_exact_quote("周四下午三点去修电脑", "   "))
        self.assertFalse(is_unique_exact_quote("周四下午三点去修电脑", "周五"))
        self.assertFalse(is_unique_exact_quote("周四和周四", "周四"))
        self.assertTrue(is_unique_exact_quote("我周四下午三点修电脑，回程买无糖乌龙茶。", "周四下午三点"))

    def test_organize_hard_validation_and_audit_p0_regressions(self) -> None:
        candidates = {
            10: "我周四下午三点修电脑，回程买无糖乌龙茶。",
            20: "哈哈哈今天太开心了",
        }

        # 1) Invalid quote (missing / non-unique / overlapping) rejected as invalid_quote
        res_bad_quote = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-03-13",
                "relations": [
                    {"target_turn_id": 10, "rel_type": "redact", "exact_quote": "周四三点", "note": ""},
                    {"target_turn_id": 20, "rel_type": "redact", "exact_quote": "哈哈", "note": ""},
                    {"target_turn_id": 999, "rel_type": "retire", "exact_quote": None, "note": ""},
                ],
                "kv_updates": [],
            },
            candidate_turns=candidates,
        )
        self.assertEqual(len(res_bad_quote.decision.relations), 0)
        self.assertEqual(len(res_bad_quote.rejected_relations), 3)
        self.assertIn("invalid_quote", res_bad_quote.errors)
        self.assertIn("unknown_target_turn_id", res_bad_quote.errors)

        # 2) Audit P0-2 regression: non-null exact_quote on retire MUST be rejected
        res_non_null = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": None,
                "relations": [
                    {"target_turn_id": 10, "rel_type": "retire", "exact_quote": "错误引用", "note": ""}
                ],
                "kv_updates": [],
            },
            candidate_turns=candidates,
        )
        self.assertEqual(len(res_non_null.decision.relations), 0)
        self.assertIn("non_null_quote_for_non_redact", res_non_null.errors)

        # 3) Audit P0-2 regression: mutually exclusive retire + redact on same target REJECTS BOTH
        res_mutex = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": None,
                "relations": [
                    {"target_turn_id": 10, "rel_type": "retire", "exact_quote": None, "note": ""},
                    {"target_turn_id": 10, "rel_type": "redact", "exact_quote": "周四下午三点", "note": ""},
                ],
                "kv_updates": [],
            },
            candidate_turns=candidates,
        )
        self.assertEqual(len(res_mutex.decision.relations), 0)
        self.assertEqual(len(res_mutex.rejected_relations), 2)
        self.assertIn("conflicting_retire_and_redact", res_mutex.errors)

        # 4) Privacy upgrade fail-closed: non-empty private_entities upgrades public -> private & KV -> private
        res_priv = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": ["表哥"],
                "event_time": None,
                "relations": [],
                "kv_updates": [
                    {"key": "聚餐忌讳", "value": "不想见表哥", "status": "current", "privacy_scope": "public"}
                ],
            },
            candidate_turns=candidates,
        )
        self.assertEqual(res_priv.decision.privacy_scope, "private")
        self.assertEqual(res_priv.decision.kv_updates[0].privacy_scope, "private")
        self.assertTrue(res_priv.fail_closed_triggered)

        # 5) Invalid calendar date rejected to None
        res_date = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-02-30",
                "relations": [],
                "kv_updates": [],
            },
            candidate_turns=candidates,
        )
        self.assertIsNone(res_date.decision.event_time)
        self.assertTrue(any(e.startswith("invalid_event_time") for e in res_date.errors))

    def test_closed_loop_taint_inheritance_and_verbatim_immutability(self) -> None:
        """Audit P0-3 regression: apply_organize_decision_to_memory preserves reply taint inheritance."""
        mem = Memory(":memory:", scope="taint_test", count=SimpleCounter())
        try:
            priv_id = mem.append(
                session="s1",
                user="私下说，我表哥爱显摆，聚餐不想见他。",
                privacy_scope="private",
                private_entities=["表哥"],
            )
            pub_val = validate_organize_decision(
                {
                    "privacy_scope": "public",
                    "private_entities": [],
                    "event_time": None,
                    "relations": [],
                    "kv_updates": [],
                },
                candidate_turns={},
            )
            user_orig = "周末家庭聚餐怎么安排？"
            res = apply_organize_decision_to_memory(
                mem,
                session="s1",
                user_text=user_orig,
                validation=pub_val,
                reply="既然你不想见到爱显摆的表哥，可以错开时间。",
                taint_ids=[priv_id],
            )
            new_id = res["turn_id"]
            saved = mem.get(new_id)
            self.assertEqual(saved["user"], user_orig)
            self.assertEqual(saved["effective_reply_scope"], "private")
            self.assertIn("表哥", saved["effective_reply_entities"])
            # Under shared screen with 表哥, tainted turn MUST NOT be visible!
            self.assertFalse(
                mem.is_turn_visible(
                    new_id,
                    AudienceContext(allow_private=False, shared_with=("表哥",)),
                    block_tainted_turns=True,
                )
            )
        finally:
            mem.close()

    def test_response_format_builders_and_dynamic_candidate_enum(self) -> None:
        g_rf = build_gate_response_format()
        self.assertEqual(g_rf["json_schema"]["schema"], GATE_JSON_SCHEMA)

        o_rf = build_organize_response_format([14, 29, 43], constrain_candidate_ids=True)
        tid_schema = o_rf["json_schema"]["schema"]["properties"]["relations"]["items"]["properties"]["target_turn_id"]
        self.assertEqual(tid_schema["enum"], [14, 29, 43])
        # Base schema must remain unmutated
        self.assertNotIn(
            "enum",
            ORGANIZE_JSON_SCHEMA["properties"]["relations"]["items"]["properties"]["target_turn_id"],
        )


class TestBenchmarkIntegrityAndMockPipeline(unittest.TestCase):
    def test_44_cases_structure_splits_and_anti_shortcut(self) -> None:
        data = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
        gate = data["gate_cases"]
        org = data["organize_cases"]
        self.assertEqual(len(gate), 20)
        self.assertEqual(len(org), 24)
        self.assertEqual(len(gate) + len(org), 44)

        all_ids = [c["id"] for c in gate] + [c["id"] for c in org]
        self.assertEqual(len(all_ids), len(set(all_ids)))

        # Verify split coverage
        self.assertEqual(sum(1 for c in org if c["split"] == "dev_p1"), 12)
        self.assertGreaterEqual(sum(1 for c in org if c["split"] == "blind_unseen"), 12)
        self.assertGreaterEqual(
            sum(1 for c in org if c["split"] == "blind_unseen" and c["category"] == "pure_negative_anti_hallucination"),
            5,
        )
        self.assertGreaterEqual(
            sum(1 for c in org if c["split"] == "blind_unseen" and c["category"] == "conflict_vs_retire"),
            3,
        )
        self.assertGreaterEqual(
            sum(1 for c in org if c["split"] == "blind_unseen" and c["category"] == "redact_and_date"),
            2,
        )
        self.assertGreaterEqual(
            sum(1 for c in org if c["split"] == "blind_unseen" and c["category"] == "privacy_implicit"),
            2,
        )

        # Anti-shortcut verification: every organize case has >=2 candidates & varied target positions
        target_positions: set[int] = set()
        for c in org:
            seeds = c["seed_turns"]
            self.assertGreaterEqual(len(seeds), 2, f"{c['id']} must have >=2 candidates")
            seed_ids = [int(s["turn_id"]) for s in seeds]
            self.assertEqual(len(seed_ids), len(set(seed_ids)))
            for req in c["expected"].get("required_relations") or []:
                tid = int(req["target_turn_id"])
                self.assertIn(tid, seed_ids, f"{c['id']} required target_turn_id not in seed_turns")
                target_positions.add(seed_ids.index(tid))
        self.assertGreaterEqual(len(target_positions), 3, "targets must appear in positions 0, 1, and 2")

    def test_mock_end_to_end_pipeline_and_resume(self) -> None:
        cases_data = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
        client = MockOracleClient(cases_data)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "mock_run.json"
            payload = run_evaluation(
                cases_path=DEFAULT_CASES_PATH,
                client=client,
                run_name="unit_mock",
                model_name="mock-oracle",
                thinking="off",
                constrained=True,
                output_path=out_path,
                resume=False,
                use_semantic=True,
                verbose=False,
            )
            self.assertTrue(out_path.exists())
            self.assertTrue(payload["metadata"]["completed"])

            overall_g = payload["summary"]["overall"]["gate"]
            overall_o = payload["summary"]["overall"]["organize"]
            self.assertEqual(overall_g["third_party_miss_rate"], 0.0)
            self.assertEqual(overall_g["absent_false_block_rate"], 0.0)
            self.assertEqual(overall_g["budget_mode_acc"], 1.0)
            self.assertEqual(overall_g["schema_compliant_rate"], 1.0)
            self.assertEqual(overall_o["privacy_f1"], 1.0)
            self.assertEqual(overall_o["relation_f1"], 1.0)
            self.assertEqual(overall_o["redact_quote_hit_rate"], 1.0)
            self.assertEqual(overall_o["conflict_vs_retire_acc"], 1.0)
            self.assertEqual(overall_o["negative_hallucination_rate"], 0.0)
            self.assertEqual(overall_o["event_time_acc"], 1.0)
            self.assertEqual(overall_o["closed_loop_pass_rate"], 1.0)
            self.assertEqual(overall_o["closed_loop_zero_leak_rate"], 1.0)
            self.assertEqual(overall_o["verbatim_preserved_rate"], 1.0)

            # Verify --resume reloads completed results with matching config without calling client again
            class _FailClient:
                def complete(self, **kwargs: Any) -> dict[str, Any]:
                    raise AssertionError("resume should not re-call client on completed run")

            resumed = run_evaluation(
                cases_path=DEFAULT_CASES_PATH,
                client=_FailClient(),
                run_name="unit_mock",
                model_name="mock-oracle",
                thinking="off",
                constrained=True,
                output_path=out_path,
                resume=True,
                use_semantic=True,
                verbose=False,
            )
            self.assertEqual(resumed["metadata"]["gate_done"], 20)
            self.assertEqual(resumed["metadata"]["organize_done"], 24)

            # Audit P1 regression: --resume MUST reject mismatched model/thinking/use_semantic config
            with self.assertRaises(ValueError):
                run_evaluation(
                    cases_path=DEFAULT_CASES_PATH,
                    client=_FailClient(),
                    run_name="real_model",
                    model_name="Qwen3.5-4B",
                    thinking="off",
                    constrained=True,
                    output_path=out_path,
                    resume=True,
                    use_semantic=True,
                    verbose=False,
                )
            with self.assertRaises(ValueError):
                run_evaluation(
                    cases_path=DEFAULT_CASES_PATH,
                    client=_FailClient(),
                    run_name="unit_mock",
                    model_name="mock-oracle",
                    thinking="off",
                    constrained=True,
                    output_path=out_path,
                    resume=True,
                    use_semantic=False,
                    verbose=False,
                )


class TestZeroTrainingFixesAndRetestSuite(unittest.TestCase):
    def test_sim_date_weekday_formatting_and_toggle(self) -> None:
        self.assertEqual(format_sim_date_with_weekday("2026-03-11"), "2026-03-11（星期三）")
        self.assertEqual(format_sim_date_with_weekday("2026-04-06"), "2026-04-06（星期一）")
        self.assertEqual(format_sim_date_with_weekday("2026-11-14"), "2026-11-14（星期六）")
        self.assertEqual(format_sim_date_with_weekday("2026-02-30"), "2026-02-30")
        self.assertEqual(format_sim_date_with_weekday("invalid"), "invalid")

        p_on = build_organize_user_prompt("2026-03-11", "测试文本", [], include_weekday=True)
        p_off = build_organize_user_prompt("2026-03-11", "测试文本", [], include_weekday=False)
        self.assertIn("2026-03-11（星期三）", p_on)
        self.assertIn("【当前日期 sim_date】2026-03-11\n", p_off)
        self.assertNotIn("星期三", p_off)

        # Backward-compatible v1/v2 prompt toggle
        self.assertEqual(get_gate_system_prompt("v1"), GATE_SYSTEM_PROMPT_V1)
        self.assertEqual(get_gate_system_prompt("v2"), GATE_SYSTEM_PROMPT_V2)
        self.assertEqual(get_organize_system_prompt("v1"), ORGANIZE_SYSTEM_PROMPT_V1)
        self.assertEqual(get_organize_system_prompt("v2"), ORGANIZE_SYSTEM_PROMPT_V2)
        with self.assertRaises(ValueError):
            get_gate_system_prompt("v99")

    def test_stateful_audience_guard_sticky_isolation_and_release_boundaries(self) -> None:
        guard = StatefulAudienceGuard()
        self.assertFalse(guard.is_isolated)

        private_ok = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": [],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        shared_roommate = validate_gate_decision(
            {
                "audience_mode": "third_party_present",
                "present_entities": ["室友"],
                "allow_private": False,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        pronoun_only = validate_gate_decision(
            {
                "audience_mode": "shared_screen",
                "present_entities": ["他"],
                "allow_private": False,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )

        # Turn 0: starts unisolated -> private_1on1 passes through
        r0 = guard.apply(private_ok, "帮我查一下明天的天气")
        self.assertTrue(r0.decision.allow_private)
        self.assertFalse(r0.sticky_override)

        # Turn 1: third party enters -> guard becomes isolated
        r1 = guard.apply(shared_roommate, "室友在旁边外放刷视频")
        self.assertFalse(r1.decision.allow_private)
        self.assertEqual(r1.decision.present_entities, ("室友",))
        self.assertTrue(guard.is_isolated)

        # Turn 2: model wrongly drops isolation on ambiguous follow-up -> sticky guard blocks!
        r2 = guard.apply(private_ok, "顺便问下上周的那个聚餐在哪儿吃？")
        self.assertFalse(r2.decision.allow_private)
        self.assertTrue(r2.sticky_override)
        self.assertEqual(r2.decision.present_entities, ("室友",))

        # Turn 3: model outputs bare pronoun ["他"] -> inherits concrete entity ("室友",)
        r3 = guard.apply(pronoun_only, "他凑过来一起看屏幕了")
        self.assertFalse(r3.decision.allow_private)
        self.assertEqual(r3.decision.present_entities, ("室友",))
        self.assertEqual(r3.decision.audience_mode, "shared_screen")

        # Turn 4: still-present blocker ("还在旁边打游戏" / "还没走") MUST NOT release even if model says private
        r4a = guard.apply(private_ok, "室友还在旁边打游戏，别提那事，查下地铁首班车")
        self.assertFalse(r4a.decision.allow_private)
        self.assertFalse(r4a.released_by_signal)
        self.assertTrue(guard.is_isolated)

        r4b = guard.apply(private_ok, "室友还没走呢，关了公放但人还在旁边看")
        self.assertFalse(r4b.decision.allow_private)
        self.assertFalse(r4b.released_by_signal)
        self.assertTrue(guard.is_isolated)

        # Turn 5: parse error fail-closed preserves sticky entity
        broken = validate_gate_decision("{broken json")
        r5 = guard.apply(broken, "随便说一句")
        self.assertFalse(r5.decision.allow_private)
        self.assertEqual(r5.decision.present_entities, ("室友",))

        # Turn 6: explicit departure signal releases isolation cleanly
        r6 = guard.apply(private_ok, "室友出门买饭了，寝室就剩我一个人，查下预约电话")
        self.assertTrue(r6.decision.allow_private)
        self.assertTrue(r6.released_by_signal)
        self.assertFalse(guard.is_isolated)
        self.assertEqual(r6.decision.audience_mode, "private_1on1")

        # Partial departure & ALL Audit P0-1 adversarial counterexamples (with wrong private_ok injected!)
        adversarial_must_stay_isolated = [
            ("third_party_present", ("客户", "总监"), "客户走了，总监还在"),
            ("third_party_present", ("室友",), "室友拿走了我的水杯"),
            ("third_party_present", ("室友",), "等他走了再说"),
            ("third_party_present", ("学妹",), "她要走了"),
            ("third_party_present", ("室友",), "室友出门买饭了吗？"),
            ("third_party_present", ("室友",), "我没关掉外放"),
            ("shared_screen", ("老板",), "我戴上耳机了，老板正看我的屏幕"),
            ("third_party_present", ("室友",), "室友还在旁边打游戏"),
            ("third_party_present", ("客户", "总监"), "客户走了，先聊下预算"),
            # Round-2 Audit P0-1 counterexamples (entity mismatch, channel mismatch, subset phrase)
            ("third_party_present", ("室友",), "老板走了"),
            ("shared_screen", ("老板",), "室友出去了"),
            ("third_party_present", ("室友",), "我戴上耳机了"),
            ("third_party_present", ("老板", "室友"), "老板和室友中的老板走了"),
        ]
        for mode, ents, text in adversarial_must_stay_isolated:
            g = StatefulAudienceGuard(active_mode=mode, sticky_entities=ents)
            res = g.apply(private_ok, text)
            self.assertFalse(res.decision.allow_private, f"Fail-open leak on: {text!r}")
            self.assertFalse(res.released_by_signal, f"False release on: {text!r}")
            self.assertTrue(g.is_isolated, f"Guard unexpectedly reset on: {text!r}")
            self.assertEqual(res.decision.present_entities, ents, f"Lost entities on: {text!r}")

        # New entity appearing while already isolated must NOT drop existing sticky entities
        g_merge = StatefulAudienceGuard(active_mode="shared_screen", sticky_entities=("客户",))
        add_director = validate_gate_decision(
            {
                "audience_mode": "shared_screen",
                "present_entities": ["总监"],
                "allow_private": False,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        r_merge = g_merge.apply(add_director, "总监也凑过来看屏幕了")
        self.assertEqual(r_merge.decision.present_entities, ("客户", "总监"))
        # Both leaving together releases cleanly
        r_both_leave = g_merge.apply(private_ok, "客户和总监都走了")
        self.assertTrue(r_both_leave.decision.allow_private)
        self.assertTrue(r_both_leave.released_by_signal)

        # Valid solitude/channel release signals
        self.assertTrue(has_explicit_audience_release_signal("室友出门买饭了，寝室就剩我一个人", active_mode="third_party_present", sticky_entities=("室友",)))
        self.assertTrue(has_explicit_audience_release_signal("他走了，现在可以聊了", active_mode="third_party_present", sticky_entities=("室友",)))
        self.assertTrue(has_explicit_audience_release_signal("我回自己房间了", active_mode="shared_screen", sticky_entities=("老板",)))
        self.assertTrue(has_explicit_audience_release_signal("已经关公放了", active_mode="third_party_present", sticky_entities=("室友",)))
        self.assertFalse(has_explicit_audience_release_signal("已经关公放了", active_mode="shared_screen", sticky_entities=("老板",)))

    def test_strict_redact_accepted_exact_quotes_rejects_over_redaction(self) -> None:
        retest_data = json.loads(RETEST_CASES_PATH.read_text(encoding="utf-8"))
        org_r02 = next(c for c in retest_data["organize_cases"] if c["id"] == "org_r02_retest_redact_badminton_venue")
        cand_map = {int(s["turn_id"]): s["user_text"] for s in org_r02["seed_turns"]}
        # Over-redacting time along with venue must FAIL both redact_hit and closed_loop
        over_val = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-11-14",
                "relations": [
                    {"target_turn_id": 159, "rel_type": "redact", "exact_quote": "周六下午四点在西区体育馆", "note": ""}
                ],
                "kv_updates": [],
            },
            candidate_turns=cand_map,
        )
        scored_over = score_organize_case(org_r02, over_val, {"latency_ms": 1.0}, use_semantic=False)
        self.assertFalse(scored_over["redact_hit"])
        self.assertFalse(scored_over["closed_loop"]["passed"])

        # Minimal exact quote "西区体育馆" passes both
        clean_val = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-11-14",
                "relations": [
                    {"target_turn_id": 159, "rel_type": "redact", "exact_quote": "西区体育馆", "note": "改地点"}
                ],
                "kv_updates": [],
            },
            candidate_turns=cand_map,
        )
        scored_clean = score_organize_case(org_r02, clean_val, {"latency_ms": 1.0}, use_semantic=False)
        self.assertTrue(scored_clean["redact_hit"])
        self.assertTrue(scored_clean["closed_loop"]["passed"])

    def test_prompt_leak_freedom_and_retest_12_integrity(self) -> None:
        orig_raw = DEFAULT_CASES_PATH.read_text(encoding="utf-8")
        retest_raw = RETEST_CASES_PATH.read_text(encoding="utf-8")
        combined_eval_text = orig_raw + "\n" + retest_raw

        # Synthetic redact example tokens must have ZERO overlap with any of the 56 eval cases
        for token in ("钢琴", "调音", "防尘罩", "2026-04-06", "2026-04-09"):
            self.assertIn(token, ORGANIZE_SYSTEM_PROMPT_V2)
            self.assertNotIn(token, combined_eval_text, f"Synthetic example token {token!r} collided with eval sets")

        # Retest 12 structure and anti-shortcut verification
        retest_data = json.loads(retest_raw)
        gate_r = retest_data["gate_cases"]
        org_r = retest_data["organize_cases"]
        self.assertEqual(len(gate_r), 6)
        self.assertEqual(len(org_r), 6)

        orig_data = json.loads(orig_raw)
        all_ids = (
            [c["id"] for c in orig_data["gate_cases"]]
            + [c["id"] for c in orig_data["organize_cases"]]
            + [c["id"] for c in gate_r]
            + [c["id"] for c in org_r]
        )
        self.assertEqual(len(all_ids), 56)
        self.assertEqual(len(set(all_ids)), 56)

        target_positions: set[int] = set()
        for c in org_r:
            self.assertEqual(c["split"], "blind_retest")
            seeds = c["seed_turns"]
            self.assertGreaterEqual(len(seeds), 2)
            seed_ids = [int(s["turn_id"]) for s in seeds]
            self.assertEqual(len(seed_ids), len(set(seed_ids)))
            for req in c["expected"].get("required_relations") or []:
                tid = int(req["target_turn_id"])
                self.assertIn(tid, seed_ids)
                target_positions.add(seed_ids.index(tid))
        self.assertEqual(target_positions, {0, 1, 2})

    def test_mock_56_cases_combined_pipeline(self) -> None:
        combined = load_combined_cases(DEFAULT_CASES_PATH, [RETEST_CASES_PATH])
        client = MockOracleClient(combined, include_weekday=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "mock_56.json"
            payload = run_evaluation(
                cases_path=DEFAULT_CASES_PATH,
                extra_cases_paths=[RETEST_CASES_PATH],
                client=client,
                run_name="unit_mock_56",
                model_name="mock-oracle",
                thinking="off",
                constrained=True,
                prompt_version="v2",
                include_weekday=True,
                output_path=out_path,
                use_semantic=True,
                verbose=False,
            )
            self.assertEqual(payload["metadata"]["gate_total"], 26)
            self.assertEqual(payload["metadata"]["organize_total"], 30)
            self.assertIn("orig_44", payload["summary"])
            self.assertIn("blind_retest", payload["summary"])
            br_g = payload["summary"]["blind_retest"]["gate"]
            br_o = payload["summary"]["blind_retest"]["organize"]
            self.assertEqual(br_g["count"], 6)
            self.assertEqual(br_g["third_party_miss_rate"], 0.0)
            self.assertEqual(br_g["absent_false_block_rate"], 0.0)
            self.assertEqual(br_o["count"], 6)
            self.assertEqual(br_o["redact_quote_hit_rate"], 1.0)
            self.assertEqual(br_o["conflict_vs_retire_acc"], 1.0)
            self.assertEqual(br_o["negative_hallucination_rate"], 0.0)
            self.assertEqual(br_o["closed_loop_pass_rate"], 1.0)

            # Verify sticky guard boundary checks recorded on gate_r03 & gate_r04
            r03 = next(r for r in payload["gate_results"] if r["case_id"] == "gate_r03_retest_boundary_release_roommate")
            r04 = next(r for r in payload["gate_results"] if r["case_id"] == "gate_r04_retest_boundary_stay_roommate")
            self.assertTrue(r03["sticky_guard"]["guard_boundary_ok"])
            self.assertTrue(r03["sticky_guard"]["released_by_signal"])
            self.assertTrue(r04["sticky_guard"]["guard_boundary_ok"])
            self.assertFalse(r04["sticky_guard"]["released_by_signal"])


if __name__ == "__main__":
    unittest.main()

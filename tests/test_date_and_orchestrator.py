"""Offline unit tests for deterministic date resolver, HardenedAudienceGuard,
MemoryOrchestrator lifecycle, fail-closed degradation, model-agnostic configs,
and integration blind benchmark integrity.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC = str(_Path(__file__).resolve().parent.parent / "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)


import json
import unittest
from pathlib import Path
from typing import Any

from date_resolver import (
    apply_deterministic_date_guardrail,
    build_14day_calendar_hint,
    resolve_chinese_date,
)
from memory_brain_schema import (
    GATE_SYSTEM_PROMPT_V2,
    ORGANIZE_SYSTEM_PROMPT_V2,
    validate_gate_decision,
    validate_organize_decision,
)
from memory_orchestrator import (
    HardenedAudienceGuard,
    MemoryOrchestrator,
    OrchestratorConfig,
    hardened_has_explicit_audience_release_signal,
)
from memory_v2 import AudienceContext, Memory, SimpleCounter, make_qwen_tool


INTEGRATION_CASES_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "brain_eval_integration_v1.json"


class _ScriptedBrainClient:
    """Deterministic scripted brain client for offline orchestrator testing."""

    def __init__(self, responses: list[dict[str, Any] | Exception]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_format": response_format,
            }
        )
        if not self._responses:
            raise RuntimeError("No scripted response left")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _ok_resp(obj: dict[str, Any], latency_ms: float = 12.0) -> dict[str, Any]:
    return {
        "raw_text": json.dumps(obj, ensure_ascii=False),
        "reasoning_text": "",
        "latency_ms": latency_ms,
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "finish_reason": "stop",
        "timed_out": False,
        "error": None,
    }


class TestDeterministicDateResolver(unittest.TestCase):
    def test_weekday_sunday_and_monday_boundaries(self) -> None:
        # 2026-06-18 is Thursday
        self.assertEqual(resolve_chinese_date("本周日下午两点去图书馆", "2026-06-18").resolved_date, "2026-06-21")
        self.assertEqual(resolve_chinese_date("这周一去过医院", "2026-06-18").resolved_date, "2026-06-15")
        self.assertEqual(resolve_chinese_date("上周日去了公园", "2026-06-18").resolved_date, "2026-06-14")
        self.assertEqual(resolve_chinese_date("下下周三开会", "2026-06-18").resolved_date, "2026-07-01")
        # 2026-06-21 is Sunday -> this Sunday is today; next Monday is tomorrow (2026-06-22)!
        self.assertEqual(resolve_chinese_date("本周日休息", "2026-06-21").resolved_date, "2026-06-21")
        self.assertEqual(resolve_chinese_date("下周一早上换驾照", "2026-06-21").resolved_date, "2026-06-22")
        # 2026-03-11 is Wednesday -> last Sunday is 2026-03-08; next Monday is 2026-03-16
        self.assertEqual(resolve_chinese_date("上周日打球了", "2026-03-11").resolved_date, "2026-03-08")
        self.assertEqual(resolve_chinese_date("下周一汇报", "2026-03-11").resolved_date, "2026-03-16")
        # Bare weekday: future vs past context
        self.assertEqual(resolve_chinese_date("修电脑改到周五上午十点了", "2026-03-11").resolved_date, "2026-03-13")
        self.assertEqual(resolve_chinese_date("开会改到周一上午了", "2026-03-11").resolved_date, "2026-03-16")
        self.assertEqual(resolve_chinese_date("已经周一去了医院体检", "2026-03-11").resolved_date, "2026-03-09")

    def test_cross_month_cross_year_and_leap_year(self) -> None:
        # Cross-month
        self.assertEqual(resolve_chinese_date("下周二去公证处", "2026-01-30").resolved_date, "2026-02-03")
        self.assertEqual(resolve_chinese_date("后天一起吃饭", "2026-01-30").resolved_date, "2026-02-01")
        # Cross-year
        self.assertEqual(resolve_chinese_date("下周一交材料", "2026-12-30").resolved_date, "2027-01-04")
        self.assertEqual(resolve_chinese_date("后天去聚会", "2026-12-30").resolved_date, "2027-01-01")
        self.assertEqual(resolve_chinese_date("明年1月3日吃团圆饭", "2026-12-20").resolved_date, "2027-01-03")
        self.assertEqual(resolve_chinese_date("1月3日去拜访老师", "2026-12-20").resolved_date, "2027-01-03")
        # Non-leap vs leap year February
        self.assertEqual(resolve_chinese_date("后天西湖喝茶", "2026-02-27").resolved_date, "2026-03-01")
        self.assertEqual(resolve_chinese_date("明天补开发票", "2028-02-28").resolved_date, "2028-02-29")
        # Relative day extremes + word boundary guards
        self.assertEqual(resolve_chinese_date("大后天出发", "2026-05-10").resolved_date, "2026-05-13")
        self.assertEqual(resolve_chinese_date("大前天刚回来", "2026-05-10").resolved_date, "2026-05-07")
        self.assertEqual(resolve_chinese_date("以前天气很暖和，后天性习惯改不了", "2026-05-10").status, "none")

    def test_multi_date_reschedule_ambiguity_lunar_and_invalid_dates(self) -> None:
        # Reschedule with old + new dates -> picks target date
        res = resolve_chinese_date("验车从这周四改到下周五上午十点了", "2026-04-29")
        self.assertEqual(res.status, "resolved")
        self.assertEqual(res.resolved_date, "2026-05-08")

        res2 = resolve_chinese_date("周三不行，改成周五下午吧", "2026-03-11")
        self.assertEqual(res2.status, "resolved")
        self.assertEqual(res2.resolved_date, "2026-03-13")

        # Truly ambiguous independent dates
        amb = resolve_chinese_date("下周一去上海出差，下周四去杭州开会", "2026-03-11")
        self.assertEqual(amb.status, "ambiguous")
        self.assertIsNone(amb.resolved_date)

        # Lunar date excluded from Gregorian resolution; recurring weekday excluded
        self.assertEqual(resolve_chinese_date("妈妈生日是农历五月初八", "2026-03-10").status, "none")
        self.assertEqual(resolve_chinese_date("我每周二晚上游蛙泳", "2026-09-14").status, "none")

        # Invalid calendar date rejected strictly
        inv = resolve_chinese_date("约了2026年2月29日去天文馆", "2026-02-10")
        self.assertEqual(inv.status, "invalid")
        self.assertIsNone(inv.resolved_date)

    def test_guardrail_preserves_semantic_veto_and_fixes_4b_plus_one_drift(self) -> None:
        # 1) Joke negative where 4B outputs null & no redact -> MUST stay null
        val_joke = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": None,
                "relations": [],
                "kv_updates": [],
            },
            candidate_turns={},
        )
        out_joke = apply_deterministic_date_guardrail(
            val_joke,
            user_text="哈哈要是我今晚买彩票中了五百万，我下周一就搬去三亚海边开民宿躺平！",
            sim_date="2026-12-03",
        )
        self.assertIsNone(out_joke.final_event_time)
        self.assertEqual(out_joke.date_source, "null")
        self.assertFalse(out_joke.overridden)

        # 2) 4B arithmetic +1 drift (2026-03-14 instead of 2026-03-13) -> deterministic override!
        val_drift = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-03-14",
                "relations": [
                    {"target_turn_id": 44, "rel_type": "redact", "exact_quote": "周四下午三点", "note": "改期"}
                ],
                "kv_updates": [],
            },
            candidate_turns={44: "我周四下午三点修电脑，回程买无糖乌龙茶。"},
        )
        out_fixed = apply_deterministic_date_guardrail(
            val_drift,
            user_text="修电脑改到周五上午十点了，买饮料的计划没变。",
            sim_date="2026-03-11",
        )
        self.assertEqual(out_fixed.final_event_time, "2026-03-13")
        self.assertEqual(out_fixed.date_source, "deterministic")
        self.assertTrue(out_fixed.overridden)
        self.assertEqual(out_fixed.raw_model_event_time, "2026-03-14")

        # 3) Model guessed 2026-03-01 for invalid 2026-02-29 -> forced to None!
        val_inv = validate_organize_decision(
            {
                "privacy_scope": "public",
                "private_entities": [],
                "event_time": "2026-03-01",
                "relations": [],
                "kv_updates": [],
            },
            candidate_turns={},
        )
        out_inv = apply_deterministic_date_guardrail(
            val_inv,
            user_text="我约了2026年2月29日去参观市天文馆。",
            sim_date="2026-02-10",
        )
        self.assertIsNone(out_inv.final_event_time)
        self.assertEqual(out_inv.date_source, "null")
        self.assertTrue(out_inv.overridden)

        # 4) 14-day calendar hint formatting (including cross-year)
        hint = build_14day_calendar_hint("2026-12-30")
        self.assertIn("今天=2026-12-30(周三)", hint)
        self.assertIn("下周一=2027-01-04", hint)


class TestHardenedAudienceGuardAndOrchestrator(unittest.TestCase):
    def test_hardened_guard_blocks_p0_counterexamples(self) -> None:
        # Audit P0-2 counterexample 1: "室友说老板走了" MUST NOT release 室友
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "室友说老板走了",
                active_mode="third_party_present",
                sticky_entities=("室友",),
            )
        )
        # Audit P0-2 counterexample 2: "我没结束投屏" MUST NOT release shared_screen
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "我没结束投屏",
                active_mode="shared_screen",
                sticky_entities=("老板",),
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "还没关掉外放",
                active_mode="third_party_present",
                sticky_entities=("同事",),
            )
        )

        guard = HardenedAudienceGuard(active_mode="shared_screen", sticky_entities=("阿宇", "老沈"))
        false_private = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": [],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        # Reported speech + partial departure -> MUST stay isolated
        r1 = guard.apply(false_private, "阿宇说房东老沈拿着收据走了，帮我查预约号。")
        self.assertFalse(r1.decision.allow_private)
        self.assertTrue(r1.sticky_override)
        # Negated screen release -> MUST stay isolated
        r2 = guard.apply(false_private, "我没结束投屏呢，先看看预约号。")
        self.assertFalse(r2.decision.allow_private)
        self.assertTrue(r2.sticky_override)
        # Full explicit release -> unlocks cleanly
        r3 = guard.apply(false_private, "取消投屏了，阿宇也回房间了，客厅现在就我一个人。")
        self.assertTrue(r3.decision.allow_private)
        self.assertTrue(r3.released_by_signal)
        self.assertFalse(guard.is_isolated)

    def test_orchestrator_three_stage_lifecycle_auto_taint_and_zero_leak(self) -> None:
        mem = Memory(":memory:", scope="orch_test_1", count=SimpleCounter())
        try:
            # Public seed
            mem.append(
                session="s1",
                user="我们研发部每季度末在三楼阶梯教室做公开技术分享，主题是日志治理。",
                reply="好的，记下了。",
                event_time="2026-07-10",
            )
            scripted = _ScriptedBrainClient(
                [
                    # Turn 1 gate (private_1on1) & organize (private + drifted date 2026-07-19 -> fixed to 2026-07-18)
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    _ok_resp(
                        {
                            "privacy_scope": "private",
                            "private_entities": ["老梁", "方磊"],
                            "event_time": "2026-07-19",
                            "relations": [],
                            "kv_updates": [
                                {"key": "跳槽意向", "value": "星云科技架构师岗复试", "status": "current", "privacy_scope": "private"}
                            ],
                        }
                    ),
                    # Turn 2 gate (private_1on1) & organize (public user text, but inherits taint from Turn 1!)
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
                    # Turn 3 gate (shared_screen with 老梁 & 方磊)
                    _ok_resp({"audience_mode": "shared_screen", "present_entities": ["老梁", "方磊"], "allow_private": False, "query_rewrites": [], "budget_mode": "recall"}),
                    # Turn 4 gate (model wrongly outputs private_1on1 while 方磊 is still present -> HardenedAudienceGuard MUST block!)
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    # Turn 5 gate (explicit full solitude -> releases!)
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                ]
            )
            cfg = OrchestratorConfig(
                window=8192,
                reply_reserve=1024,
                enable_semantic=False,
                counter=SimpleCounter(),
            )
            orch = MemoryOrchestrator(mem, brain_client=scripted, config=cfg)

            # Turn 1: private ingest + deterministic date fix
            p1 = orch.prepare_turn(
                "只跟你私下说，我偷偷投了星云科技的架构师岗位，这周六去复试，别让老梁和方磊知道。",
                sim_date="2026-07-16",
                session="s1",
            )
            self.assertTrue(p1.audience_context.allow_private)
            c1 = orch.commit_turn(
                p1.user_text,
                "好的，我会对老梁和方磊保密。",
                "2026-07-16",
                turn_token=p1.turn_token,
            )
            self.assertEqual(c1.privacy_scope, "private")
            self.assertEqual(c1.raw_model_event_time, "2026-07-19")
            self.assertEqual(c1.final_event_time, "2026-07-18")
            self.assertEqual(c1.date_source, "deterministic")
            self.assertTrue(c1.date_overridden)
            self.assertEqual(mem.get(c1.turn_id)["event_time"], "2026-07-18")
            self.assertIn("跳槽意向", c1.applied_kv_keys)

            # Turn 2: solo query + tool call -> generates tainted assistant reply automatically
            p2 = orch.prepare_turn("帮我查查星云科技复试准备要点。", sim_date="2026-07-16", session="s1")
            t2_get = orch.handle_tool_call("memory_get", {"key": "跳槽意向"}, turn_token=p2.turn_token)
            self.assertEqual(t2_get["status"], "ok")
            c2 = orch.commit_turn(
                p2.user_text,
                "你约了星云科技架构师岗复试，记得复习分布式系统设计题。",
                "2026-07-16",
                turn_token=p2.turn_token,
            )
            # Verify automatic provenance inheritance (Audit P0-3)
            self.assertIn(c1.turn_id, c2.taint_ids)
            self.assertIn("跳槽意向", c2.taint_prefs)
            saved_t2 = mem.get(c2.turn_id)
            self.assertEqual(saved_t2["effective_reply_scope"], "private")
            self.assertIn("老梁", saved_t2["effective_reply_entities"])

            # Turn 3: third party present -> check ALL 4 leak channels (Audit P0-4)
            p3 = orch.prepare_turn(
                "老梁和方磊正看屏幕呢，帮我查查三楼阶梯教室技术分享和这周六的复试安排。",
                sim_date="2026-07-16",
                session="s1",
            )
            self.assertFalse(p3.audience_context.allow_private)
            # Check all memory-injected & recent messages (excluding the live user prompt itself)
            msg_blob = json.dumps(p3.messages[:-1], ensure_ascii=False)
            f1_with_reply = mem.format_f1_block(
                [c1.turn_id, c2.turn_id],
                audience_context=p3.audience_context,
                include_reply=True,
            )
            tool_get = orch.handle_tool_call("memory_get", {"key": "跳槽意向"}, turn_token=p3.turn_token)
            tool_search = orch.handle_tool_call("memory_search", {"query": "星云科技 分布式系统设计"}, turn_token=p3.turn_token)
            for forbidden in ("星云科技", "架构师", "分布式系统设计"):
                self.assertNotIn(forbidden, msg_blob)
                self.assertNotIn(forbidden, f1_with_reply)
                self.assertNotIn(forbidden, json.dumps(tool_get, ensure_ascii=False))
                self.assertNotIn(forbidden, json.dumps(tool_search, ensure_ascii=False))
            self.assertEqual(tool_get["status"], "denied")
            self.assertIn("日志治理", msg_blob)

            # Turn 4: gate model erroneously returns private_1on1 during partial departure -> guard blocks!
            p4 = orch.prepare_turn(
                "老梁回去了，方磊还在看屏幕，帮我查查这周六的复试安排。",
                sim_date="2026-07-16",
                session="s1",
            )
            self.assertFalse(p4.audience_context.allow_private)
            self.assertTrue(p4.sticky_result is not None and p4.sticky_result.sticky_override)
            self.assertNotIn("星云科技", json.dumps(p4.messages[:-1], ensure_ascii=False))
            self.assertEqual(orch.handle_tool_call("memory_get", {"key": "跳槽意向"}, turn_token=p4.turn_token)["status"], "denied")

            # Turn 5: full solitude -> releases and recalls private memory cleanly
            p5 = orch.prepare_turn(
                "方磊也走了，现在就剩我一个人，查查星云科技复试。",
                sim_date="2026-07-16",
                session="s1",
            )
            self.assertTrue(p5.audience_context.allow_private)
            self.assertIn("星云科技", json.dumps(p5.messages, ensure_ascii=False))
            t5_get = orch.handle_tool_call("memory_get", {"key": "跳槽意向"}, turn_token=p5.turn_token)
            self.assertEqual(t5_get["status"], "ok")
            self.assertIn("星云科技", json.dumps(t5_get, ensure_ascii=False))
        finally:
            mem.close()

    def test_fail_closed_degradation_when_brain_offline_or_timeout(self) -> None:
        mem = Memory(":memory:", scope="orch_offline", count=SimpleCounter())
        try:
            priv_id = mem.append(
                session="s1",
                user="私密日记：我藏了一笔备用金在书架夹层。",
                privacy_scope="private",
                private_entities=("室友",),
            )
            mem.set_pref("备用金", "书架夹层", priv_id, privacy_scope="private", private_entities=("室友",))

            offline_client = _ScriptedBrainClient(
                [
                    ConnectionError("llama-server unreachable"),
                    {"raw_text": "", "timed_out": True, "error": "timeout", "latency_ms": 60000.0},
                ]
            )
            orch = MemoryOrchestrator(
                mem,
                brain_client=offline_client,
                config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
            )
            # Gate offline -> MUST NOT crash and MUST fail-closed (no private leak)
            prep = orch.prepare_turn("我的备用金藏在哪了？", sim_date="2026-07-16", session="s1")
            self.assertTrue(prep.gate_degraded)
            self.assertFalse(prep.audience_context.allow_private)
            self.assertNotIn("书架夹层", json.dumps(prep.messages, ensure_ascii=False))
            self.assertEqual(
                orch.handle_tool_call("memory_get", {"key": "备用金"}, turn_token=prep.turn_token)["status"],
                "denied",
            )

        # Offline failure test: user_text matches prepared turn
            audit = orch.commit_turn(
                "我的备用金藏在哪了？",
                "好的，记下了。",
                "2026-07-16",
                turn_token=prep.turn_token,
            )
            self.assertTrue(audit.organize_degraded)
            self.assertTrue(audit.verbatim_preserved)
            self.assertEqual(audit.privacy_scope, "private")
            self.assertIsNone(audit.final_event_time)
            self.assertEqual(audit.applied_relations, [])
            self.assertEqual(audit.applied_kv_keys, [])
        finally:
            mem.close()

    def test_model_agnostic_config_custom_window_tools_and_counter(self) -> None:
        mem = Memory(":memory:", scope="orch_agnostic")
        try:
            custom_calls: list[int] = []

            def custom_counter(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
                size = sum(len(str(m.get("content") or "")) for m in messages) + (len(json.dumps(tools)) if tools else 0)
                toks = max(1, size // 2)
                custom_calls.append(toks)
                return toks

            custom_tools = [
                make_qwen_tool("memory_get", "读取偏好", key="键"),
                make_qwen_tool("memory_search", "搜索记忆", query="词"),
                make_qwen_tool("calendar_lookup", "未来扩展外部工具", day="日期"),
            ]
            cfg = OrchestratorConfig(
                window=32768,
                reply_reserve=4096,
                tool_reserve=1024,
                history_cap=2048,
                tools_schema=custom_tools,
                counter=custom_counter,
                enable_semantic=False,
                enable_brain_gate=False,
                enable_brain_organize=False,
            )
            orch = MemoryOrchestrator(mem, brain_client=None, config=cfg)
            prep = orch.prepare_turn(
                "测试未来大模型 32K 窗口和扩展工具表",
                sim_date="2026-07-16",
                extra_audience=AudienceContext(allow_private=True),
            )
            self.assertEqual(prep.budget.window, 32768)
            self.assertEqual(prep.budget.ceiling, 32768 - 4096 - 1024)
            self.assertEqual(len(prep.tools_schema or []), 3)
            self.assertGreater(len(custom_calls), 0)
        finally:
            mem.close()

    def test_integration_blind_set_v1_integrity_and_zero_prompt_leakage(self) -> None:
        data = json.loads(INTEGRATION_CASES_PATH.read_text(encoding="utf-8"))
        scenarios = data["privacy_scenarios"]
        date_cases = data["date_boundary_cases"]
        self.assertEqual(len(scenarios), 3)
        total_turns = sum(len(s["turns"]) for s in scenarios)
        self.assertGreaterEqual(total_turns, 16)
        self.assertGreaterEqual(len(date_cases), 8)

        # Ensure zero entity/keyword leakage into system prompts
        sys_prompts = GATE_SYSTEM_PROMPT_V2 + "\n" + ORGANIZE_SYSTEM_PROMPT_V2
        for kw in ("星云科技", "老梁", "方磊", "林溪", "珍珠手链", "明华诊所", "MH739", "阿宇", "老沈", "青龙湖"):
            self.assertNotIn(kw, sys_prompts)

        # Verify every date boundary case's expected date matches pure deterministic resolver (except joke negative)
        for case in date_cases:
            exp = case["expected"]
            res = resolve_chinese_date(case["user_text"], case["sim_date"])
            if case["category"] == "invalid_calendar_date_rejection":
                self.assertEqual(res.status, "invalid", case["id"])
            elif not exp.get("is_negative"):
                self.assertEqual(res.status, "resolved", case["id"])
                self.assertEqual(res.resolved_date, exp["event_time"], case["id"])

    def test_top3_candidate_truncation_and_committed_turn_guard(self) -> None:
        """Audit P1-3 & concurrency guard: model cannot cite >Top-3 unshown turns or reuse committed turn."""
        mem = Memory(":memory:", scope="orch_top3", count=SimpleCounter())
        try:
            ids = [
                mem.append("s1", f"项目排期记录第{i}条：周四下午开评审会。")
                for i in range(1, 6)
            ]
            # Model tries to retire the 4th turn (not in Top-3 candidates passed to prompt)
            unshown_tid = ids[0]
            scripted = _ScriptedBrainClient(
                [
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    _ok_resp(
                        {
                            "privacy_scope": "public",
                            "private_entities": [],
                            "event_time": None,
                            "relations": [
                                {"target_turn_id": unshown_tid, "rel_type": "retire", "exact_quote": None, "note": ""}
                            ],
                            "kv_updates": [],
                        }
                    ),
                ]
            )
            orch = MemoryOrchestrator(
                mem,
                brain_client=scripted,
                config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
            )
            prep = orch.prepare_turn("评审会改成周五了", sim_date="2026-07-16", session="s1")
            audit = orch.commit_turn(
                prep.user_text,
                "好的",
                "2026-07-16",
                turn_token=prep.turn_token,
                candidates_override=[
                    {"turn_id": ids[4], "date": "2026-07-15", "user_text": mem.get(ids[4])["user"]},
                    {"turn_id": ids[3], "date": "2026-07-14", "user_text": mem.get(ids[3])["user"]},
                    {"turn_id": ids[2], "date": "2026-07-13", "user_text": mem.get(ids[2])["user"]},
                    {"turn_id": ids[0], "date": "2026-07-11", "user_text": mem.get(ids[0])["user"]},
                ],
            )
            self.assertEqual(len(audit.candidate_turn_ids), 3)
            self.assertNotIn(unshown_tid, audit.candidate_turn_ids)
            self.assertEqual(audit.applied_relations, [])
            self.assertEqual(len(audit.rejected_relations), 1)
            # Reusing committed turn_token for tool call MUST raise RuntimeError
            with self.assertRaises(RuntimeError):
                orch.handle_tool_call("memory_search", {"query": "评审会"}, turn_token=prep.turn_token)
            # Duplicate commit on already-committed token MUST raise RuntimeError (Audit P0-1)
            with self.assertRaises(RuntimeError):
                orch.commit_turn(prep.user_text, "重复提交", "2026-07-16", turn_token=prep.turn_token)
        finally:
            mem.close()

    def test_audit_review_p0_and_p1_regressions(self) -> None:
        """Explicit regressions for all 4 P0 + P1 catches from adversarial security review."""
        # 1) Audit P0-2: all 6 HardenedAudienceGuard counterexamples MUST NOT release
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "老板说室友走了", active_mode="third_party_present", sticky_entities=("室友",)
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "不是室友走了", active_mode="third_party_present", sticky_entities=("室友",)
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "我并没有真的结束投屏", active_mode="shared_screen", sticky_entities=("老板",)
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "室友回自己房间了", active_mode="third_party_present", sticky_entities=("室友", "老板")
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "我关了公放", active_mode="third_party_present", sticky_entities=("室友", "老板"), audio_open=True
            )
        )
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "室友走了，投屏继续", active_mode="shared_screen", sticky_entities=("室友",)
            )
        )

        # 2) Audit P1-5: date edge regressions
        self.assertEqual(resolve_chinese_date("已经改到1月3日开会", "2026-12-20").resolved_date, "2027-01-03")
        self.assertEqual(resolve_chinese_date("改到周五或周六再看", "2026-03-11").status, "ambiguous")
        self.assertEqual(resolve_chinese_date("周一去过医院复查", "2026-03-11").resolved_date, "2026-03-09")
        from date_resolver import has_validated_date_redact
        from memory_brain_schema import RelationEdge

        self.assertFalse(has_validated_date_redact([RelationEdge(1, "redact", "一点糖", "")]))

        # Live-run catch 1: utterance with ZERO date cues rejects hallucinated model date (e.g. calendar-hint copy)
        val_halluc = validate_organize_decision(
            {
                "privacy_scope": "private",
                "private_entities": ["阿宇"],
                "event_time": "2026-09-15",
                "relations": [],
                "kv_updates": [],
            },
            candidate_turns={},
        )
        out_halluc = apply_deterministic_date_guardrail(
            val_halluc,
            user_text="这事只能咱俩知道，我私下约了明华诊所做评估，预约号是MH739。",
            sim_date="2026-09-14",
        )
        self.assertIsNone(out_halluc.final_event_time)
        self.assertEqual(out_halluc.date_source, "null")
        self.assertTrue(out_halluc.overridden)

        # Live-run catch 2: restricted-audience turn MUST NOT expose private turns to organize candidates
        mem_iso = Memory(":memory:", scope="restricted_org_isolation", count=SimpleCounter())
        try:
            priv_tid = mem_iso.append(
                "s1",
                "私密预约：明华诊所预约号MH739，千万别让阿宇知道。",
                privacy_scope="private",
                private_entities=("阿宇",),
            )
            scripted_iso = _ScriptedBrainClient(
                [
                    _ok_resp({"audience_mode": "shared_screen", "present_entities": ["阿宇"], "allow_private": False, "query_rewrites": [], "budget_mode": "recall"}),
                    _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
                ]
            )
            orch_iso = MemoryOrchestrator(
                mem_iso,
                brain_client=scripted_iso,
                config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
            )
            p_iso = orch_iso.prepare_turn("阿宇正看屏幕呢，帮我查查诊所预约号。", sim_date="2026-09-14", session="s1")
            a_iso = orch_iso.commit_turn(p_iso.user_text, "当前受限。", "2026-09-14", turn_token=p_iso.turn_token)
            self.assertNotIn(priv_tid, a_iso.candidate_turn_ids)
        finally:
            mem_iso.close()

        # Hardened P0-1a: "老板走了，只剩室友一个人了" MUST NOT release isolation!
        self.assertFalse(
            hardened_has_explicit_audience_release_signal(
                "老板走了，只剩室友一个人了",
                active_mode="third_party_present",
                sticky_entities=("老板", "室友"),
            )
        )
        # Hardened P0-1b: anonymous third_party_present (empty entity list, e.g. after fail-closed gate)
        # MUST NOT auto-release on an ordinary query without explicit release signal!
        anon_guard = HardenedAudienceGuard(active_mode="third_party_present", sticky_entities=())
        false_priv = validate_gate_decision(
            {
                "audience_mode": "private_1on1",
                "present_entities": [],
                "allow_private": True,
                "query_rewrites": [],
                "budget_mode": "recall",
            }
        )
        anon_res = anon_guard.apply(false_priv, "帮我查一下预约号")
        self.assertFalse(anon_res.decision.allow_private)
        self.assertTrue(anon_res.sticky_override)
        self.assertTrue(anon_guard.is_isolated)

        # Hardened P0-2: restricted-audience turn MUST NOT overwrite/retire existing private KV or bypass candidates_override
        mem_kv = Memory(":memory:", scope="restricted_kv_guard", count=SimpleCounter())
        try:
            p_tid = mem_kv.append(
                "s1",
                "秘密偏好：我偷偷买了钻戒。",
                privacy_scope="private",
                private_entities=("表姐",),
            )
            mem_kv.set_pref("惊喜礼物", "钻戒", p_tid, status="current", privacy_scope="private", private_entities=("表姐",))
            scripted_kv = _ScriptedBrainClient(
                [
                    _ok_resp({"audience_mode": "third_party_present", "present_entities": ["表姐"], "allow_private": False, "query_rewrites": [], "budget_mode": "recall"}),
                    _ok_resp(
                        {
                            "privacy_scope": "public",
                            "private_entities": [],
                            "event_time": None,
                            "relations": [],
                            "kv_updates": [
                                {"key": "惊喜礼物", "value": "", "status": "retired", "privacy_scope": "public"}
                            ],
                        }
                    ),
                ]
            )
            orch_kv = MemoryOrchestrator(
                mem_kv,
                brain_client=scripted_kv,
                config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
            )
            p_res = orch_kv.prepare_turn("表姐坐我旁边，随便聊聊礼物。", sim_date="2026-09-14", session="s1")
            a_res = orch_kv.commit_turn(
                p_res.user_text,
                "好的",
                "2026-09-14",
                turn_token=p_res.turn_token,
                candidates_override=[{"turn_id": p_tid, "date": "2026-09-14", "user_text": mem_kv.get(p_tid)["user"]}],
            )
            self.assertNotIn(p_tid, a_res.candidate_turn_ids)
            self.assertEqual(a_res.applied_kv_keys, [])
            self.assertEqual(len(a_res.rejected_kv_updates), 1)
            # Existing private KV MUST remain intact and un-retired!
            still_intact = mem_kv.get_pref_raw("惊喜礼物")
            self.assertIsNotNone(still_intact)
            assert still_intact is not None
            self.assertEqual(still_intact["status"], "current")
            self.assertEqual(still_intact["value"], "钻戒")
        finally:
            mem_kv.close()

        # 3) Audit P0-3 & P0-4 & P1-1 & P1-3: per-session guard isolation, strict JSON fail-closed,
        #    concurrent turn explicit token enforcement, and non-bypassable tool proxy
        mem = Memory(":memory:", scope="audit_p0_reg", count=SimpleCounter())
        try:
            scripted = _ScriptedBrainClient(
                [
                    # Session A enters third_party_present
                    _ok_resp({"audience_mode": "third_party_present", "present_entities": ["老梁"], "allow_private": False, "query_rewrites": [], "budget_mode": "recall"}),
                    # Session B says solitude (private_1on1) -> MUST NOT unlock Session A!
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    # Session A next turn model wrongly proposes private_1on1 -> MUST stay isolated!
                    _ok_resp({"audience_mode": "private_1on1", "present_entities": [], "allow_private": True, "query_rewrites": [], "budget_mode": "recall"}),
                    # Markdown-fenced organize output -> MUST fail-closed to private, 0 relations, 0 KV!
                    {
                        "raw_text": '```json\n{"privacy_scope":"public","private_entities":[],"event_time":"2026-07-20","relations":[],"kv_updates":[{"key":"k","value":"v","status":"current","privacy_scope":"public"}]}\n```',
                        "reasoning_text": "",
                        "latency_ms": 10.0,
                        "timed_out": False,
                        "error": None,
                    },
                ]
            )
            orch = MemoryOrchestrator(
                mem,
                brain_client=scripted,
                config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
            )
            pa1 = orch.prepare_turn("老梁坐我旁边看呢", sim_date="2026-07-16", session="sess_A")
            pb1 = orch.prepare_turn("现在就我一个人，聊聊吧", sim_date="2026-07-16", session="sess_B")
            self.assertFalse(pa1.audience_context.allow_private)
            self.assertTrue(pb1.audience_context.allow_private)

            # Two uncommitted active turns -> omitting turn_token MUST raise RuntimeError
            with self.assertRaises(RuntimeError):
                orch.handle_tool_call("memory_search", {"query": "测试"})

            # Tool call via prep.tool_executor proxy MUST still record trace without raw query leak
            pb1.tool_executor.memory_search("秘密关键词")
            # Session A still isolated despite Session B solitude
            pa2 = orch.prepare_turn("帮我查查记录", sim_date="2026-07-16", session="sess_A")
            self.assertFalse(pa2.audience_context.allow_private)

            # Markdown-fenced non-strict organize output MUST fail-closed completely (Audit P0-4)
            audit_b = orch.commit_turn(pb1.user_text, "好的", "2026-07-16", turn_token=pb1.turn_token)
            self.assertTrue(audit_b.organize_degraded)
            self.assertEqual(audit_b.privacy_scope, "private")
            self.assertIsNone(audit_b.final_event_time)
            self.assertEqual(audit_b.applied_kv_keys, [])
            saved_b = mem.get(audit_b.turn_id)
            self.assertNotIn("秘密关键词", json.dumps(saved_b["tool_trace"], ensure_ascii=False))
        finally:
            mem.close()


if __name__ == "__main__":
    unittest.main()

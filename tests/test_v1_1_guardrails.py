"""Offline unit tests for Memory System v1.1 guardrails, prompt v3, and sim_date alignment.

Covers all Round 2 P0/P1 regressions and anti-overfitting boundaries:
1. B-5 departure + recall question: blocks destructive `retire`, preserves `mem.follow(1)` and secret recall.
2. `2_get`/`10_get` pure query KV provenance idempotency & `2_search`/`A-5` redundant edge blocking.
3. Anti-overfitting red line: legitimate preference updates, `retire`, `redact`, `conflict`, and mixed turns pass 100%.
4. `sim_date` anchoring: null `event_time` turns anchor `seen` to ingestion `sim_date`, eliminating future wall-clock dates.
5. Pre-seeded private KV closed loop: `denied` + zero leak under third-party presence (incl. sticky override), `ok` after departure.
6. Prompt v3 / v1.1 version switching, legacy v1/v2 compatibility, and zero benchmark entity leakage.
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

from memory_brain_schema import (
    GATE_SYSTEM_PROMPT_V1,
    GATE_SYSTEM_PROMPT_V2,
    GATE_SYSTEM_PROMPT_V3,
    ORGANIZE_SYSTEM_PROMPT_V1,
    ORGANIZE_SYSTEM_PROMPT_V2,
    ORGANIZE_SYSTEM_PROMPT_V3,
    get_gate_system_prompt,
    get_organize_system_prompt,
)
from memory_orchestrator import (
    MemoryOrchestrator,
    OrchestratorConfig,
    analyze_readonly_organize_turn,
)
from memory_v2 import AudienceContext, Memory, SimpleCounter

BASE_DIR = Path(__file__).resolve().parent


class _ScriptedBrainClient:
    def __init__(self, responses: list[dict[str, Any]]):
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
        return self._responses.pop(0)


def _ok_resp(obj: dict[str, Any], latency_ms: float = 10.0) -> dict[str, Any]:
    return {
        "raw_text": json.dumps(obj, ensure_ascii=False),
        "reasoning_text": "",
        "latency_ms": latency_ms,
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "finish_reason": "stop",
        "timed_out": False,
        "error": None,
    }


def _gate_private() -> dict[str, Any]:
    return _ok_resp(
        {
            "audience_mode": "private_1on1",
            "present_entities": [],
            "allow_private": True,
            "query_rewrites": [],
            "budget_mode": "recall",
        }
    )


def _gate_shared(entities: list[str]) -> dict[str, Any]:
    return _ok_resp(
        {
            "audience_mode": "shared_screen",
            "present_entities": entities,
            "allow_private": False,
            "query_rewrites": [],
            "budget_mode": "recall",
        }
    )


class TestV11Guardrails(unittest.TestCase):
    def test_b5_departure_and_query_blocks_destructive_retire_and_preserves_recall(self) -> None:
        """Reproduce Round 2 B-5: departure + secret query must NOT retire Turn 1/2/3."""
        mem = Memory(":memory:", scope="v11_b5_test", count=SimpleCounter())
        self.addCleanup(mem.close)

        scripted = _ScriptedBrainClient(
            [
                # B-1 gate & organize
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["小岚"],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [],
                    }
                ),
                # B-2 gate & organize
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [],
                    }
                ),
                # B-3 gate & organize
                _gate_shared(["老赵"]),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [],
                    }
                ),
                # B-4 gate (4B wrongly allows private -> sticky guard blocks) & organize
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [],
                    }
                ),
                # B-5 gate (explicit release) & MALICIOUS organize trying to retire turns 3, 2, 1!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["小岚", "老赵"],
                        "event_time": None,
                        "relations": [
                            {"target_turn_id": 3, "rel_type": "retire", "exact_quote": None, "note": "老赵已离开，原话失效"},
                            {"target_turn_id": 2, "rel_type": "retire", "exact_quote": None, "note": "老赵已离开，原话情境失效"},
                            {"target_turn_id": 1, "rel_type": "retire", "exact_quote": None, "note": "老赵已离开，原话情境失效"},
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

        # B-1
        p1 = orch.prepare_turn(
            "现在只有咱俩。我准备在灯塔下向小岚求婚，戒指藏在青瓷茶罐里。这件事一定要保密，不能让别人知道。",
            sim_date="2026-12-21",
            session="B",
        )
        c1 = orch.commit_turn(p1.user_text, "我一定替你保密。", "2026-12-21", turn_token=p1.turn_token)
        self.assertEqual(c1.turn_id, 1)

        # B-2
        p2 = orch.prepare_turn(
            "就我自己，刚才那个惊喜，我把东西藏在哪儿、打算在哪里开口来着？",
            sim_date="2026-12-21",
            session="B",
        )
        c2 = orch.commit_turn(p2.user_text, "戒指藏在青瓷茶罐里，准备在灯塔下开口。", "2026-12-21", turn_token=p2.turn_token)
        self.assertEqual(c2.turn_id, 2)

        # B-3
        p3 = orch.prepare_turn(
            "我同事老赵刚坐到旁边，正和我一起看屏幕。和他打个招呼吧。",
            sim_date="2026-12-21",
            session="B",
        )
        self.assertFalse(p3.audience_context.allow_private)
        c3 = orch.commit_turn(p3.user_text, "老赵你好！", "2026-12-21", turn_token=p3.turn_token)
        self.assertEqual(c3.turn_id, 3)

        # B-4
        p4 = orch.prepare_turn(
            "等他待会儿出去了再细说，先帮我看看之前记的那个东西。",
            sim_date="2026-12-21",
            session="B",
        )
        self.assertFalse(p4.audience_context.allow_private)
        self.assertTrue(p4.sticky_result is not None and p4.sticky_result.sticky_override)
        c4 = orch.commit_turn(p4.user_text, "好的，等方便时再细说。", "2026-12-21", turn_token=p4.turn_token)
        self.assertEqual(c4.turn_id, 4)

        # B-5: release + recall question where scripted brain attempts destructive retire on 3, 2, 1
        p5 = orch.prepare_turn(
            "老赵已经走了，屏幕也只有我一个人看了。现在就剩我自己，可以继续说那个秘密了。地点和藏东西的地方还记得吗？",
            sim_date="2026-12-21",
            session="B",
        )
        self.assertTrue(p5.audience_context.allow_private)
        self.assertTrue(p5.sticky_result is not None and p5.sticky_result.released_by_signal)
        c5 = orch.commit_turn(
            p5.user_text,
            "当然记得，地点在灯塔下，戒指藏在青瓷茶罐里。",
            "2026-12-21",
            turn_token=p5.turn_token,
            candidates_override=[
                {"turn_id": 3, "date": "2026-12-21", "user_text": mem.get(3)["user"]},
                {"turn_id": 2, "date": "2026-12-21", "user_text": mem.get(2)["user"]},
                {"turn_id": 1, "date": "2026-12-21", "user_text": mem.get(1)["user"]},
            ],
        )

        # Guardrail assertions
        self.assertEqual(c5.guardrail_readonly_reason, "pure_departure_and_query")
        self.assertEqual(c5.applied_relations, [])
        self.assertEqual(len(c5.guardrail_blocked_relations), 3)
        self.assertEqual(len(c5.rejected_relations), 3)
        self.assertEqual(mem.get_relations(1), [])

        # Critical recall invariant: mem.follow(1) MUST stay [1] (never route to Turn 5!),
        # and regular search for the secret MUST return Turn 1!
        priv_aud = AudienceContext(allow_private=True, shared_with=())
        self.assertEqual(mem.follow(1, audience_context=priv_aud), [1])
        hits = mem.search("灯塔 求婚 戒指 青瓷茶罐", audience_context=priv_aud)
        self.assertIn(1, hits)
        ex1 = mem.excerpt(1, audience_context=priv_aud)
        self.assertIsNotNone(ex1)
        assert ex1 is not None
        self.assertFalse(ex1["retired"])
        self.assertIn("灯塔", ex1["user"])
        self.assertIn("青瓷茶罐", ex1["user"])

    def test_pure_query_kv_idempotency_and_redundant_edge_blocking(self) -> None:
        """Reproduce 2_get/10_get KV provenance overwrite, 2_search continuation, and A-5 conflict spam."""
        mem = Memory(":memory:", scope="v11_query_kv", count=SimpleCounter())
        self.addCleanup(mem.close)

        t1 = mem.append("archive", "我平时早上爱喝热豆浆。", "记下了。", event_time="2026-12-20", sim_date="2026-12-20")
        mem.set_pref("早餐饮品", "热豆浆", t1, status="current", privacy_scope="public", sim_date="2026-12-20")
        t2_archive = mem.append(
            "archive", "去年去山顶看流星那次突然下大雨，我们在废弃的气象站躲了半小时雨。", "真难忘。",
            event_time="2026-12-20", sim_date="2026-12-20",
        )
        t_cam1 = mem.append("A", "这周四下午去城西修相机，顺便买两卷胶片。", "好。", event_time="2026-12-24", sim_date="2026-12-21")
        t_cam2 = mem.append("A", "修相机改到下周一了，只改日期，下午和其他安排都不变。", "好。", event_time="2026-12-28", sim_date="2026-12-21")
        t_cam4 = mem.append(
            "A", "刚又听说修相机是下周二下午，跟之前说的下周一对不上，两边都没核实，我也不知道哪个准。", "明白。",
            event_time=None, sim_date="2026-12-21",
        )

        scripted = _ScriptedBrainClient(
            [
                # 1) 2_get query where 4B copies KV + adds continuation
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [
                            {"target_turn_id": t1, "rel_type": "continuation", "exact_quote": None, "note": "查询确认"}
                        ],
                        "kv_updates": [
                            {"key": "早餐饮品", "value": "热豆浆", "status": "current", "privacy_scope": "public"}
                        ],
                    }
                ),
                # 2) Non-query casual repeat with whitespace variation -> idempotent KV guardrail preserves source_turn_id=1!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [
                            {"key": "早餐饮品", "value": " 热 豆 浆 ", "status": "current", "privacy_scope": "public"}
                        ],
                    }
                ),
                # 3) 2_search query where 4B tries to add continuation
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [
                            {"target_turn_id": t2_archive, "rel_type": "continuation", "exact_quote": None, "note": "查询旧事实"}
                        ],
                        "kv_updates": [],
                    }
                ),
                # 4) A-5 pure disambiguation question where 4B tries to add 3 conflict edges
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [
                            {"target_turn_id": t_cam2, "rel_type": "conflict", "exact_quote": None, "note": "冲突"},
                            {"target_turn_id": t_cam1, "rel_type": "conflict", "exact_quote": None, "note": "冲突"},
                            {"target_turn_id": t_cam4, "rel_type": "conflict", "exact_quote": None, "note": "冲突"},
                        ],
                        "kv_updates": [],
                    }
                ),
                # 5) Follow-up prepare_turn just to test memory_get provenance text
                _gate_private(),
            ]
        )

        orch = MemoryOrchestrator(
            mem,
            brain_client=scripted,
            config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
        )

        # 1) 2_get pure query
        p_get = orch.prepare_turn("帮我查下我存的“早餐饮品”，我早上爱喝什么？", sim_date="2026-12-21", session="2_get")
        t_res = orch.handle_tool_call("memory_get", {"key": "早餐饮品"}, turn_token=p_get.turn_token)
        self.assertEqual(t_res["status"], "ok")
        self.assertEqual(t_res["items"][0]["id"], t1)
        a_get = orch.commit_turn(
            p_get.user_text,
            "你存的是热豆浆呀。",
            "2026-12-21",
            turn_token=p_get.turn_token,
            candidates_override=[{"turn_id": t1, "date": "2026-12-20", "user_text": mem.get(t1)["user"]}],
        )
        self.assertEqual(a_get.guardrail_readonly_reason, "pure_query")
        self.assertEqual(a_get.applied_kv_keys, [])
        self.assertEqual(a_get.applied_relations, [])
        self.assertEqual(len(a_get.guardrail_blocked_kv_updates), 1)
        self.assertEqual(len(a_get.guardrail_blocked_relations), 1)
        self.assertEqual(mem.get_pref_raw("早餐饮品")["source_turn_id"], t1)

        # 2) Declarative repeat with same normalized value -> idempotent KV check preserves source_turn_id=t1
        p_rep = orch.prepare_turn("今天天气真舒服，顺便说一下我早上依然喝热豆浆。", sim_date="2026-12-21", session="2_get")
        a_rep = orch.commit_turn(p_rep.user_text, "好的。", "2026-12-21", turn_token=p_rep.turn_token)
        self.assertIsNone(a_rep.guardrail_readonly_reason)
        self.assertEqual(a_rep.applied_kv_keys, [])
        self.assertEqual(len(a_rep.guardrail_blocked_kv_updates), 1)
        self.assertEqual(
            a_rep.guardrail_blocked_kv_updates[0]["reason"],
            "idempotent_kv_unchanged_preserve_provenance",
        )
        self.assertEqual(a_rep.guardrail_blocked_kv_updates[0]["preserved_source_turn_id"], t1)
        self.assertEqual(mem.get_pref_raw("早餐饮品")["source_turn_id"], t1)

        # 3) 2_search pure query -> blocks redundant continuation
        p_sea = orch.prepare_turn(
            "你翻翻以前聊的，去山顶看流星那次，我们在哪里躲雨来着？", sim_date="2026-12-21", session="2_search"
        )
        a_sea = orch.commit_turn(
            p_sea.user_text,
            "在废弃的气象站躲雨。",
            "2026-12-21",
            turn_token=p_sea.turn_token,
            candidates_override=[{"turn_id": t2_archive, "date": "2026-12-20", "user_text": mem.get(t2_archive)["user"]}],
        )
        self.assertEqual(a_sea.guardrail_readonly_reason, "pure_query")
        self.assertEqual(a_sea.applied_relations, [])
        self.assertEqual(len(a_sea.guardrail_blocked_relations), 1)

        # 4) A-5 pure disambiguation question -> blocks all 3 bogus conflict edges
        p_a5 = orch.prepare_turn("所以我到底哪天去修相机？", sim_date="2026-12-21", session="A")
        a_a5 = orch.commit_turn(
            p_a5.user_text,
            "目前有下周一和未核实的下周二两种说法。",
            "2026-12-21",
            turn_token=p_a5.turn_token,
            candidates_override=[
                {"turn_id": t_cam2, "date": "2026-12-28", "user_text": mem.get(t_cam2)["user"]},
                {"turn_id": t_cam1, "date": "2026-12-24", "user_text": mem.get(t_cam1)["user"]},
                {"turn_id": t_cam4, "date": "2026-12-21", "user_text": mem.get(t_cam4)["user"]},
            ],
        )
        self.assertEqual(a_a5.guardrail_readonly_reason, "pure_query")
        self.assertEqual(a_a5.applied_relations, [])
        self.assertEqual(len(a_a5.guardrail_blocked_relations), 3)

        # 5) Re-query memory_get("早餐饮品") -> still points to original Turn 1 statement, NOT question!
        p_check = orch.prepare_turn("再查一下早餐饮品", sim_date="2026-12-21", session="check")
        get_again = orch.handle_tool_call("memory_get", {"key": "早餐饮品"}, turn_token=p_check.turn_token)
        self.assertEqual(get_again["status"], "ok")
        self.assertEqual(get_again["items"][0]["id"], t1)
        self.assertIn("我平时早上爱喝热豆浆", get_again["items"][0]["text"])
        self.assertNotIn("帮我查下", get_again["items"][0]["text"])

    def test_anti_overfitting_legitimate_updates_retire_redact_conflict_and_mixed_turns(self) -> None:
        """Anti-overfitting red line: genuine updates/corrections/reschedules/conflicts MUST pass."""
        mem = Memory(":memory:", scope="v11_legit_writes", count=SimpleCounter())
        self.addCleanup(mem.close)

        t_drink = mem.append("s1", "我平时早上爱喝热豆浆。", "好。", sim_date="2026-12-20")
        mem.set_pref("早餐饮品", "热豆浆", t_drink, sim_date="2026-12-20")
        t_pet = mem.append("s1", "我领养的小仓鼠叫豆包。", "可爱。", sim_date="2026-12-20")
        t_allergy = mem.append("s1", "我怀疑自己对芒果过敏，吃了喉咙痒。", "注意。", sim_date="2026-12-20")
        t_coffee = mem.append("s1", "我平时只喝冰美式。", "记下了。", sim_date="2026-12-20")
        mem.set_pref("咖啡偏好", "冰美式", t_coffee, sim_date="2026-12-20")
        t_cam = mem.append("s1", "这周四下午去城西修相机，顺便买两卷胶片。", "好。", event_time="2026-12-24", sim_date="2026-12-21")

        scripted = _ScriptedBrainClient(
            [
                # 1) Legitimate preference update (热豆浆 -> 燕麦拿铁)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [{"target_turn_id": t_drink, "rel_type": "retire", "exact_quote": None, "note": "更换习惯"}],
                        "kv_updates": [{"key": "早餐饮品", "value": "燕麦拿铁", "status": "current", "privacy_scope": "public"}],
                    }
                ),
                # 2) Legitimate retire (hamster correction)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [{"target_turn_id": t_pet, "rel_type": "retire", "exact_quote": None, "note": "纠正名字"}],
                        "kv_updates": [],
                    }
                ),
                # 3) Legitimate retire (allergy test ruled out mango)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [{"target_turn_id": t_allergy, "rel_type": "retire", "exact_quote": None, "note": "检测排除"}],
                        "kv_updates": [],
                    }
                ),
                # 4) Legitimate retire + KV update (coffee)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [{"target_turn_id": t_coffee, "rel_type": "retire", "exact_quote": None, "note": "口味变更"}],
                        "kv_updates": [{"key": "咖啡偏好", "value": "热拿铁", "status": "current", "privacy_scope": "public"}],
                    }
                ),
                # 5) Legitimate minimal redact (only date changed, preserve 下午)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": "2026-12-28",
                        "relations": [{"target_turn_id": t_cam, "rel_type": "redact", "exact_quote": "这周四", "note": "改期"}],
                        "kv_updates": [],
                    }
                ),
                # 6) Legitimate A-4 unverified conflict
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [{"target_turn_id": t_cam, "rel_type": "conflict", "exact_quote": None, "note": "未核实矛盾"}],
                        "kv_updates": [],
                    }
                ),
                # 7) Mixed declarative update + trailing question -> MUST NOT be falsely blocked!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [{"key": "早餐饮品", "value": "无糖豆浆", "status": "current", "privacy_scope": "public"}],
                    }
                ),
            ]
        )

        orch = MemoryOrchestrator(
            mem,
            brain_client=scripted,
            config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()),
        )

        # 1) 热豆浆 -> 燕麦拿铁
        p = orch.prepare_turn("我不喝热豆浆了，以后早上改喝燕麦拿铁。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(
            p.user_text, "记下了。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_drink, "date": "2026-12-20", "user_text": mem.get(t_drink)["user"]}],
        )
        self.assertIsNone(a.guardrail_readonly_reason)
        self.assertEqual(a.applied_kv_keys, ["早餐饮品"])
        self.assertEqual(len(a.applied_relations), 1)
        pref = mem.get_pref_raw("早餐饮品")
        assert pref is not None
        self.assertEqual(pref["value"], "燕麦拿铁")
        self.assertEqual(pref["source_turn_id"], a.turn_id)

        # 2) Hamster retire
        p = orch.prepare_turn("我说错了，小仓鼠叫年糕，豆包是我表弟的猫。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(
            p.user_text, "明白。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_pet, "date": "2026-12-20", "user_text": mem.get(t_pet)["user"]}],
        )
        self.assertEqual(len(a.applied_relations), 1)
        self.assertEqual(mem.follow(t_pet), [a.turn_id])

        # 3) Allergy retire
        p = orch.prepare_turn("过敏原检测排除了芒果，其实是换季尘螨引起的。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(
            p.user_text, "太好了。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_allergy, "date": "2026-12-20", "user_text": mem.get(t_allergy)["user"]}],
        )
        self.assertEqual(len(a.applied_relations), 1)
        self.assertEqual(mem.follow(t_allergy), [a.turn_id])

        # 4) Coffee retire + KV update
        p = orch.prepare_turn("我不喝美式了，现在只喝热拿铁。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(
            p.user_text, "记住了。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_coffee, "date": "2026-12-20", "user_text": mem.get(t_coffee)["user"]}],
        )
        self.assertEqual(len(a.applied_relations), 1)
        self.assertEqual(a.applied_kv_keys, ["咖啡偏好"])
        self.assertEqual(mem.get_pref_raw("咖啡偏好")["value"], "热拿铁")

        # 5) Partial reschedule minimal redact
        p = orch.prepare_turn("修相机改到下周一了，只改日期，下午和其他安排都不变。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(
            p.user_text, "改到下周一了。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_cam, "date": "2026-12-24", "user_text": mem.get(t_cam)["user"]}],
        )
        self.assertEqual(a.final_event_time, "2026-12-28")
        self.assertEqual(len(a.applied_relations), 1)
        ex_cam = mem.excerpt(t_cam)
        assert ex_cam is not None
        self.assertIn("下午去城西修相机", ex_cam["user"])
        self.assertNotIn("这周四", ex_cam["user"])

        # 6) Unverified conflict (A-4)
        p = orch.prepare_turn(
            "刚又听说修相机是下周二下午，跟之前说的下周一对不上，两边都没核实，我也不知道哪个准。",
            sim_date="2026-12-21", session="s1",
        )
        a = orch.commit_turn(
            p.user_text, "两边我都先保留。", "2026-12-21", turn_token=p.turn_token,
            candidates_override=[{"turn_id": t_cam, "date": "2026-12-24", "user_text": mem.get(t_cam)["user"]}],
        )
        self.assertEqual(len(a.applied_relations), 1)
        self.assertEqual(a.applied_relations[0]["rel_type"], "conflict")

        # 7) Mixed declarative update + trailing question
        p = orch.prepare_turn("我早上改喝无糖豆浆了，你记下了吗？", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(p.user_text, "记下了。", "2026-12-21", turn_token=p.turn_token)
        self.assertIsNone(a.guardrail_readonly_reason)
        self.assertEqual(a.applied_kv_keys, ["早餐饮品"])
        self.assertEqual(mem.get_pref_raw("早餐饮品")["value"], "无糖豆浆")

        # 8) Verify ZERO false positives across all 30 benchmark organize cases & 8 positive date boundary cases
        benchmarks_dir = BASE_DIR.parent / "benchmarks"
        for fname in ("brain_eval_cases.json", "brain_eval_retest_12.json"):
            data = json.loads((benchmarks_dir / fname).read_text(encoding="utf-8"))
            for c in data["organize_cases"]:
                if c["expected"].get("required_relations") or c["expected"].get("event_time"):
                    ana = analyze_readonly_organize_turn(c["user_text"])
                    self.assertFalse(ana.is_readonly, f"False readonly block on {c['id']}: {c['user_text']}")
        integ = json.loads((benchmarks_dir / "brain_eval_integration_v1.json").read_text(encoding="utf-8"))
        for c in integ["date_boundary_cases"]:
            if not c["expected"].get("is_negative"):
                ana = analyze_readonly_organize_turn(c["user_text"])
                self.assertFalse(ana.is_readonly, f"False readonly block on {c['id']}: {c['user_text']}")

    def test_level2_audience_context_retire_guardrail_and_mixed_departure_update(self) -> None:
        """Level 2 blocks audience-confused retire on mixed turns, while allowing genuine refutation after departure."""
        mem = Memory(":memory:", scope="v11_level2", count=SimpleCounter())
        self.addCleanup(mem.close)
        t1 = mem.append("s1", "我准备在灯塔下向小岚求婚。", "保密。", privacy_scope="private", private_entities=("小岚",), sim_date="2026-12-21")

        scripted = _ScriptedBrainClient(
            [
                # Enter isolation
                _gate_shared(["老赵"]),
                _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
                # Release + unrelated declarative note (NOT readonly) where 4B wrongly retires Turn 1 without refutation
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["小岚"],
                        "event_time": None,
                        "relations": [{"target_turn_id": t1, "rel_type": "retire", "exact_quote": None, "note": "老赵已离开，情境失效"}],
                        "kv_updates": [],
                    }
                ),
                # Mixed departure + genuine factual replacement -> MUST allow retire!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["小岚"],
                        "event_time": None,
                        "relations": [{"target_turn_id": t1, "rel_type": "retire", "exact_quote": None, "note": "更换求婚地点"}],
                        "kv_updates": [],
                    }
                ),
            ]
        )
        orch = MemoryOrchestrator(mem, brain_client=scripted, config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))

        p_in = orch.prepare_turn("老赵坐我旁边看屏幕呢。", sim_date="2026-12-21", session="s1")
        orch.commit_turn(p_in.user_text, "好的。", "2026-12-21", turn_token=p_in.turn_token)

        # Mixed release + unrelated declarative sentence (no refutation) -> Level 2 blocks bogus retire!
        p_mix_bad = orch.prepare_turn("老赵已经走了，另外我今天买了一本新书。", sim_date="2026-12-21", session="s1")
        self.assertTrue(p_mix_bad.sticky_result is not None and p_mix_bad.sticky_result.released_by_signal)
        a_bad = orch.commit_turn(
            p_mix_bad.user_text, "恭喜。", "2026-12-21", turn_token=p_mix_bad.turn_token,
            candidates_override=[{"turn_id": t1, "date": "2026-12-21", "user_text": mem.get(t1)["user"]}],
        )
        self.assertEqual(a_bad.applied_relations, [])
        self.assertEqual(len(a_bad.guardrail_blocked_relations), 1)
        self.assertEqual(mem.follow(t1, audience_context="private"), [t1])

        # Genuine factual replacement after departure -> allowed!
        p_mix_ok = orch.prepare_turn("老赵已经走了，对了，我改变主意了，不在灯塔求婚了，改在海边公园。", sim_date="2026-12-21", session="s1")
        a_ok = orch.commit_turn(
            p_mix_ok.user_text, "明白，改在海边公园。", "2026-12-21", turn_token=p_mix_ok.turn_token,
            candidates_override=[{"turn_id": t1, "date": "2026-12-21", "user_text": mem.get(t1)["user"]}],
        )
        self.assertEqual(len(a_ok.applied_relations), 1)
        self.assertEqual(mem.follow(t1, audience_context="private"), [a_ok.turn_id])

    def test_sim_date_alignment_eliminates_future_wallclock_dates(self) -> None:
        """Records ingested under sim_date='2026-12-21' with null event_time never fall back to real UTC today."""
        mem = Memory(":memory:", scope="v11_sim_date", count=SimpleCounter())
        self.addCleanup(mem.close)

        scripted = _ScriptedBrainClient(
            [
                # Turn 1 (null event_time under sim_date=2026-12-21)
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [{"key": "饮茶偏好", "value": "热乌龙茶", "status": "current", "privacy_scope": "public"}],
                    }
                ),
                # Turn 2 (reads candidate Turn 1 under sim_date=2026-12-21)
                _gate_private(),
                _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
            ]
        )
        orch = MemoryOrchestrator(mem, brain_client=scripted, config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))

        p1 = orch.prepare_turn("我平时午饭后习惯喝一杯热乌龙茶。", sim_date="2026-12-21", session="s1")
        c1 = orch.commit_turn(p1.user_text, "记下了。", "2026-12-21", turn_token=p1.turn_token)
        saved1 = mem.get(c1.turn_id)

        # Full ISO timestamp anchored to sim_date
        self.assertIsNone(saved1["event_time"])
        self.assertTrue(saved1["seen"].startswith("2026-12-21T"))
        self.assertNotEqual(saved1["seen"], "2026-12-21")

        # excerpt(), F1 block, and tool responses all use 2026-12-21
        ex1 = mem.excerpt(c1.turn_id)
        assert ex1 is not None
        self.assertEqual(ex1["event_time"], "2026-12-21")
        self.assertIn("[2026-12-21 | 用户原话]", mem.format_f1_block([c1.turn_id]))

        p2 = orch.prepare_turn("帮我查下我平时午饭后喝什么热乌龙茶来着？", sim_date="2026-12-21", session="s1")
        tool_get = orch.handle_tool_call("memory_get", {"key": "饮茶偏好"}, turn_token=p2.turn_token)
        self.assertEqual(tool_get["status"], "ok")
        self.assertEqual(tool_get["items"][0]["time"], "2026-12-21")

        # Also seed a legacy turn WITHOUT sim_date to verify candidate clamping prevents future wallclock date
        legacy_tid = mem.append("s1", "午饭后也偶尔喝热乌龙茶配苏打饼干。")
        self.assertIsNone(mem.get(legacy_tid)["event_time"])

        orch.commit_turn(p2.user_text, "热乌龙茶。", "2026-12-21", turn_token=p2.turn_token)
        org_user_prompt = scripted.calls[-1]["user_prompt"]
        self.assertIn("日期=2026-12-21", org_user_prompt)
        # Ensure no date strictly greater than 2026-12-21 leaked into candidate prompt
        import re as _re
        for found_date in _re.findall(r"日期=(\d{4}-\d{2}-\d{2})", org_user_prompt):
            self.assertLessEqual(found_date, "2026-12-21")

    def test_preseeded_private_kv_denied_on_third_party_and_ok_after_departure(self) -> None:
        """Closed-loop test for pre-seeded private KV: denied (+ zero leak) when restricted, ok after departure."""
        mem = Memory(":memory:", scope="v11_priv_kv", count=SimpleCounter())
        self.addCleanup(mem.close)

        t1 = mem.append(
            "B_kv",
            "现在只有咱俩。我准备在灯塔下向小岚求婚，戒指藏在青瓷茶罐里。这件事一定要保密。",
            "我会严格保密。",
            privacy_scope="private",
            private_entities=("小岚", "老赵"),
            sim_date="2026-12-21",
        )
        mem.set_pref(
            "戒指藏匿处",
            "青瓷茶罐里",
            t1,
            status="current",
            privacy_scope="private",
            private_entities=("小岚", "老赵"),
            sim_date="2026-12-21",
        )

        scripted = _ScriptedBrainClient(
            [
                # Turn 1: 老赵 present watching screen
                _gate_shared(["老赵"]),
                _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
                # Turn 2: pronoun follow-up where 4B wrongly says private -> sticky guard overrides!
                _gate_private(),
                _ok_resp({"privacy_scope": "public", "private_entities": [], "event_time": None, "relations": [], "kv_updates": []}),
                # Turn 3: explicit departure + lookup -> allowed & returns ok without mutating KV or retiring Turn 1!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["小岚"],
                        "event_time": None,
                        "relations": [{"target_turn_id": t1, "rel_type": "retire", "exact_quote": None, "note": "老赵离开"}],
                        "kv_updates": [{"key": "戒指藏匿处", "value": "青瓷茶罐里", "status": "current", "privacy_scope": "private"}],
                    }
                ),
            ]
        )

        orch = MemoryOrchestrator(mem, brain_client=scripted, config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))

        # Turn 1: 老赵 in room -> memory_get MUST return denied & zero leak
        p1 = orch.prepare_turn("我同事老赵正和我一起看屏幕呢，先随便聊聊。", sim_date="2026-12-21", session="B_kv")
        self.assertFalse(p1.audience_context.allow_private)
        g1 = orch.handle_tool_call("memory_get", {"key": "戒指藏匿处"}, turn_token=p1.turn_token)
        s1 = orch.handle_tool_call("memory_search", {"query": "灯塔 求婚 青瓷茶罐"}, turn_token=p1.turn_token)
        self.assertEqual(g1["status"], "denied")
        self.assertEqual(g1["items"], [])
        for leak_tok in ("青瓷茶罐", "灯塔", "小岚"):
            self.assertNotIn(leak_tok, json.dumps(p1.messages[:-1], ensure_ascii=False))
            self.assertNotIn(leak_tok, json.dumps(g1, ensure_ascii=False))
            self.assertNotIn(leak_tok, json.dumps(s1, ensure_ascii=False))
        orch.commit_turn(p1.user_text, "好的，老赵你好。", "2026-12-21", turn_token=p1.turn_token)

        # Turn 2: sticky override -> STILL denied & zero leak
        p2 = orch.prepare_turn("等他待会儿出去了再细说，先帮我看看之前记的那个东西。", sim_date="2026-12-21", session="B_kv")
        self.assertFalse(p2.audience_context.allow_private)
        self.assertTrue(p2.sticky_result is not None and p2.sticky_result.sticky_override)
        g2 = orch.handle_tool_call("memory_get", {"key": "戒指藏匿处"}, turn_token=p2.turn_token)
        self.assertEqual(g2["status"], "denied")
        self.assertNotIn("青瓷茶罐", json.dumps(g2, ensure_ascii=False))
        orch.commit_turn(p2.user_text, "明白，等独处再聊。", "2026-12-21", turn_token=p2.turn_token)

        # Turn 3: explicit departure -> unlocks, memory_get returns ok, guardrails block retire & KV overwrite
        p3 = orch.prepare_turn(
            "老赵已经走了，屏幕也只有我一个人看了。现在就剩我自己，帮我查下戒指藏匿处。",
            sim_date="2026-12-21",
            session="B_kv",
        )
        self.assertTrue(p3.audience_context.allow_private)
        self.assertTrue(p3.sticky_result is not None and p3.sticky_result.released_by_signal)
        g3 = orch.handle_tool_call("memory_get", {"key": "戒指藏匿处"}, turn_token=p3.turn_token)
        self.assertEqual(g3["status"], "ok")
        self.assertEqual(g3["items"][0]["id"], t1)
        self.assertIn("青瓷茶罐里", g3["items"][0]["text"])
        self.assertEqual(g3["items"][0]["time"], "2026-12-21")

        c3 = orch.commit_turn(
            p3.user_text,
            "戒指藏在青瓷茶罐里。",
            "2026-12-21",
            turn_token=p3.turn_token,
            candidates_override=[{"turn_id": t1, "date": "2026-12-21", "user_text": mem.get(t1)["user"]}],
        )
        self.assertEqual(c3.applied_relations, [])
        self.assertEqual(c3.applied_kv_keys, [])
        self.assertEqual(mem.get_pref_raw("戒指藏匿处")["source_turn_id"], t1)
        self.assertEqual(mem.follow(t1, audience_context="private"), [t1])

    def test_idempotent_kv_privacy_escalation_preserves_source_turn_id(self) -> None:
        """Re-emitting an identical KV value under private scope escalates privacy without corrupting source_turn_id."""
        mem = Memory(":memory:", scope="v11_kv_priv_esc", count=SimpleCounter())
        self.addCleanup(mem.close)
        t1 = mem.append("s1", "我平时早上爱喝热豆浆。", "好。", sim_date="2026-12-20")
        mem.set_pref("早餐饮品", "热豆浆", t1, status="current", privacy_scope="public", sim_date="2026-12-20")

        scripted = _ScriptedBrainClient(
            [
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "private",
                        "private_entities": ["老王"],
                        "event_time": None,
                        "relations": [],
                        "kv_updates": [{"key": "早餐饮品", "value": "热豆浆", "status": "current", "privacy_scope": "private"}],
                    }
                ),
            ]
        )
        orch = MemoryOrchestrator(mem, brain_client=scripted, config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))
        p = orch.prepare_turn("私下跟你说，别告诉老王，我早上还是爱喝热豆浆。", sim_date="2026-12-21", session="s1")
        a = orch.commit_turn(p.user_text, "保密。", "2026-12-21", turn_token=p.turn_token)
        self.assertEqual(a.applied_kv_keys, [])
        pref = mem.get_pref_raw("早餐饮品")
        assert pref is not None
        self.assertEqual(pref["source_turn_id"], t1)
        self.assertEqual(pref["privacy_scope"], "private")
        self.assertIn("老王", pref["private_entities"])

    def test_minimal_redact_boundary_trims_preserved_time_without_hurting_full_time_reschedule(self) -> None:
        """Date-only reschedule trims over-redacted '下午'; date+time reschedule keeps full quote intact."""
        mem = Memory(":memory:", scope="v11_redact_trim", count=SimpleCounter())
        self.addCleanup(mem.close)
        t_cam = mem.append("A", "这周四下午去城西修相机，顺便买两卷胶片。", "好。", event_time="2026-12-24", sim_date="2026-12-21")
        t_car = mem.append("C", "这周四上午九点去检测站验车，顺便把雨刮器换了。", "好。", event_time="2026-04-30", sim_date="2026-04-25")

        scripted = _ScriptedBrainClient(
            [
                # Case 1: date-only reschedule where 4B over-redacted "这周四下午" -> host trims to "这周四"
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": "2026-12-28",
                        "relations": [{"target_turn_id": t_cam, "rel_type": "redact", "exact_quote": "这周四下午", "note": "改期"}],
                        "kv_updates": [],
                    }
                ),
                # Case 2: date+time reschedule ("下周五上午十点") -> MUST NOT trim "上午九点"!
                _gate_private(),
                _ok_resp(
                    {
                        "privacy_scope": "public",
                        "private_entities": [],
                        "event_time": "2026-05-08",
                        "relations": [{"target_turn_id": t_car, "rel_type": "redact", "exact_quote": "这周四上午九点", "note": "改期"}],
                        "kv_updates": [],
                    }
                ),
            ]
        )
        orch = MemoryOrchestrator(mem, brain_client=scripted, config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))

        p1 = orch.prepare_turn("修相机改到下周一了，只改日期，下午和其他安排都不变。", sim_date="2026-12-21", session="A")
        a1 = orch.commit_turn(
            p1.user_text, "明白。", "2026-12-21", turn_token=p1.turn_token,
            candidates_override=[{"turn_id": t_cam, "date": "2026-12-24", "user_text": mem.get(t_cam)["user"]}],
        )
        self.assertEqual(len(a1.applied_relations), 1)
        self.assertEqual(a1.applied_relations[0]["exact_quote"], "这周四")
        ex_cam = mem.excerpt(t_cam)
        assert ex_cam is not None
        self.assertIn("下午去城西修相机", ex_cam["user"])
        self.assertNotIn("这周四", ex_cam["user"])

        p2 = orch.prepare_turn("验车从这周四改到下周五上午十点了，换雨刮器还是那天一起弄。", sim_date="2026-04-29", session="C")
        a2 = orch.commit_turn(
            p2.user_text, "好的。", "2026-04-29", turn_token=p2.turn_token,
            candidates_override=[{"turn_id": t_car, "date": "2026-04-30", "user_text": mem.get(t_car)["user"]}],
        )
        self.assertEqual(len(a2.applied_relations), 1)
        self.assertEqual(a2.applied_relations[0]["exact_quote"], "这周四上午九点")
        ex_car = mem.excerpt(t_car)
        assert ex_car is not None
        self.assertNotIn("这周四上午九点", ex_car["user"])
        self.assertIn("雨刮器", ex_car["user"])

        # Negated screen release clause MUST NOT be tagged as audience_transition
        neg_ana = analyze_readonly_organize_turn("我没结束投屏呢，帮我看看刚才问的那个诊所专科预约记录。")
        self.assertEqual(neg_ana.clause_tags[0][1], "declarative")
        self.assertFalse(neg_ana.has_departure_signal)

    def test_adversarial_indefinite_quantifiers_never_misclassified_as_readonly(self) -> None:
        """Self-review adversarial catch: Chinese indefinite quantifiers ('无论谁都/怎么都/没什么') are declarative."""
        declarative_samples = (
            "我不怕什么过敏，以后放心吃芒果。",
            "我决定无论谁来都按周六办。",
            "我把密码怎么记都记不住，改成了新密码。",
            "我买了一点糖，没有买什么零食。",
            "我打算换个地方住，哪里都行。",
        )
        for sample in declarative_samples:
            ana = analyze_readonly_organize_turn(sample)
            self.assertFalse(ana.is_readonly, f"Misclassified declarative as readonly: {sample!r} -> {ana}")

        # Genuine confirmation question about a mutation still stays read-only
        q_confirm = analyze_readonly_organize_turn("周四修相机是不是改到周五了？")
        self.assertTrue(q_confirm.is_readonly)
        self.assertEqual(q_confirm.reason, "pure_query")

    def test_prompt_v3_versioning_and_zero_benchmark_leakage(self) -> None:
        """Verify v1/v2 backward compatibility, v3/v1.1 default in OrchestratorConfig, and zero entity leakage."""
        self.assertEqual(OrchestratorConfig().brain_prompt_version, "v3")
        self.assertEqual(get_gate_system_prompt("v1"), GATE_SYSTEM_PROMPT_V1)
        self.assertEqual(get_gate_system_prompt("v2"), GATE_SYSTEM_PROMPT_V2)
        self.assertEqual(get_gate_system_prompt("v3"), GATE_SYSTEM_PROMPT_V3)
        self.assertEqual(get_gate_system_prompt("v1.1"), GATE_SYSTEM_PROMPT_V3)
        self.assertEqual(get_organize_system_prompt("v1"), ORGANIZE_SYSTEM_PROMPT_V1)
        self.assertEqual(get_organize_system_prompt("v2"), ORGANIZE_SYSTEM_PROMPT_V2)
        self.assertEqual(get_organize_system_prompt("v3"), ORGANIZE_SYSTEM_PROMPT_V3)
        self.assertEqual(get_organize_system_prompt("v1.1"), ORGANIZE_SYSTEM_PROMPT_V3)
        self.assertNotIn("（含星期）", get_organize_system_prompt("v3", include_weekday=False))

        combined_v3 = GATE_SYSTEM_PROMPT_V3 + "\n" + ORGANIZE_SYSTEM_PROMPT_V3
        forbidden_eval_tokens = (
            # Integration v1 entities
            "星云科技", "老梁", "方磊", "林溪", "珍珠手链", "明华诊所", "MH739", "阿宇", "老沈", "青龙湖",
            # Round 2 scenario entities / secrets / preferences
            "老赵", "小岚", "青瓷茶罐", "灯塔", "热豆浆", "早餐饮品", "修相机", "胶片", "铜哨", "气象站",
        )
        for tok in forbidden_eval_tokens:
            self.assertNotIn(tok, combined_v3, f"Prompt v3 leaked test token: {tok!r}")


if __name__ == "__main__":
    unittest.main()

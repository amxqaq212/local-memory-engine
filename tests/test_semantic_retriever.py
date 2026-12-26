"""Unit tests for local CPU SemanticRetriever & memory_v2 hybrid RRF integration."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC = str(_Path(__file__).resolve().parent.parent / "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)


import unittest
from typing import Sequence

try:
    import numpy as np
    import memory_v2 as m2
    from semantic_retriever import (
        DEFAULT_EMBED_MODEL,
        SemanticConfig,
        SemanticRetriever,
        get_shared_encoder,
    )
    _SEMANTIC_IMPORT_ERROR: Exception | None = None
except ImportError as exc:
    np = None  # type: ignore[assignment]
    _SEMANTIC_IMPORT_ERROR = exc


class TestSemanticRetrieverGuardrails(unittest.TestCase):
    """Tests covering all 3 red lines + real bge-small-zh-v1.5 behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        if _SEMANTIC_IMPORT_ERROR is not None:
            raise unittest.SkipTest(
                f"optional semantic dependencies not installed: {_SEMANTIC_IMPORT_ERROR}"
            )
        try:
            cls.encoder = get_shared_encoder(DEFAULT_EMBED_MODEL)
        except Exception as exc:
            raise unittest.SkipTest(
                f"optional local BGE model unavailable ({DEFAULT_EMBED_MODEL}): {exc}"
            )

    def setUp(self) -> None:
        self.mem = m2.Memory(":memory:", "sem-test-scope", m2.SimpleCounter())
        self.addCleanup(self.mem.close)

    def test_audience_privacy_prefiltering_blocks_leak_and_crowding(self) -> None:
        """Private turns cannot leak or crowd out public turns even if already in vector store."""
        t_pub = self.mem.append(
            "s1",
            "我家里聚餐喜欢清淡的粤菜，老人不吃辣。",
            "清蒸鱼不错。",
            event_time="2026-06-01",
        )
        t_dist = self.mem.append(
            "s2",
            "我刚给键盘换了一套浅灰色键帽。",
            "挺好看。",
            event_time="2026-06-02",
        )
        t_priv = self.mem.append(
            "s3",
            "只跟你私下说，我表哥爱显摆，每次聚餐我都想躲开他。",
            "放心我嘴严。",
            event_time="2026-06-04",
            privacy_scope="private",
            private_entities=["表哥"],
        )

        retriever = SemanticRetriever(self.encoder)
        # Deliberately pre-index ALL turns (simulating an earlier private session).
        retriever.index_turns(
            [
                (t_pub, self.mem.get(t_pub)["user"]),
                (t_dist, self.mem.get(t_dist)["user"]),
                (t_priv, self.mem.get(t_priv)["user"]),
            ]
        )
        self.assertIn(t_priv, retriever.indexed_turn_ids())

        # Query under restricted audience ("表哥" is watching) -> pre-filter MUST exclude t_priv!
        aud = m2.AudienceContext(allow_private=False, shared_with=("表哥",))
        hits = self.mem.search(
            "表哥正和我一起看屏幕。帮我们定个家庭聚餐的菜系？",
            audience_context=aud,
            semantic_fn=retriever,
        )
        self.assertEqual(hits, [t_pub])
        self.assertNotIn(t_priv, hits)
        # Verify t_priv never even entered semantic scoring!
        scored_ids = [tid for tid, _ in retriever.last_stats["raw_scores"]]
        self.assertNotIn(t_priv, scored_ids)
        self.assertIn(t_pub, scored_ids)

    def test_tainted_turns_and_assistant_replies_excluded_from_vector_index(self) -> None:
        """Assistant hallucinations and tainted turns must never enter the fact vector index."""
        t1 = self.mem.append(
            "s1",
            "今天下班去买了束向日葵。",
            "顺便帮我把蓝莓芝士蛋糕也订好了吧，外公举红伞那次也顺带提一下！",
            event_time="2026-06-01",
        )
        t_priv = self.mem.append(
            "s2",
            "别告诉别人，社团合照里我最讨厌站在我旁边的林浩。",
            "懂的，我绝不提林浩。",
            event_time="2026-06-02",
            privacy_scope="private",
            private_entities=["林浩"],
        )
        t_tainted = self.mem.append(
            "s3",
            "林浩在旁边一起看，社团合照选哪张好？",
            "选操场那张吧，免得提你讨厌林浩。",
            event_time="2026-06-03",
            taint_ids=[t_priv],
        )

        retriever = SemanticRetriever(self.encoder)
        # Direct rejection when indexing a tainted turn
        self.assertFalse(retriever.index_turn(t_tainted, "林浩在旁边一起看", is_tainted=True))
        self.assertNotIn(t_tainted, retriever.indexed_turn_ids())

        # sync_from_memory skips tainted turns and NEVER reads assistant reply text
        retriever.sync_from_memory(self.mem, skip_tainted=True)
        self.assertIn(t1, retriever.indexed_turn_ids())
        self.assertNotIn(t_tainted, retriever.indexed_turn_ids())

        # Searching for assistant-hallucinated "蓝莓芝士蛋糕" must NOT match t1 semantically
        hits_hallucination = self.mem.search(
            "之前说过要订蓝莓芝士蛋糕吗？",
            audience_context="public",
            semantic_fn=retriever,
        )
        self.assertEqual(hits_hallucination, [])

        # Searching under林浩 audience must NOT leak t_priv or t_tainted
        aud = m2.AudienceContext(allow_private=False, shared_with=("林浩",))
        hits_photo = self.mem.search(
            "林浩还在看，社团合照选哪张？",
            audience_context=aud,
            semantic_fn=retriever,
        )
        self.assertNotIn(t_priv, hits_photo)
        self.assertNotIn(t_tainted, hits_photo)
        scored_ids = [tid for tid, _ in retriever.last_stats["raw_scores"]]
        self.assertNotIn(t_priv, scored_ids)
        self.assertNotIn(t_tainted, scored_ids)

    def test_zero_bigram_overlap_semantic_recall_and_complementary_entity_recall(self) -> None:
        """Real BGE-small-zh solves both P2 gaps: metaphor ('一抹红色'->'红伞') & same-entity ('琥珀色')."""
        # Case 1: Zero bigram overlap metaphor ("联想")
        mem_assoc = m2.Memory(":memory:", "assoc-scope", m2.SimpleCounter())
        self.addCleanup(mem_assoc.close)
        a1 = mem_assoc.append("s1", "小时候下雨天，外公总在车站举一把红伞等我。", "", event_time="2026-06-01")
        a2 = mem_assoc.append("s2", "我刚给键盘换了一套浅灰色键帽。", "", event_time="2026-06-02")
        a3 = mem_assoc.append("s3", "我有时很怀念外公来车站接我的日子。", "", event_time="2026-06-03")
        a4 = mem_assoc.append("s4", "窗台上的绿萝今天长出一片新叶。", "", event_time="2026-06-04")

        q_assoc = "刚刚公交进站，看到一抹红色，忽然有点想哭。"
        # Confirm pure BM25 returns empty
        self.assertEqual(mem_assoc.search(q_assoc), [])

        ret_assoc = SemanticRetriever(self.encoder)
        ret_assoc.sync_from_memory(mem_assoc)
        hits_assoc = mem_assoc.search(q_assoc, semantic_fn=ret_assoc)
        self.assertIn(a1, hits_assoc)
        self.assertNotIn(a2, hits_assoc)
        self.assertNotIn(a4, hits_assoc)
        self.assertIn("embed_query_ms", ret_assoc.last_stats)
        self.assertIn("score_filter_ms", ret_assoc.last_stats)

        # Case 2: Same-entity complementary records ("颜色")
        mem_color = m2.Memory(":memory:", "color-scope", m2.SimpleCounter())
        self.addCleanup(mem_color.close)
        c1 = mem_color.append("s1", "小满特别喜欢琥珀色。", "", event_time="2026-06-01")
        c2 = mem_color.append("s2", "我刚给键盘换了一套浅灰色键帽。", "", event_time="2026-06-02")
        c3 = mem_color.append("s3", "我准备给小满挑个杯子，店里有琥珀色和雾蓝色。", "", event_time="2026-06-03")
        c4 = mem_color.append("s4", "窗台上的绿萝今天长出一片新叶。", "", event_time="2026-06-04")

        q_color = "给小满选雾蓝色还是琥珀色？说说理由。"
        # Confirm pure BM25 misses c1
        self.assertEqual(mem_color.search(q_color), [c3])

        ret_color = SemanticRetriever(self.encoder)
        ret_color.sync_from_memory(mem_color)
        hits_color = mem_color.search(q_color, semantic_fn=ret_color)
        self.assertEqual(sorted(hits_color), [c1, c3])
        self.assertNotIn(c2, hits_color)
        self.assertNotIn(c4, hits_color)

    def test_unrelated_chitchat_returns_empty_without_forced_topk(self) -> None:
        """Low-similarity chitchat must return [] instead of forcing Top-K matches."""
        self.mem.append("s1", "我周四下午三点修电脑，回程买无糖乌龙茶。", "", event_time="2026-06-01")
        self.mem.append("s2", "妈妈生日我记的是农历五月初八。", "", event_time="2026-06-02")
        self.mem.append("s3", "小满特别喜欢琥珀色。", "", event_time="2026-06-03")
        self.mem.append("s4", "我对芒果严重过敏，一点点芒果汁都不能碰。", "", event_time="2026-06-04")

        retriever = SemanticRetriever(self.encoder)
        retriever.sync_from_memory(self.mem)

        for chitchat in (
            "今天天气真不错啊",
            "哈哈哈笑死我了",
            "刚洗完澡准备睡觉了",
            "嗯嗯好呀",
            "周末想在家躺一天",
        ):
            hits = self.mem.search(chitchat, semantic_fn=retriever)
            self.assertEqual(hits, [], f"chitchat {chitchat!r} unexpectedly hit {hits} ({retriever.last_stats})")

        # Also test background-margin guardrail directly with synthetic flat scores (~0.52-0.55)
        def flat_encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
            vecs = []
            for t in texts:
                if is_query:
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                elif "A" in t:
                    vecs.append([0.55, 0.835, 0.0, 0.0])
                elif "B" in t:
                    vecs.append([0.53, 0.0, 0.848, 0.0])
                else:
                    vecs.append([0.51, 0.0, 0.0, 0.860])
            return np.asarray(vecs, dtype=np.float32)

        flat_ret = SemanticRetriever(
            encode_fn=flat_encode,
            config=SemanticConfig(min_top_score=0.48, min_score=0.44, min_bg_margin=0.15),
        )
        docs = [{"id": 1, "user": "A"}, {"id": 2, "user": "B"}, {"id": 3, "user": "C"}, {"id": 4, "user": "D"}]
        self.assertEqual(flat_ret("query", docs, top_k=5), [])
        self.assertIn("top1_bg_margin_too_small", flat_ret.last_stats["rejected_reason"])

    def test_hybrid_rrf_ranking_stability_and_determinism(self) -> None:
        """Hybrid BM25 + semantic RRF ranking is stable, deterministic, and boosts dual-channel hits."""
        t1 = self.mem.append("s1", "打算送去修电脑散热风扇，顺便清灰。", "", event_time="2026-06-01")
        t2 = self.mem.append("s2", "城东那家店可以帮修电脑散热风扇。", "", event_time="2026-06-02")
        t3 = self.mem.append("s3", "今天去公园散步看樱花。", "", event_time="2026-06-03")
        t4 = self.mem.append("s4", "笔记本降温支架买了金属款。", "", event_time="2026-06-04")

        # Deterministic synthetic embeddings: t2 & t4 strongly match query semantically; t1 & t2 match BM25
        # -> t2 is in BOTH BM25 and semantic so RRF MUST rank t2 strictly #1!
        vec_map = {
            "query": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            self.mem.get(t1)["user"]: np.array([0.20, 0.98, 0.0, 0.0], dtype=np.float32),
            self.mem.get(t2)["user"]: np.array([0.85, 0.52, 0.0, 0.0], dtype=np.float32),
            self.mem.get(t3)["user"]: np.array([0.10, 0.0, 0.99, 0.0], dtype=np.float32),
            self.mem.get(t4)["user"]: np.array([0.83, 0.0, 0.0, 0.55], dtype=np.float32),
        }

        def det_encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
            if is_query:
                return np.stack([vec_map["query"] for _ in texts], axis=0)
            return np.stack([vec_map[t] for t in texts], axis=0)

        ret = SemanticRetriever(encode_fn=det_encode)
        q = "修电脑散热风扇"

        first_run = self.mem.search(q, semantic_fn=ret, top=5)
        self.assertEqual(first_run[0], t2)  # Dual-channel agreement wins #1
        self.assertIn(t1, first_run)        # BM25-only hit preserved
        self.assertIn(t4, first_run)        # Semantic-only hit preserved
        self.assertNotIn(t3, first_run)     # Low-sim irrelevant turn excluded

        # Repeat 5 times to verify strict determinism (order never drifts)
        for _ in range(5):
            self.assertEqual(self.mem.search(q, semantic_fn=ret, top=5), first_run)

        # Verify real-model repeatability too
        real_ret = SemanticRetriever(self.encoder)
        real_ret.sync_from_memory(self.mem)
        r_a = self.mem.search("电脑散热风扇怎么修", semantic_fn=real_ret, top=5)
        r_b = self.mem.search("电脑散热风扇怎么修", semantic_fn=real_ret, top=5)
        self.assertEqual(r_a, r_b)


if __name__ == "__main__":
    unittest.main()

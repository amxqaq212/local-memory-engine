"""Local CPU semantic retriever for Local Memory Engine.

Architecture red lines enforced by design:
1. Dual-track isolation: ONLY user verbatim utterances are ever embedded/indexed.
   Assistant replies are strictly ignored and never enter the vector index.
2. Pre-filtering before scoring: retrieval scores ONLY turns inside the host's
   pre-filtered `eligible_docs` (already gated by AudienceContext, privacy scope,
   private_entities, and transitive taint inheritance). Disallowed turns never
   participate in cosine scoring, top-1/background statistics, or Top-K slots.
3. Anti-forced-recall guardrails: enforces both absolute cosine similarity floors
   (`min_top_score`, `min_score`) and relative separation guardrails
   (`max_drop_from_top`, `min_bg_margin`) so unrelated chitchat cleanly returns [].
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

DEFAULT_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass(frozen=True)
class SemanticConfig:
    """Calibrated anti-forced-recall thresholds for BAAI/bge-small-zh-v1.5 (CLS + L2)."""

    min_top_score: float = 0.48
    min_score: float = 0.44
    max_drop_from_top: float = 0.07
    min_bg_margin: float = 0.15
    secondary_bg_ratio: float = 0.65
    high_confidence_score: float = 0.72
    max_hits: int = 2


class LocalEmbeddingEncoder:
    """Lightweight pure-CPU local Chinese embedding encoder using transformers + torch."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_EMBED_MODEL,
        *,
        pooling: str = "cls",
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        max_length: int = 512,
        normalize: bool = True,
        local_files_only: bool | None = None,
    ):
        if pooling not in ("cls", "mean"):
            raise ValueError(f"unsupported pooling: {pooling!r}")
        self.model_name_or_path = model_name_or_path
        self.pooling = pooling
        self.query_instruction = query_instruction
        self.max_length = max_length
        self.normalize = normalize

        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = torch.device("cpu")

        load_attempts = [local_files_only] if local_files_only is not None else [True, False]
        last_err: Exception | None = None
        for local_only in load_attempts:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name_or_path, local_files_only=local_only
                )
                self.model = AutoModel.from_pretrained(
                    model_name_or_path, local_files_only=local_only
                )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err

        self.model.to(self.device)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self._torch
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state
            if self.pooling == "cls":
                vecs = hidden[:, 0]
            else:
                mask = encoded["attention_mask"].unsqueeze(-1).type_as(hidden)
                denom = torch.clamp(mask.sum(dim=1), min=1e-9)
                vecs = (hidden * mask).sum(dim=1) / denom
            if self.normalize:
                vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
        return vecs.cpu().numpy().astype(np.float32, copy=False)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_batch(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        if self.query_instruction:
            prefixed = [self.query_instruction + t for t in texts]
        else:
            prefixed = list(texts)
        return self._encode_batch(prefixed)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]


_ENCODER_LOCK = threading.Lock()
_SHARED_ENCODERS: dict[tuple[str, str, str, int], LocalEmbeddingEncoder] = {}


def get_shared_encoder(
    model_name_or_path: str = DEFAULT_EMBED_MODEL,
    *,
    pooling: str = "cls",
    query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
    max_length: int = 512,
) -> LocalEmbeddingEncoder:
    """Return a process-wide cached CPU encoder so model weights are loaded only once."""
    key = (model_name_or_path, pooling, query_instruction, max_length)
    with _ENCODER_LOCK:
        enc = _SHARED_ENCODERS.get(key)
        if enc is None:
            enc = LocalEmbeddingEncoder(
                model_name_or_path,
                pooling=pooling,
                query_instruction=query_instruction,
                max_length=max_length,
            )
            _SHARED_ENCODERS[key] = enc
        return enc


def _l2_normalize_matrix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class SemanticRetriever:
    """User-utterance-only, pre-filtered local vector retriever compatible with `memory_v2.Memory.search`.

    Usage with `memory_v2.Memory`:
        retriever = SemanticRetriever()
        retriever.index_turn(tid, user_text)  # optional pre-indexing on append
        hits = mem.search(query, audience_context=aud, semantic_fn=retriever)
    """

    def __init__(
        self,
        encoder: LocalEmbeddingEncoder | None = None,
        *,
        encode_fn: Callable[[Sequence[str], bool], np.ndarray] | None = None,
        config: SemanticConfig | None = None,
        min_top_score: float | None = None,
        min_score: float | None = None,
        max_drop_from_top: float | None = None,
        min_bg_margin: float | None = None,
        secondary_bg_ratio: float | None = None,
        high_confidence_score: float | None = None,
        max_hits: int | None = None,
        reject_tainted: bool = True,
        text_cache: dict[str, np.ndarray] | None = None,
    ):
        if encoder is not None and encode_fn is not None:
            raise ValueError("specify either encoder or encode_fn, not both")
        self._encode_fn = encode_fn
        self.encoder = encoder if (encoder is not None or encode_fn is not None) else get_shared_encoder()
        self.reject_tainted = reject_tainted

        base = config or SemanticConfig()
        self.config = SemanticConfig(
            min_top_score=base.min_top_score if min_top_score is None else min_top_score,
            min_score=base.min_score if min_score is None else min_score,
            max_drop_from_top=base.max_drop_from_top if max_drop_from_top is None else max_drop_from_top,
            min_bg_margin=base.min_bg_margin if min_bg_margin is None else min_bg_margin,
            secondary_bg_ratio=base.secondary_bg_ratio if secondary_bg_ratio is None else secondary_bg_ratio,
            high_confidence_score=(
                base.high_confidence_score if high_confidence_score is None else high_confidence_score
            ),
            max_hits=base.max_hits if max_hits is None else max_hits,
        )

        # turn_id -> (user_text, L2-normalized vector). NEVER stores assistant replies.
        self._vectors: dict[int, tuple[str, np.ndarray]] = {}
        # Optional external text->vec cache (still strictly user-utterance text only).
        self._text_cache: dict[str, np.ndarray] | None = text_cache
        self.last_stats: dict[str, Any] = {}

    def _encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        if self._encode_fn is not None:
            return _l2_normalize_matrix(self._encode_fn(texts, False))
        assert self.encoder is not None
        return self.encoder.encode_documents(texts)

    def _encode_query(self, query: str) -> np.ndarray:
        if self._encode_fn is not None:
            return _l2_normalize_matrix(self._encode_fn([query], True))[0]
        assert self.encoder is not None
        return self.encoder.encode_query(query)

    # ------------------------------------------------------------------
    # Indexing APIs (strictly user verbatim utterances only)
    # ------------------------------------------------------------------
    def index_turn(self, turn_id: int, user_text: str, *, is_tainted: bool = False) -> bool:
        """Index a single turn's user utterance. Rejects empty or tainted turns."""
        if self.reject_tainted and is_tainted:
            self._vectors.pop(int(turn_id), None)
            return False
        if not isinstance(user_text, str) or not user_text.strip():
            return False
        tid = int(turn_id)
        existing = self._vectors.get(tid)
        if existing is not None and existing[0] == user_text:
            return True
        if self._text_cache is not None and user_text in self._text_cache:
            vec = self._text_cache[user_text]
        else:
            vec = self._encode_docs([user_text])[0]
            if self._text_cache is not None:
                self._text_cache[user_text] = vec
        self._vectors[tid] = (user_text, vec)
        return True

    def index_turns(self, items: Sequence[tuple[int, str]]) -> int:
        """Batch-index `(turn_id, user_text)` pairs (user utterances only)."""
        to_encode_ids: list[int] = []
        to_encode_texts: list[str] = []
        indexed = 0
        for raw_tid, user_text in items:
            if not isinstance(user_text, str) or not user_text.strip():
                continue
            tid = int(raw_tid)
            existing = self._vectors.get(tid)
            if existing is not None and existing[0] == user_text:
                indexed += 1
                continue
            if self._text_cache is not None and user_text in self._text_cache:
                self._vectors[tid] = (user_text, self._text_cache[user_text])
                indexed += 1
                continue
            to_encode_ids.append(tid)
            to_encode_texts.append(user_text)

        if to_encode_texts:
            mat = self._encode_docs(to_encode_texts)
            for tid, text, vec in zip(to_encode_ids, to_encode_texts, mat):
                self._vectors[tid] = (text, vec)
                if self._text_cache is not None:
                    self._text_cache[text] = vec
                indexed += 1
        return indexed

    def sync_from_memory(
        self,
        memory: Any,
        *,
        audience_context: Any = None,
        skip_tainted: bool = True,
    ) -> int:
        """Index user utterances from a `memory_v2.Memory` DB without ever reading `reply`.

        When `skip_tainted=True`, turns carrying inherited private/entity taint are excluded
        from the vector index altogether. When `audience_context` is provided, only turns
        visible to that audience are indexed.
        """
        rows = memory.db.execute(
            "SELECT id, user, taint_ids, effective_reply_scope, effective_reply_entities "
            "FROM turns ORDER BY id"
        ).fetchall()
        batch: list[tuple[int, str]] = []
        for row in rows:
            tid = int(row["id"])
            taint_raw = row["taint_ids"]
            has_taint = bool(taint_raw and taint_raw != "[]")
            is_priv_tainted = has_taint and (
                row["effective_reply_scope"] == "private"
                or (row["effective_reply_entities"] and row["effective_reply_entities"] != "[]")
            )
            if skip_tainted and is_priv_tainted:
                self._vectors.pop(tid, None)
                continue
            if audience_context is not None:
                if not memory.is_turn_visible(tid, audience_context, block_tainted_turns=skip_tainted):
                    continue
            batch.append((tid, row["user"]))
        return self.index_turns(batch)

    def remove_turn(self, turn_id: int) -> None:
        self._vectors.pop(int(turn_id), None)

    def clear(self) -> None:
        self._vectors.clear()

    def indexed_turn_ids(self) -> set[int]:
        return set(self._vectors.keys())

    # ------------------------------------------------------------------
    # Retrieval API (`semantic_fn` protocol for memory_v2.Memory.search)
    # ------------------------------------------------------------------
    def _ensure_eligible_vectors(self, eligible_docs: Sequence[dict[str, Any]]) -> tuple[list[int], np.ndarray, float]:
        """Resolve unit vectors strictly for `eligible_docs` (user text only)."""
        t0 = time.perf_counter()
        missing_pos: list[int] = []
        missing_ids: list[int] = []
        missing_texts: list[str] = []
        resolved_ids: list[int] = []
        resolved_vecs: list[np.ndarray | None] = []

        for doc in eligible_docs:
            tid = int(doc["id"])
            # Strictly read ONLY user text; ignore any reply field if present.
            user_text = doc.get("user") or ""
            if not isinstance(user_text, str) or not user_text.strip():
                continue
            resolved_ids.append(tid)
            cached = self._vectors.get(tid)
            if cached is not None and cached[0] == user_text:
                resolved_vecs.append(cached[1])
            elif self._text_cache is not None and user_text in self._text_cache:
                vec = self._text_cache[user_text]
                self._vectors[tid] = (user_text, vec)
                resolved_vecs.append(vec)
            else:
                missing_pos.append(len(resolved_vecs))
                missing_ids.append(tid)
                missing_texts.append(user_text)
                resolved_vecs.append(None)

        if missing_texts:
            encoded = self._encode_docs(missing_texts)
            for pos, tid, text, vec in zip(missing_pos, missing_ids, missing_texts, encoded):
                self._vectors[tid] = (text, vec)
                if self._text_cache is not None:
                    self._text_cache[text] = vec
                resolved_vecs[pos] = vec

        encode_ms = (time.perf_counter() - t0) * 1000.0
        if not resolved_vecs:
            return [], np.zeros((0, 0), dtype=np.float32), encode_ms
        mat = np.stack([v for v in resolved_vecs if v is not None], axis=0)
        return resolved_ids, mat, encode_ms

    def retrieve(
        self,
        query: str,
        eligible_docs: Sequence[dict[str, Any]],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Score ONLY `eligible_docs` and return `[(turn_id, cosine_sim), ...]` passing all guardrails."""
        if not isinstance(query, str) or not query.strip() or not eligible_docs or top_k <= 0:
            self.last_stats = {
                "embed_query_ms": 0.0,
                "encode_docs_ms": 0.0,
                "score_filter_ms": 0.0,
                "eligible_count": len(eligible_docs) if eligible_docs else 0,
                "raw_scores": [],
                "top1_score": None,
                "bg_score": None,
                "returned": [],
                "rejected_reason": "empty_input",
            }
            return []

        eligible_ids, doc_mat, encode_docs_ms = self._ensure_eligible_vectors(eligible_docs)
        if not eligible_ids:
            self.last_stats = {
                "embed_query_ms": 0.0,
                "encode_docs_ms": encode_docs_ms,
                "score_filter_ms": 0.0,
                "eligible_count": 0,
                "raw_scores": [],
                "top1_score": None,
                "bg_score": None,
                "returned": [],
                "rejected_reason": "no_valid_docs",
            }
            return []

        t_q0 = time.perf_counter()
        q_vec = self._encode_query(query)
        embed_query_ms = (time.perf_counter() - t_q0) * 1000.0

        t_s0 = time.perf_counter()
        sims = doc_mat @ q_vec
        # Stable deterministic tie-break: higher cosine score first, then newer turn_id first.
        order = sorted(range(len(eligible_ids)), key=lambda i: (-float(sims[i]), -eligible_ids[i]))
        raw_scores = [(eligible_ids[i], float(sims[i])) for i in order]

        top1 = raw_scores[0][1]
        cfg = self.config
        n_docs = len(raw_scores)
        bg_score: float | None = None
        if n_docs >= 3:
            bg_vals = [s for _, s in raw_scores[min(2, n_docs - 1) :]]
            bg_score = float(np.median(bg_vals))

        returned: list[tuple[int, float]] = []
        rejected_reason = ""

        if top1 < cfg.min_top_score:
            rejected_reason = f"top1_below_min_top({top1:.3f}<{cfg.min_top_score:.3f})"
        elif (
            bg_score is not None
            and top1 < cfg.high_confidence_score
            and (top1 - bg_score) < cfg.min_bg_margin
        ):
            rejected_reason = (
                f"top1_bg_margin_too_small({top1 - bg_score:.3f}<{cfg.min_bg_margin:.3f})"
            )
        else:
            cap = min(int(top_k), cfg.max_hits)
            sec_bg_margin = cfg.min_bg_margin * cfg.secondary_bg_ratio
            for tid, score in raw_scores:
                if score < cfg.min_score:
                    break
                if (top1 - score) > cfg.max_drop_from_top:
                    break
                if (
                    bg_score is not None
                    and top1 < cfg.high_confidence_score
                    and (score - bg_score) < sec_bg_margin
                ):
                    break
                returned.append((tid, score))
                if len(returned) >= cap:
                    break
            if not returned:
                rejected_reason = "no_candidate_passed_floor"

        score_filter_ms = (time.perf_counter() - t_s0) * 1000.0
        self.last_stats = {
            "embed_query_ms": embed_query_ms,
            "encode_docs_ms": encode_docs_ms,
            "score_filter_ms": score_filter_ms,
            "eligible_count": n_docs,
            "raw_scores": raw_scores,
            "top1_score": top1,
            "bg_score": bg_score,
            "returned": returned,
            "rejected_reason": rejected_reason,
        }
        return returned

    def __call__(
        self,
        query: str,
        eligible_docs: Sequence[dict[str, Any]],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        return self.retrieve(query, eligible_docs, top_k=top_k)

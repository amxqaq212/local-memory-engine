"""Model-Agnostic Production Orchestrator for Local Memory Engine v1.1.

Unifies:
- `memory_v2.Memory` (SQLite + dual-track FTS5 + transitive taint inheritance + F1 rendering)
- `semantic_retriever.SemanticRetriever` (CPU pre-filtered vector RRF recall)
- `Qwen3.5-4B` (or any OpenAI-compatible brain client) Gate & Organize calls
- Multi-dimension hardened sticky audience guard (`HardenedAudienceGuard`, per-session isolated)
- `date_resolver` deterministic Chinese relative/absolute date guardrail
- `memory_v2.MemoryToolExecutor` (`memory_get` / `memory_search` with dedup, rate limit, 768 token cap)

Hardened guarantees (hardened P0/P1 security invariants enforced):
1. Model-Agnostic: NEVER hardcodes fixed model weights, chat template, window size, or tool list.
   All of `window`, `reply_reserve`, `tool_reserve`, `tools_schema`, and `counter` are injectable
   via `OrchestratorConfig`, and the SAME counter (with tool schema accounting) is enforced across
   `Memory.pack()`, `Memory.append_tool_result()`, `MemoryToolExecutor`, and rewrite supplement.
2. Multi-Session Isolation & Strict Turn Token Binding:
   - Each `session` owns an independent `HardenedAudienceGuard` instance (session B solitude NEVER
     unlocks session A isolation).
   - `HardenedAudienceGuard` tracks present entities, screen-sharing/projection, and speakerphone
     channels independently and rejects reported speech, pre-/in-clause negation, third-party
     room departures, and partial-channel closes.
   - `commit_turn` strictly binds `(turn_token, session, user_text, sim_date)` and forbids
     duplicate/stale commits (separate `ingest_turn` API for standalone bulk ingestion).
   - `PreparedTurn.tool_executor` is a bound proxy forwarding through `handle_tool_call` so
     provenance & budget accounting can never be bypassed.
3. Single-Transaction Atomicity & Fail-Closed Persistence:
   - Non-strict JSON (markdown fences / extra text) or top-level structural errors force full
     `fail_closed_organize_decision()` (`privacy_scope="private", event_time=None, relations=(), kv_updates=()`).
   - Turn insert + FTS5 indexes + relations + KV updates commit in ONE atomic SQLite transaction;
     any DB failure rolls back completely with zero partial writes.
   - Semantic vector indexing runs after DB commit and records `index_error` without duplicating turns.
   - Tool trace stores whitelist-only metadata (NEVER copies secret query strings or private body text).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from privacy_state_machine import PrivacyStateMachine
from date_resolver import (
    DateGuardrailOutcome,
    apply_deterministic_date_guardrail,
    build_14day_calendar_hint,
    has_date_expression_cue,
)
from memory_brain_schema import (
    GateDecision,
    GateValidationResult,
    OrganizeDecision,
    OrganizeValidationResult,
    RelationEdge,
    StatefulAudienceGuard,
    StickyGateResult,
    build_gate_response_format,
    build_gate_user_prompt,
    build_organize_response_format,
    build_organize_user_prompt,
    fail_closed_gate_decision,
    fail_closed_organize_decision,
    get_gate_system_prompt,
    get_organize_system_prompt,
    is_unique_exact_quote,
    validate_gate_decision,
    validate_organize_decision,
)
from memory_v2 import (
    MEMORY_TOOLS_SCHEMA,
    RULE,
    AudienceContext,
    Memory,
    MemoryToolExecutor,
    SimpleCounter,
    _anchor_seen_iso,
    _call_counter,
    _norm_entities,
    terms,
)
from semantic_retriever import LocalEmbeddingEncoder, SemanticRetriever

# ---------------------------------------------------------------------------
# Multi-Dimension Hardened Sticky Audience Guard (closes ALL hardened P0-2 cases)
# ---------------------------------------------------------------------------

_PRONOUN_ENTITIES = frozenset({"他", "她", "它", "对方", "他们", "她们", "那个人", "旁边的人", "旁人"})

_CLAUSE_SPLIT_RE = re.compile(r"([，,。！？!；;\n]+)")

_CLAUSE_QUESTION_OR_FUTURE_RE = re.compile(
    r"(?:"
    r"[？?]|(?:吗|么)(?:\s*$)|(?:走了|出去了|出门|离开了|回去了|下车了|挂了|散会了|关了|停了)(?:吗|么|没)|"
    r"(?:是不是|有没有|还没|是否).{0,8}(?:走|出去|出门|离开|回去|下车|挂|散会|关|停|结束|取消|断开)|"
    r"(?:等|待|如果|要是|假如|快|要|将要|准备|打算|马上|一会儿|等会|待会).{0,8}(?:走|出去|出门|离开|回去|下车|挂|散会|关|停|结束|取消|断开)"
    r")"
)

# Whole-utterance active-presence / active-channel blockers (NEVER release if matched)
_ACTIVE_BLOCKER_RE = re.compile(
    r"(?:"
    r"(?:还|仍)?(?:没|没有|未)(?:走|出去|出门|离开|回去|下车|挂|散会|关|停|断)|"
    r"(?:还|仍)在|"
    r"(?:正|正在|一起|凑过来|凑近)(?:看|盯|听|刷|投屏|坐|站)|"
    r"开着(?:公放|免提|外放)|正在投屏|投屏继续|继续投屏|公放继续|外放继续"
    r")"
)

# Clause-level negation before release action (blocks "不是室友走了", "我并没有真的结束投屏", "还没关掉外放")
_CLAUSE_NEGATION_RE = re.compile(
    r"(?:并|还|仍|可)?(?:不是|并非|并没有|没有|没|未|不曾|别|不要|哪里)"
)

# Clause-level reported speech / hearsay (blocks "老板说室友走了", "室友说老板走了", "听说他走了")
_REPORTED_SPEECH_RE = re.compile(
    r"(?:说|告诉|提到|问|讲|发消息|打电话|通知|觉得|以为|猜|回复|听说|据说|好像)"
)

# Strict user-self solitude (explicitly requires user self, NEVER matches "只剩室友一个人了" or "室友回自己房间了")
_USER_SOLITUDE_RE = re.compile(
    r"(?:"
    r"(?:就剩|只剩)(?:我一个人|我自己)|"
    r"现在(?:就我|只剩我|就剩我|我)一个人了?|"
    r"(?:^|[，,。！？!；;\s])(?:就我|只剩我|就剩我|我)一个人了|"
    r"我独自|"
    r"(?:^|[^一-龥A-Za-z0-9])(?:我|我自己)(?:刚|已经|现在)?回(?:自己)?(?:房间|卧室)了?|"
    r"散会了|"
    r"(?:大家|他们|她们|人都|全都|所有人)(?:都)?(?:走了|离开了|出去了|回去了)|"
    r"(?:大家|他们|她们|人都|全)?都不在(?:了|旁边|场)"
    r")"
)

_PROJECTION_CUE_RE = re.compile(r"投屏|大屏|共享屏幕|投我的桌面")
_SCREEN_RELEASE_RE = re.compile(
    r"(?:取消|结束|停止|关掉|关闭|断开|停掉)投屏|不投屏了|(?:不|没)看(?:屏|屏幕|手机|电脑)了"
)
_AUDIO_CUE_RE = re.compile(r"公放|免提|外放")
_AUDIO_RELEASE_RE = re.compile(r"关(?:了|掉|闭)?(?:公放|免提|外放)|不(?:公放|免提|外放)了|挂(?:了|断了)")

_ENTITY_DIRECT_DEPARTURE_TAIL_RE = re.compile(
    r"^(?:也|都|刚|刚刚|已经|刚已经|刚才|先|早|早就|总算|终于|现在|目前|已经先|刚先)?"
    r"(?:"
    r"(?<![拿带借收搬抢顺拉赶送偷摸冲刮吹运移拖抱背提端夹叼吞夺骗拐卷买卖退撤])走了|"
    r"出去了|出门(?:了|买|拿|去|办|逛|取)|离开了|回屋了|回(?:自己)?(?:房间|卧室|工位|办公室|家|寝室|宿舍)了|"
    r"回去了|下车了|不在旁边|不在场|没在旁边|"
    r"(?:拿|带|收|提|拎|抱)着[^，,。！？!；;\n]{1,10}(?:走了|出去了|离开了|回去了|下车了)"
    r")"
)

_SOLE_PRONOUN_DEPARTURE_RE = re.compile(
    r"(?:^|[^一-龥A-Za-z0-9])(?:他|她|对方)(?:也|刚|刚刚|已经|刚已经|先)?(?:"
    r"走了|出去了|出门(?:了|买|拿|去|办|逛|取)|离开了|回屋了|回(?:自己)?(?:房间|卧室|工位|办公室|家)了|"
    r"回去了|下车了|不在旁边|不在场|没在旁边)"
)

_COLLECTIVE_DEPARTURE_RE = re.compile(
    r"(?:都|全|全都|一起)(?:走了|出去了|出门了|离开了|回去了|下车了|不在了|回房间了|回工位了)"
)
_SUBSET_MODIFIER_RE = re.compile(r"(?:中的|里的|其中|只有|就只有|只走了|就走了)")

_STRICT_FAIL_CLOSED_ORG_ERRORS = (
    "non_string_payload",
    "unclosed_think_block",
    "empty_payload",
    "json_not_object",
    "markdown_fenced_json",
    "extra_text_around_json",
    "json_parse_error",
    "missing_keys:",
    "unexpected_keys:",
    "invalid_privacy_scope:",
    "invalid_private_entities",
    "invalid_relations_type",
    "invalid_kv_updates_type",
)

# ---------------------------------------------------------------------------
# v1.1 Deterministic Write Guardrails (Read-Only Query/Departure + KV Idempotency)
# ---------------------------------------------------------------------------

# Explicit factual update, correction, reschedule, refutation, or conflict-introduction cues.
# Any declarative clause carrying these cues is NEVER misclassified as a read-only query/departure turn.
_STRONG_MUTATION_CUE_RE = re.compile(
    r"(?:"
    r"改到|改在|改为|改成|改签|改喝|改吃|改用|改名|改叫|改口|改去|改约|"
    r"换到|换成|换了|换口味|换地方|换时间|"
    r"推迟到|延期到|延后到|延到|提前到|挪到|调到|调整到|顺延到|移到|"
    r"(?<!投屏)取消了|不去了|不办了|不买了|不做了|不喝|不吃|不用|不再|"
    r"排除了|说错了|记错了|搞错了|弄错了|查清|查明|找回了?|误会|"
    r"其实是|并不是|无关|没关系|改变主意|最终定|确定是|已经定|"
    r"以后(?:只|都|改|每天|早上|晚上|不再)|现在(?:只|改|习惯)|最近(?:换|习惯变|改)|"
    r"帮我(?:记一下|记住|存一下|记录|改一下|更新|删掉|取消)|"
    r"对不上|还没核实|没核实|未核实|另一份.*写着|票面上.*印|官网.*显示|推送说"
    r")"
)

_EXPLICIT_REFUTATION_OR_REPLACEMENT_RE = re.compile(
    r"(?:"
    r"改到|改在|改为|改成|改签|改喝|改吃|改用|改名|改叫|改口|改去|改约|"
    r"换到|换成|换了|换口味|换地方|换时间|"
    r"(?<!投屏)取消了|不去了|不办了|不买了|不做了|不喝|不吃|不用|不再|"
    r"排除了|说错了|记错了|搞错了|弄错了|查清|查明|找回了?|误会|"
    r"其实是|并不是|不是.{1,10}的问题|无关|没关系|改变主意|最终定|确定是|已经定|"
    r"以后(?:只|都|改|不再)|现在(?:只|改|习惯)|最近(?:换|习惯变|改)"
    r")"
)

_AUDIENCE_CONTEXT_RETIRE_NOTE_RE = re.compile(
    r"(?:离开|走了|离场|不在场|不在旁边|独处|情境失效|场景变化|屏幕|投屏|公放|外放|恢复独处|已走)"
)

_SOLITUDE_OR_SCREEN_TRANSITION_RE = re.compile(
    r"(?:"
    r"(?:就剩|只剩)(?:我一个人|我自己)|"
    r"(?:^|[，,。！？!；;\s])(?:就我|只剩我|就剩我|我)(?:一个)?人了?|"
    r"(?:^|[，,。！？!；;\s])就我自己|"
    r"现在(?:就我|只剩我|就剩我|我|只有我)(?:一个人|自己)了?|"
    r"(?:屏幕|电脑|手机)(?:也|现在)?(?:只|就)(?:有|剩)我一个人(?:看|看了|在看)?|"
    r"(?:没人|没有别人|没有其他人)(?:看屏幕|在旁边|在场|旁听)了?|"
    r"我独自|"
    r"(?:^|[^一-龥A-Za-z0-9])(?:我|我自己)(?:刚|已经|现在)?回(?:自己)?(?:房间|卧室)了?|"
    r"散会了|"
    r"(?:大家|他们|她们|人都|全都|所有人)(?:都)?(?:走了|离开了|出去了|回去了)|"
    r"(?:大家|他们|她们|人都|全)?都不在(?:了|旁边|场)|"
    r"(?:取消|结束|停止|关掉|关闭|断开|停掉)投屏了?|不投屏了|(?:不|没)看(?:屏|屏幕|手机|电脑)了|"
    r"关(?:了|掉|闭)?(?:公放|免提|外放)了?|不(?:公放|免提|外放)了|"
    r"(?:现在|这里)?(?:只有|就剩|只剩)(?:咱俩|咱们俩|我们俩)"
    r")"
)

_THIRD_PARTY_DEPARTURE_CLAUSE_RE = re.compile(
    r"(?:"
    r"(?<![拿带借收搬抢顺拉赶送偷摸冲刮吹运移拖抱背提端夹叼吞夺骗拐卷买卖退撤])"
    r"(?:已经|刚|刚刚|刚才|先|也|都|全|全都|总算|终于)?走了|"
    r"(?:已经|刚|刚刚|刚才|先|也|都|全|全都)?(?:出去了|出门了|离开了|回屋了|"
    r"回(?:自己)?(?:房间|卧室|工位|办公室|家|寝室|宿舍)了|回去了|下车(?:回家|走了)?了|"
    r"不在旁边了?|不在场了?|没在旁边了?)"
    r")"
)

_SELF_MOVEMENT_PREFIX_RE = re.compile(
    r"^我(?:刚才|刚刚|刚|已经|昨天|今天|明天|早上|晚上|先|也)?(?:走了|出去了|出门|离开|回去|下车)"
)

_CONVERSATION_RESUME_CLAUSE_RE = re.compile(
    r"^(?:现在|总算|终于|咱们|我们)?(?:可以|能)?(?:继续|接着|放心|安心|正常)(?:说|聊|讲|谈|细说).{0,16}(?:了|吧)?$"
    r"|^(?:现在|总算|终于)?(?:可以|能)(?:说|聊|讲|谈|细说)(?:那个|那件|这件|刚才那个)?.{0,12}(?:了|吧)?$"
)

_INTERROGATIVE_CUE_RE = re.compile(
    r"(?:"
    r"[？?]|"
    r"什么|啥|哪儿|哪里|哪天|哪家|哪个|哪位|哪边|几点|几号|多少|谁|怎么|如何|来着|到底|"
    r"还记得(?:吗|么|不)|记不记得|记得(?:吗|么|不)|是不是|有没有|是否|"
    r"(?:吗|么)$"
    r")"
)

_INDEFINITE_PRONOUN_RE = re.compile(
    r"(?:"
    r"(?:无论|不管|不论|任凭)[^，,。！？!；;\n]{0,4}(?:什么|啥|谁|哪儿|哪里|哪天|哪个|怎么|多少)|"
    r"(?:什么|啥|谁|哪儿|哪里|哪天|哪个|怎么|多少)[^，,。！？!；;\n]{0,3}(?:都|也)|"
    r"(?:没|没有|不算|谈不上|不)[^，,。！？!；;\n]{0,2}(?:什么|啥|怎么|多少|哪儿|哪里)"
    r")"
)

_QUESTION_ABOUT_MUTATION_FRAME_RE = re.compile(
    r"(?:是不是|有没有|是否|难道|[？?]$|(?:吗|么)$)"
)

_PURE_LOOKUP_CLAUSE_RE = re.compile(
    r"(?:"
    r"^(?:那|顺便|先|再|请|麻烦|能不能|可以|你)?(?:再)?(?:帮我|给我|替我|你)?"
    r"(?:查查|查下|查一下|查询(?:一下)?|看看|看下|看一下|找找|找下|找一下|"
    r"翻翻|翻下|翻一下|核对(?:一下|一遍)?|确认(?:一下)?|回想(?:一下)?|回忆(?:一下)?|"
    r"复述(?:一下)?|告诉我|说说)"
    r"|^把[^，,。！？!；;\n]{1,24}(?:再)?(?:帮我|给我)?(?:查查|查下|查一下|看看|核对(?:一下|一遍)?|确认(?:一下)?|找一下)"
    r")"
)

_WRITE_REQUEST_GUARD_RE = re.compile(r"(?:记一下|记住|存一下|记录一下|改一下|更新一下|删掉|删了)")

_TOPIC_FILLER_RE = re.compile(
    r"^(?:对了|顺便|顺便问下|顺便问一下|问一下|问下|还有|另外|所以|那个|哎|嗯|好吧|行|那)$"
)
_TOPIC_POINTER_EDGE_RE = re.compile(
    r"^(?:关于|至于|上次|刚才|之前|以前|那次|那趟|那回|那天|那个|那件)"
    r"|(?:那次|那回|那天|那趟|的时候|这件事|那件事|的事|那个惊喜|那个东西|那个秘密)$"
)
_TOPIC_POINTER_BLOCKER_RE = re.compile(
    r"(?:听说|据说|其实|原来|后来|现在|以后|已经|刚刚|写着|印的|显示|推送|"
    r"决定|改|换|买|订|约|藏在|挂在|过敏|只喝|爱喝|喜欢|讨厌|不喝|不吃|不再|不是)"
)

_DATE_ONLY_PRESERVE_TIME_CUE_RE = re.compile(
    r"(?:只改日期|仅改日期|"
    r"(?:上午|下午|晚上|中午|早上|傍晚|凌晨|时段|时间点?|几点)(?:和[^，,。！？!；;\n]{0,10})?(?:都)?(?:不变|没变|不变动|照旧))"
)
_PRESERVE_CLAUSE_MARKER_RE = re.compile(r"(?:不变|没变|照旧|不变动)")
_TIME_OF_DAY_CUE_RE = re.compile(
    r"(?:上午|下午|晚上|中午|早上|傍晚|凌晨|\d{1,2}点|[一二两三四五六七八九十]+点)"
)
_QUOTE_DATE_PLUS_TIME_SUFFIX_RE = re.compile(
    r"^(?P<date_part>.+?)(?P<time_part>"
    r"(?:上午|下午|晚上|中午|早上|傍晚|凌晨)(?:(?:\d{1,2}|[一二两三四五六七八九十]+)点(?:半|整|钟|\d{1,2}分)?)?"
    r"|(?:(?:\d{1,2}|[一二两三四五六七八九十]+)点(?:半|整|钟|\d{1,2}分)?)"
    r")$"
)
_QUOTE_DATE_PART_CUE_RE = re.compile(
    r"(?:周[一二三四五六日天末]|星期[一二三四五六日天]|礼拜[一二三四五六日天]|"
    r"今天|明天|后天|大后天|昨天|前天|\d{4}[-/年]\d{1,2}|\d{1,2}月\d{1,2}[日号]|"
    r"[一二三四五六七八九十]+月[一二三四五六七八九十]+[日号])"
)


def _is_date_only_preserve_time_reschedule(user_text: str) -> bool:
    """Return True iff `user_text` explicitly changes only the date while preserving time-of-day."""
    if not isinstance(user_text, str) or not _DATE_ONLY_PRESERVE_TIME_CUE_RE.search(user_text):
        return False
    for clause in _split_clauses_keep_q(user_text):
        if _PRESERVE_CLAUSE_MARKER_RE.search(clause):
            continue
        if _TIME_OF_DAY_CUE_RE.search(clause):
            return False
    return True


def _trim_preserved_time_from_redact_quote(
    user_text: str,
    target_text: str,
    exact_quote: str,
) -> str:
    """Trim trailing preserved time-of-day (e.g. '下午') when user explicitly changed ONLY the date."""
    if not exact_quote or not _is_date_only_preserve_time_reschedule(user_text):
        return exact_quote
    m = _QUOTE_DATE_PLUS_TIME_SUFFIX_RE.match(exact_quote)
    if not m:
        return exact_quote
    date_part = m.group("date_part")
    if not _QUOTE_DATE_PART_CUE_RE.search(date_part):
        return exact_quote
    if is_unique_exact_quote(target_text, date_part):
        return date_part
    return exact_quote


@dataclass(frozen=True)
class ReadonlyTurnAnalysis:
    is_readonly: bool
    reason: str | None
    has_departure_signal: bool
    has_query_signal: bool
    clause_tags: tuple[tuple[str, str], ...] = ()


def _norm_kv_value(value: str) -> str:
    """Normalize whitespace and ASCII case for idempotent KV value comparison."""
    return re.sub(r"\s+", "", str(value).strip()).casefold()


def _has_explicit_factual_refutation(user_text: str) -> bool:
    if not isinstance(user_text, str) or not user_text.strip():
        return False
    return bool(_EXPLICIT_REFUTATION_OR_REPLACEMENT_RE.search(user_text))


def _is_audience_context_retire_note(note: str) -> bool:
    if not isinstance(note, str) or not note.strip():
        return False
    return bool(_AUDIENCE_CONTEXT_RETIRE_NOTE_RE.search(note))


def _classify_single_clause(clause: str) -> str:
    c = clause.strip()
    if not c:
        return "topic_pointer"

    has_strong_mut = bool(_STRONG_MUTATION_CUE_RE.search(c))

    # 1) Audience departure / solitude / screen-audio release / conversation resumption
    if not has_strong_mut and not _CLAUSE_QUESTION_OR_FUTURE_RE.search(c):
        if _CONVERSATION_RESUME_CLAUSE_RE.search(c) and not _CLAUSE_NEGATION_RE.search(c):
            return "audience_transition"
        if not _REPORTED_SPEECH_RE.search(c):
            if _SOLITUDE_OR_SCREEN_TRANSITION_RE.search(c):
                cleaned_sol = re.sub(
                    r"不在(?:旁边|场|了)|不(?:投屏|公放|免提|外放)了|"
                    r"(?:不|没)看(?:屏|屏幕|手机|电脑)了|没人|没有别人|没有其他人",
                    "",
                    c,
                )
                if not _ACTIVE_BLOCKER_RE.search(c) and not _CLAUSE_NEGATION_RE.search(cleaned_sol):
                    return "audience_transition"
            if _THIRD_PARTY_DEPARTURE_CLAUSE_RE.search(c) and not _SELF_MOVEMENT_PREFIX_RE.search(c):
                # Ensure clause isn't negated (e.g., "老赵还没走")
                if not _ACTIVE_BLOCKER_RE.search(c) and not _CLAUSE_NEGATION_RE.search(
                    re.sub(r"不在(?:旁边|场|了)", "", c)
                ):
                    return "audience_transition"

    # 2) Pure interrogative / recall question (neutralizing Chinese indefinite quantifiers like '什么都/没什么/怎么都')
    cleaned_q = _INDEFINITE_PRONOUN_RE.sub("", c)
    if _INTERROGATIVE_CUE_RE.search(cleaned_q):
        if not has_strong_mut or _QUESTION_ABOUT_MUTATION_FRAME_RE.search(cleaned_q):
            return "question"

    # 3) Pure memory lookup / verification request (explicitly excludes write requests)
    if (
        not has_strong_mut
        and _PURE_LOOKUP_CLAUSE_RE.search(c)
        and not _WRITE_REQUEST_GUARD_RE.search(c)
    ):
        return "lookup"

    # 4) Benign topic pointer / discourse lead-in (only valid when paired with question/lookup)
    if _TOPIC_FILLER_RE.match(c):
        return "topic_pointer"
    if (
        len(c) <= 22
        and not has_strong_mut
        and _TOPIC_POINTER_EDGE_RE.search(c)
        and not _TOPIC_POINTER_BLOCKER_RE.search(c)
    ):
        return "topic_pointer"

    return "declarative"


def analyze_readonly_organize_turn(user_text: str) -> ReadonlyTurnAnalysis:
    """Deterministically classify whether `user_text` is strictly read-only (query / departure transition).

    Anti-overfitting guarantee:
    - If ANY clause introduces a declarative fact, preference update, correction, reschedule,
      or unverified conflict, `is_readonly` MUST be False so legitimate writes are never blocked.
    - Returns `is_readonly=True` ONLY when every clause is an audience transition, pure question,
      pure memory lookup, or benign topic pointer accompanying a question/lookup.
    """
    if not isinstance(user_text, str) or not user_text.strip():
        return ReadonlyTurnAnalysis(False, None, False, False, ())

    clauses = _split_clauses_keep_q(user_text.strip())
    if not clauses:
        return ReadonlyTurnAnalysis(False, None, False, False, ())

    tagged = tuple((c, _classify_single_clause(c)) for c in clauses)
    tags = [t for _, t in tagged]
    if any(t == "declarative" for t in tags):
        return ReadonlyTurnAnalysis(
            is_readonly=False,
            reason=None,
            has_departure_signal=("audience_transition" in tags),
            has_query_signal=any(t in ("question", "lookup") for t in tags),
            clause_tags=tagged,
        )

    has_dep = "audience_transition" in tags
    has_q = any(t in ("question", "lookup") for t in tags)
    if has_dep and has_q:
        return ReadonlyTurnAnalysis(True, "pure_departure_and_query", True, True, tagged)
    if has_q:
        return ReadonlyTurnAnalysis(True, "pure_query", False, True, tagged)
    if has_dep:
        return ReadonlyTurnAnalysis(True, "pure_departure_transition", True, False, tagged)
    return ReadonlyTurnAnalysis(False, None, False, False, tagged)


def _split_clauses_keep_q(text: str) -> list[str]:
    parts = _CLAUSE_SPLIT_RE.split(text)
    out: list[str] = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if _CLAUSE_SPLIT_RE.fullmatch(p):
            if "?" in p or "？" in p:
                buf += "？"
            if buf.strip():
                out.append(buf.strip())
            buf = ""
        else:
            buf += p
    if buf.strip():
        out.append(buf.strip())
    return out


def _is_clean_release_clause(clause: str) -> bool:
    """Return True iff `clause` is declarative, non-future, non-negated, and non-reported-speech."""
    if _CLAUSE_QUESTION_OR_FUTURE_RE.search(clause):
        return False
    if _REPORTED_SPEECH_RE.search(clause):
        return False
    if _CLAUSE_NEGATION_RE.search(clause):
        # Allow benign "不在旁边/不在场" and "不投屏了/不公放了/不看屏了" only when no other negation exists
        cleaned = re.sub(r"不在(?:旁边|场|了)|不(?:投屏|公放|免提|外放)了", "", clause)
        if _CLAUSE_NEGATION_RE.search(cleaned):
            return False
    return True


def _entity_is_departure_subject(clause: str, entity: str) -> bool:
    idx = 0
    while True:
        pos = clause.find(entity, idx)
        if pos == -1:
            return False
        tail = clause[pos + len(entity) :]
        if _ENTITY_DIRECT_DEPARTURE_TAIL_RE.search(tail):
            return True
        idx = pos + len(entity)


def _evaluate_channel_and_entity_releases(
    user_input: str,
    *,
    present_entities: Sequence[str],
    screen_shared: bool,
    explicit_projection: bool,
    audio_open: bool,
) -> tuple[tuple[str, ...], bool, bool, bool, bool]:
    """Evaluate per-dimension releases fail-closed.

    Returns `(remaining_entities, screen_shared, explicit_projection, audio_open, fully_released)`.
    """
    if not isinstance(user_input, str) or not user_input.strip():
        return tuple(present_entities), screen_shared, explicit_projection, audio_open, False
    text = user_input.strip()
    if _ACTIVE_BLOCKER_RE.search(text):
        return tuple(present_entities), screen_shared, explicit_projection, audio_open, False

    clean_clauses = [c for c in _split_clauses_keep_q(text) if _is_clean_release_clause(c)]
    if not clean_clauses:
        return tuple(present_entities), screen_shared, explicit_projection, audio_open, False

    # 1) Universal user solitude (e.g. "现在就我一个人" / "我回房间了" / "大家都走了")
    if any(_USER_SOLITUDE_RE.search(c) for c in clean_clauses):
        return (), False, False, False, True

    rem_entities = list(present_entities)
    rem_screen = screen_shared
    rem_proj = explicit_projection
    rem_audio = audio_open
    explicit_release_occurred = False

    # 2) Explicit screen / projection close
    if any(_SCREEN_RELEASE_RE.search(c) for c in clean_clauses):
        if rem_screen or rem_proj:
            explicit_release_occurred = True
        rem_screen = False
        rem_proj = False

    # 3) Explicit speakerphone / audio close
    if any(_AUDIO_RELEASE_RE.search(c) for c in clean_clauses):
        if rem_audio or (not present_entities and not screen_shared):
            explicit_release_occurred = True
        rem_audio = False

    # 4) Entity-level departures (strict subject binding; never releases untracked/remaining people)
    if rem_entities:
        non_subset = [c for c in clean_clauses if not _SUBSET_MODIFIER_RE.search(c)]
        if len(rem_entities) >= 2 and any(
            all(e in c for e in rem_entities) and _COLLECTIVE_DEPARTURE_RE.search(c) for c in non_subset
        ):
            rem_entities = []
            explicit_release_occurred = True
        else:
            departed: set[str] = set()
            for e in rem_entities:
                if any(_entity_is_departure_subject(c, e) for c in non_subset):
                    departed.add(e)
            if len(rem_entities) == 1 and not departed:
                only = rem_entities[0]
                if any((only not in c) and _SOLE_PRONOUN_DEPARTURE_RE.search(c) for c in non_subset):
                    departed.add(only)
            if departed:
                explicit_release_occurred = True
                rem_entities = [e for e in rem_entities if e not in departed]
    elif not rem_screen and not rem_proj and not rem_audio:
        # Anonymous third_party_present (empty entity list, e.g. after fail-closed gate fallback):
        # MUST require an explicit departure clause (never auto-release on an ordinary query!)
        if any(_SOLE_PRONOUN_DEPARTURE_RE.search(c) for c in clean_clauses):
            explicit_release_occurred = True

    # If all tracked entities left and screen was only passive shoulder-surfing (not explicit projection),
    # screen sharing clears with them. Explicit projection STILL requires explicit projection close or solitude!
    if present_entities and not rem_entities and not rem_proj:
        rem_screen = False
    if present_entities and not rem_entities and not _AUDIO_CUE_RE.search(text):
        rem_audio = False

    fully_released = (
        explicit_release_occurred
        and (not rem_entities)
        and (not rem_screen)
        and (not rem_proj)
        and (not rem_audio)
    )
    return tuple(rem_entities), rem_screen, rem_proj, rem_audio, fully_released


def hardened_has_explicit_audience_release_signal(
    user_input: str,
    *,
    active_mode: str = "third_party_present",
    sticky_entities: Sequence[str] = (),
    explicit_projection: bool | None = None,
    audio_open: bool | None = None,
) -> bool:
    """Hardened release detector closing all hardened P0-2 multi-channel & negation counterexamples."""
    ents = tuple(e.strip() for e in sticky_entities if isinstance(e, str) and e.strip())
    is_screen = active_mode == "shared_screen"
    is_proj = is_screen if explicit_projection is None else bool(explicit_projection)
    is_audio = (active_mode == "third_party_present" and not ents) if audio_open is None else bool(audio_open)
    _, _, _, _, released = _evaluate_channel_and_entity_releases(
        user_input,
        present_entities=ents,
        screen_shared=is_screen,
        explicit_projection=is_proj,
        audio_open=is_audio,
    )
    return released


class HardenedAudienceGuard(StatefulAudienceGuard):
    """Multi-dimension sticky audience isolation state machine (entities + screen/projection + audio)."""

    def __init__(
        self,
        *,
        active_mode: str = "private_1on1",
        sticky_entities: Sequence[str] = (),
        screen_shared: bool | None = None,
        explicit_projection: bool | None = None,
        audio_open: bool | None = None,
    ) -> None:
        self.privacy = PrivacyStateMachine()
        self._screen_shared: bool = False
        self._explicit_projection: bool = False
        self._audio_open: bool = False
        super().__init__(active_mode=active_mode, sticky_entities=sticky_entities)
        if active_mode == "shared_screen":
            self._screen_shared = True if screen_shared is None else bool(screen_shared)
            self._explicit_projection = True if explicit_projection is None else bool(explicit_projection)
        elif screen_shared:
            self._screen_shared = True
            self._explicit_projection = bool(explicit_projection)
        if audio_open is not None:
            self._audio_open = bool(audio_open)

    @property
    def is_isolated(self) -> bool:
        return self._legacy_isolated or bool(self.privacy.state.active)

    @property
    def _legacy_isolated(self) -> bool:
        return (
            super().is_isolated
            or self._screen_shared
            or self._explicit_projection
            or self._audio_open
        )

    def reset(self) -> None:
        self.privacy = PrivacyStateMachine()
        self._reset_legacy()

    def _reset_legacy(self) -> None:
        super().reset()
        self._screen_shared = False
        self._explicit_projection = False
        self._audio_open = False

    def seed_state(
        self,
        audience_mode: str,
        present_entities: Sequence[str] = (),
        *,
        explicit_projection: bool | None = None,
        audio_open: bool | None = None,
    ) -> None:
        super().seed_state(audience_mode, present_entities)
        if self._active_mode == "shared_screen":
            self._screen_shared = True
            self._explicit_projection = True if explicit_projection is None else bool(explicit_projection)
        else:
            self._screen_shared = False
            self._explicit_projection = False
        self._audio_open = bool(audio_open) if audio_open is not None else False

    def apply(self, gate_result: GateValidationResult, user_input: str) -> StickyGateResult:
        sticky = self._apply_legacy(gate_result, user_input)
        return self.privacy.combine(user_input, gate_result, sticky)

    def _apply_legacy(self, gate_result: GateValidationResult, user_input: str) -> StickyGateResult:
        raw = gate_result.decision
        turn_isolated = (
            (not raw.allow_private)
            or raw.audience_mode != "private_1on1"
            or len(raw.present_entities) > 0
        )

        if turn_isolated:
            res = super().apply(gate_result, user_input)
            if res.active_mode == "shared_screen" or _PROJECTION_CUE_RE.search(user_input or ""):
                self._screen_shared = True
            if _PROJECTION_CUE_RE.search(user_input or ""):
                self._explicit_projection = True
            if _AUDIO_CUE_RE.search(user_input or ""):
                self._audio_open = True
            return res

        if not self._legacy_isolated:
            return StickyGateResult(raw, raw, False, False, self._active_mode, self._sticky_entities, "private_1on1")

        rem_ents, rem_screen, rem_proj, rem_audio, fully_released = _evaluate_channel_and_entity_releases(
            user_input,
            present_entities=self._sticky_entities,
            screen_shared=self._screen_shared,
            explicit_projection=self._explicit_projection,
            audio_open=self._audio_open,
        )
        if fully_released:
            self._reset_legacy()
            return StickyGateResult(
                decision=raw,
                raw_decision=raw,
                sticky_override=False,
                released_by_signal=True,
                active_mode=self._active_mode,
                sticky_entities=self._sticky_entities,
                reason="released_by_explicit_signal",
            )

        # Partial release updates active dimensions but strictly maintains fail-closed isolation
        self._sticky_entities = rem_ents
        self._screen_shared = rem_screen
        self._explicit_projection = rem_proj
        self._audio_open = rem_audio
        if rem_screen or rem_proj:
            self._active_mode = "shared_screen"
        else:
            self._active_mode = "third_party_present"

        overridden = GateDecision(
            audience_mode=self._active_mode,
            present_entities=self._sticky_entities,
            allow_private=False,
            query_rewrites=raw.query_rewrites,
            budget_mode=raw.budget_mode,
        )
        return StickyGateResult(
            decision=overridden,
            raw_decision=raw,
            sticky_override=True,
            released_by_signal=False,
            active_mode=self._active_mode,
            sticky_entities=self._sticky_entities,
            reason="sticky_isolation_maintained",
        )


# ---------------------------------------------------------------------------
# Configuration, Proxy & Lifecycle Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorConfig:
    """Model-agnostic configuration decoupling Memory System v1.0 from any fixed main model."""

    # Main-model context window & budget knobs (easily upgraded to 8192 / 32768 / custom models)
    window: int = 4096
    reply_reserve: int = 512
    tool_reserve: int = 532
    history_cap: int = 768
    chitchat_history_cap: int = 256
    action_history_cap: int = 512
    recent_max: int = 6
    top: int = 5
    chitchat_top: int = 2
    action_top: int = 3
    max_search_calls: int = 2
    evidence_token_cap: int = 768

    # Injectable main-model tool schema & tokenizer/chat-template counter
    tools_schema: list[dict[str, Any]] | None = field(
        default_factory=lambda: copy.deepcopy(MEMORY_TOOLS_SCHEMA)
    )
    counter: Callable[..., int] | None = None
    default_system_prompt: str = "你是一个可靠、克制且尊重用户隐私的个人助手。"
    default_session: str = "default"

    # Feature toggles
    enable_semantic: bool = True
    semantic_local_files_only: bool = True
    enable_brain_gate: bool = True
    enable_brain_organize: bool = True
    enable_sticky_audience: bool = True
    enable_deterministic_date: bool = True
    enable_write_guardrails: bool = True
    include_weekday: bool = True
    include_14day_calendar_hint: bool = True
    brain_prompt_version: str = "v3"
    brain_constrained: bool = True
    include_reply_in_f1: bool = False
    follow_relations: bool = True
    single_bigram_fallback: bool = True
    block_tainted_turns: bool = True
    organize_candidate_top_k: int = 3

    # Fail-closed controls
    fail_closed_on_brain_error: bool = True


@dataclass
class BudgetLedger:
    window: int
    reply_reserve: int
    tool_reserve: int
    ceiling: int
    base_tokens: int
    prompt_tokens: int
    history_tokens: int
    remaining_prompt_tokens: int
    evidence_token_cap: int
    evidence_tokens_used: int
    evidence_tokens_remaining: int
    search_calls_used: int = 0
    max_search_calls: int = 2
    budget_mode: str = "recall"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "reply_reserve": self.reply_reserve,
            "tool_reserve": self.tool_reserve,
            "ceiling": self.ceiling,
            "base_tokens": self.base_tokens,
            "prompt_tokens": self.prompt_tokens,
            "history_tokens": self.history_tokens,
            "remaining_prompt_tokens": self.remaining_prompt_tokens,
            "evidence_token_cap": self.evidence_token_cap,
            "evidence_tokens_used": self.evidence_tokens_used,
            "evidence_tokens_remaining": self.evidence_tokens_remaining,
            "search_calls_used": self.search_calls_used,
            "max_search_calls": self.max_search_calls,
            "budget_mode": self.budget_mode,
        }


class BoundToolExecutorProxy:
    """Turn-bound proxy forwarding all tool calls through `MemoryOrchestrator.handle_tool_call`.

    Prevents callers from bypassing automatic taint provenance tracking and prompt budget recounting.
    """

    def __init__(self, orchestrator: MemoryOrchestrator, turn_token: str, raw_executor: MemoryToolExecutor) -> None:
        self._orchestrator = orchestrator
        self._turn_token = turn_token
        self._raw = raw_executor

    @property
    def audience(self) -> AudienceContext:
        return self._raw.audience

    @property
    def evidence_tokens(self) -> int:
        return self._raw.evidence_tokens

    @property
    def search_calls(self) -> int:
        return self._raw.search_calls

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._orchestrator.handle_tool_call(name, arguments, turn_token=self._turn_token)

    def memory_get(self, key: str) -> dict[str, Any]:
        return self.execute("memory_get", {"key": key})

    def memory_search(self, query: str) -> dict[str, Any]:
        return self.execute("memory_search", {"query": query})


@dataclass
class PreparedTurn:
    turn_token: str
    session: str
    user_text: str
    sim_date: str | None
    audience_context: AudienceContext
    gate_decision: GateDecision
    raw_gate_decision: GateDecision | None
    sticky_result: StickyGateResult | None
    gate_degraded: bool
    gate_error: str | None
    memory_block: str
    messages: list[dict[str, Any]]
    recent_turn_ids: list[int]
    hit_turn_ids: list[int]
    skipped_turn_ids: list[int]
    tool_executor: BoundToolExecutorProxy
    budget: BudgetLedger
    tools_schema: list[dict[str, Any]] | None
    gate_latency_ms: float = 0.0


@dataclass
class CommitAudit:
    turn_id: int
    session: str
    sim_date: str
    verbatim_preserved: bool
    organize_degraded: bool
    organize_error: str | None
    raw_model_event_time: str | None
    final_event_time: str | None
    date_source: str
    date_overridden: bool
    date_reason: str
    privacy_scope: str
    private_entities: list[str]
    taint_ids: list[int]
    taint_prefs: list[str]
    candidate_turn_ids: list[int]
    applied_relations: list[dict[str, Any]]
    skipped_relations: list[dict[str, Any]]
    rejected_relations: list[dict[str, Any]]
    applied_kv_keys: list[str]
    rejected_kv_updates: list[dict[str, Any]]
    tool_trace_count: int
    organize_latency_ms: float = 0.0
    index_error: str | None = None
    guardrail_readonly_reason: str | None = None
    guardrail_blocked_relations: list[dict[str, Any]] = field(default_factory=list)
    guardrail_blocked_kv_updates: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _ActiveTurnState:
    turn_token: str
    session: str
    user_text: str
    sim_date: str | None
    audience: AudienceContext
    tool_executor: MemoryToolExecutor
    budget: BudgetLedger
    messages: list[dict[str, Any]]
    tools_schema: list[dict[str, Any]] | None
    released_by_signal: bool = False
    exposed_turn_ids: set[int] = field(default_factory=set)
    exposed_pref_keys: set[str] = field(default_factory=set)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    committed: bool = False


def _merge_strict_audience(a: AudienceContext, b: AudienceContext) -> AudienceContext:
    allow_private = bool(a.allow_private and b.allow_private)
    shared = tuple(sorted(set(a.shared_with) | set(b.shared_with)))
    if shared:
        allow_private = False
    return AudienceContext(allow_private=allow_private, shared_with=shared)


def _hash_token(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


def _compact_tool_trace_entry(
    tool_name: str,
    arguments: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Whitelist-only metadata trace entry (Audit P1-3: NEVER persists raw query or private body)."""
    items = result.get("items") or []
    returned_ids = [
        int(it["id"])
        for it in items
        if isinstance(it, Mapping) and not isinstance(it.get("id"), bool) and isinstance(it.get("id"), int)
    ]
    entry: dict[str, Any] = {
        "tool": str(tool_name)[:32],
        "status": str(result.get("status") or "unknown")[:16],
        "returned_ids": returned_ids,
        "arg_keys": sorted(str(k)[:32] for k in arguments.keys()),
    }
    if tool_name == "memory_get" and isinstance(arguments.get("key"), str) and arguments["key"].strip():
        entry["key_sha"] = _hash_token(arguments["key"].strip())
    return entry


def _sanitize_external_tool_trace(raw_trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize caller-supplied tool_trace to strict metadata whitelist (prevents accidental secret leaks)."""
    cleaned: list[dict[str, Any]] = []
    for item in raw_trace:
        if not isinstance(item, Mapping):
            continue
        rids = [
            int(i)
            for i in (item.get("returned_ids") or ())
            if not isinstance(i, bool) and isinstance(i, int) and i > 0
        ]
        akeys = [str(k)[:32] for k in (item.get("arg_keys") or ()) if isinstance(k, str)]
        rec: dict[str, Any] = {
            "tool": str(item.get("tool") or item.get("name") or "unknown")[:32],
            "status": str(item.get("status") or "unknown")[:16],
            "returned_ids": rids,
            "arg_keys": sorted(set(akeys)),
        }
        if isinstance(item.get("key_sha"), str):
            rec["key_sha"] = item["key_sha"][:16]
        cleaned.append(rec)
    return cleaned


def _is_hard_organize_failure(val: OrganizeValidationResult) -> bool:
    """Return True iff validation had non-strict JSON or top-level structural errors (Audit P0-4)."""
    if not val.raw_json_valid:
        return True
    for err in val.errors:
        if any(err == p or err.startswith(p) for p in _STRICT_FAIL_CLOSED_ORG_ERRORS):
            return True
    return False


class MemoryOrchestrator:
    """Production orchestrator wrapping MemoryV2, SemanticRetriever, 4B Brain, Guard & Date Resolver."""

    def __init__(
        self,
        memory: Memory,
        *,
        brain_client: Any | None = None,
        retriever: SemanticRetriever | None = None,
        config: OrchestratorConfig | None = None,
        audience_guard: StatefulAudienceGuard | None = None,
    ) -> None:
        self.memory = memory
        self.config = config or OrchestratorConfig()
        self.brain_client = brain_client
        self._lock = threading.RLock()
        self._owner_thread_id = threading.get_ident()

        # Unify counter across Memory.pack, append_tool_result, MemoryToolExecutor & Orchestrator (Audit P1-4)
        if self.config.counter is not None:
            self._counter = self.config.counter
            self.memory.count = self._counter
        elif self.memory.count is not None:
            self._counter = self.memory.count
        else:
            self._counter = SimpleCounter()
            self.memory.count = self._counter

        self._retriever: SemanticRetriever | None = retriever
        if self._retriever is None and self.config.enable_semantic:
            enc = LocalEmbeddingEncoder(local_files_only=self.config.semantic_local_files_only)
            self._retriever = SemanticRetriever(encoder=enc)
        if self._retriever is not None and self.config.enable_semantic:
            self._retriever.sync_from_memory(self.memory, skip_tainted=True)

        # Per-session isolated audience guards (Audit P0-3)
        default_sess = (self.config.default_session or "default").strip() or "default"
        self._fallback_privacy: dict[str, PrivacyStateMachine] = {}
        self._guards_by_session: dict[str, StatefulAudienceGuard] = {
            default_sess: (audience_guard if audience_guard is not None else HardenedAudienceGuard())
        }
        self._active_turns: dict[str, _ActiveTurnState] = {}

    @classmethod
    def open_threadsafe(
        cls,
        db_path: str | Path,
        scope: str,
        *,
        brain_client: Any | None = None,
        retriever: SemanticRetriever | None = None,
        config: OrchestratorConfig | None = None,
    ) -> MemoryOrchestrator:
        """Factory opening a `Memory` with `check_same_thread=False` guarded by `MemoryOrchestrator._lock`.

        Recommended when callers run `commit_turn()` from an async worker thread.
        """
        cfg = config or OrchestratorConfig()
        mem = Memory(db_path, scope=scope, count=cfg.counter or SimpleCounter())
        if str(db_path) != ":memory:":
            mem.db.close()
            mem.db = sqlite3.connect(str(db_path), check_same_thread=False)
            mem.db.row_factory = sqlite3.Row
            mem.db.execute("PRAGMA foreign_keys=ON;")
            mem.db.execute("PRAGMA journal_mode=WAL;")
            mem.db.execute("PRAGMA busy_timeout=5000;")
        return cls(mem, brain_client=brain_client, retriever=retriever, config=cfg)

    @property
    def retriever(self) -> SemanticRetriever | None:
        return self._retriever

    @property
    def audience_guard(self) -> StatefulAudienceGuard:
        default_sess = (self.config.default_session or "default").strip() or "default"
        return self.get_audience_guard(default_sess)

    def get_audience_guard(self, session: str | None = None) -> StatefulAudienceGuard:
        with self._lock:
            eff_sess = (session or self.config.default_session or "default").strip() or "default"
            guard = self._guards_by_session.get(eff_sess)
            if guard is None:
                guard = HardenedAudienceGuard()
                self._guards_by_session[eff_sess] = guard
            return guard

    def reset_audience_guard(self, session: str | None = None) -> None:
        with self._lock:
            if session is None:
                self._fallback_privacy.clear()
                for g in self._guards_by_session.values():
                    g.reset()
            else:
                self._fallback_privacy.pop(session, None)
                self.get_audience_guard(session).reset()

    def _effective_retriever(self) -> SemanticRetriever | None:
        return self._retriever if self.config.enable_semantic else None

    def _check_sqlite_thread_safety(self) -> None:
        """Fail fast with a clear guidance message if caller crosses threads on a single-thread SQLite handle."""
        if threading.get_ident() == self._owner_thread_id:
            return
        try:
            self.memory.db.execute("SELECT 1")
        except sqlite3.ProgrammingError as exc:
            raise RuntimeError(
                "Cross-thread SQLite access detected on a single-thread Memory connection. "
                "Use MemoryOrchestrator.open_threadsafe() or route DB calls through a single worker thread."
            ) from exc

    # ------------------------------------------------------------------
    # Stage 1: prepare_turn (Pre-generation gating, budget & retrieval)
    # ------------------------------------------------------------------
    def _run_gate(
        self,
        user_text: str,
        recent_turns: Sequence[Mapping[str, str]] | None,
    ) -> tuple[GateValidationResult, bool, str | None, float]:
        if not self.config.enable_brain_gate:
            dec = GateDecision(
                audience_mode="private_1on1",
                present_entities=(),
                allow_private=True,
                query_rewrites=(),
                budget_mode="recall",
            )
            return (
                GateValidationResult(
                    decision=dec,
                    raw_json_valid=True,
                    schema_compliant=True,
                    fail_closed_triggered=False,
                    raw_allow_private=True,
                ),
                False,
                None,
                0.0,
            )

        if self.brain_client is None:
            fc = fail_closed_gate_decision()
            return (
                GateValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    raw_allow_private=None,
                    errors=("brain_client_unavailable",),
                ),
                True,
                "brain_client_unavailable",
                0.0,
            )

        sys_prompt = get_gate_system_prompt(self.config.brain_prompt_version)
        user_prompt = build_gate_user_prompt(user_text, recent_turns)
        rf = build_gate_response_format() if self.config.brain_constrained else None

        try:
            resp = self.brain_client.complete(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response_format=rf,
            )
        except Exception as exc:
            fc = fail_closed_gate_decision()
            return (
                GateValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    raw_allow_private=None,
                    errors=(f"brain_exception:{exc}",),
                ),
                True,
                f"brain_exception:{exc}",
                0.0,
            )

        latency_ms = float(resp.get("latency_ms") or 0.0)
        if resp.get("timed_out") or resp.get("error"):
            err = str(resp.get("error") or "timeout")
            fc = fail_closed_gate_decision()
            return (
                GateValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    raw_allow_private=None,
                    errors=(err,),
                ),
                True,
                err,
                latency_ms,
            )

        val = validate_gate_decision(resp.get("raw_text", ""))
        degraded = (not val.raw_json_valid) or (not val.schema_compliant)
        err_msg = ",".join(val.errors) if val.errors else None
        return val, degraded, err_msg, latency_ms

    def _budget_for_mode(self, budget_mode: str) -> tuple[int, int]:
        cfg = self.config
        if budget_mode == "chitchat":
            return min(cfg.chitchat_history_cap, cfg.history_cap), min(cfg.chitchat_top, cfg.top)
        if budget_mode == "action":
            return min(cfg.action_history_cap, cfg.history_cap), min(cfg.action_top, cfg.top)
        return cfg.history_cap, cfg.top

    def prepare_turn(
        self,
        user_text: str,
        recent_turns: Sequence[Mapping[str, str]] | None = None,
        sim_date: str | None = None,
        *,
        session: str | None = None,
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        use_tools: bool = True,
        extra_audience: AudienceContext | dict[str, Any] | str | None = None,
    ) -> PreparedTurn:
        """Stage 1: Gate -> Per-Session HardenedAudienceGuard -> Dynamic Budget -> MemoryV2+Semantic Pack."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")

        with self._lock:
            self._check_sqlite_thread_safety()
            self.memory.count = self._counter
            eff_session = (session or self.config.default_session or "default").strip() or "default"
            eff_system = system_prompt if system_prompt is not None else self.config.default_system_prompt
            eff_tools = (
                copy.deepcopy(tools)
                if tools is not None
                else (copy.deepcopy(self.config.tools_schema) if use_tools else None)
            )

            # 1) Gate call (fail-closed on offline/timeout/invalid JSON)
            gate_val, gate_degraded, gate_err, gate_latency_ms = self._run_gate(user_text, recent_turns)
            raw_decision = gate_val.decision

            # 2) Per-session sticky audience guard (Audit P0-3)
            sticky_res: StickyGateResult | None = None
            if self.config.enable_sticky_audience:
                guard = self.get_audience_guard(eff_session)
                sticky_res = guard.apply(gate_val, user_text)
                if not isinstance(guard, HardenedAudienceGuard):
                    host = self._fallback_privacy.setdefault(eff_session, PrivacyStateMachine())
                    sticky_res = host.combine(user_text, gate_val, sticky_res)
            else:
                # Disabling persistence still enforces current-turn host evidence.
                sticky_res = HardenedAudienceGuard().apply(gate_val, user_text)
            effective_decision = sticky_res.decision

            audience = effective_decision.to_audience_context()
            if not self.config.enable_brain_gate and extra_audience is None:
                audience = AudienceContext(allow_private=False, shared_with=())
            if extra_audience is not None:
                audience = _merge_strict_audience(audience, AudienceContext.coerce(extra_audience))

            # 3) Dynamic budget selection
            hist_cap, top_k = self._budget_for_mode(effective_decision.budget_mode)
            sem_fn = self._effective_retriever()
            extra_queries = [q for q in effective_decision.query_rewrites if q and q not in user_text]

            # 4) Pack with MemoryV2 (enforcing real token ceiling & audience pre-filtering)
            pack_res = self.memory.pack(
                session=eff_session,
                system=eff_system,
                query=user_text,
                audience_context=audience,
                tools=eff_tools,
                window=self.config.window,
                reply_reserve=self.config.reply_reserve,
                tool_reserve=self.config.tool_reserve if eff_tools else 0,
                history_cap=hist_cap,
                recent_max=self.config.recent_max,
                top=top_k,
                include_reply=self.config.include_reply_in_f1,
                follow_relations=self.config.follow_relations,
                single_bigram_fallback=self.config.single_bigram_fallback,
                block_tainted_turns=self.config.block_tainted_turns,
                semantic_fn=sem_fn,
                sim_date=sim_date,
            )

            hits = list(pack_res["hits"])
            recent_ids = list(pack_res["recent"])
            skipped = list(pack_res["skipped"])
            messages = list(pack_res["messages"])
            prompt_tokens = int(pack_res["tokens"])
            history_tokens = int(pack_res["history_tokens"])

            if extra_queries and hist_cap > 0 and len(hits) < top_k:
                candidate_extra: list[int] = []
                for rw in extra_queries:
                    rw_hits = self.memory.search(
                        rw,
                        audience_context=audience,
                        top=top_k,
                        follow_relations=self.config.follow_relations,
                        single_bigram_fallback=self.config.single_bigram_fallback,
                        block_tainted_turns=self.config.block_tainted_turns,
                        semantic_fn=sem_fn,
                    )
                    for tid in rw_hits:
                        if tid not in recent_ids and tid not in hits and tid not in candidate_extra:
                            candidate_extra.append(tid)

                if candidate_extra:
                    before_tokens = prompt_tokens - history_tokens
                    ceiling = int(pack_res["ceiling"])
                    base_sys_without_f1 = self._render_system_prefix(eff_system, sim_date)
                    for tid in candidate_extra:
                        if len(hits) >= top_k:
                            skipped.append(tid)
                            continue
                        trial_hits = sorted(set(hits + [tid]))
                        trial_f1 = self.memory.format_f1_block(
                            trial_hits,
                            audience_context=audience,
                            include_reply=self.config.include_reply_in_f1,
                            block_tainted_turns=self.config.block_tainted_turns,
                        )
                        trial_msgs = copy.deepcopy(messages)
                        trial_msgs[0]["content"] = (
                            base_sys_without_f1 + ("\n\n" + trial_f1 if trial_f1 else "")
                        )
                        trial_cost = _call_counter(self._counter, trial_msgs, tools=eff_tools)
                        if trial_cost <= min(ceiling, before_tokens + hist_cap):
                            hits = trial_hits
                            messages = trial_msgs
                            prompt_tokens = trial_cost
                            history_tokens = trial_cost - before_tokens
                        else:
                            skipped.append(tid)

            memory_block = self.memory.format_f1_block(
                hits,
                audience_context=audience,
                include_reply=self.config.include_reply_in_f1,
                block_tainted_turns=self.config.block_tainted_turns,
            )

            # 5) Turn-bound MemoryToolExecutor wrapped in non-bypassable proxy (Audit P1-3)
            injected_ids = set(recent_ids) | set(hits)
            raw_executor = MemoryToolExecutor(
                self.memory,
                audience_context=audience,
                injected_turn_ids=injected_ids,
                injected_tokens=history_tokens,
                max_search_calls=self.config.max_search_calls,
                evidence_token_cap=self.config.evidence_token_cap,
                counter=self._counter,
            )

            ceiling = int(pack_res["ceiling"])
            budget = BudgetLedger(
                window=self.config.window,
                reply_reserve=self.config.reply_reserve,
                tool_reserve=int(pack_res["tool_reserve"]),
                ceiling=ceiling,
                base_tokens=int(pack_res["base_tokens"]),
                prompt_tokens=prompt_tokens,
                history_tokens=history_tokens,
                remaining_prompt_tokens=ceiling - prompt_tokens,
                evidence_token_cap=self.config.evidence_token_cap,
                evidence_tokens_used=raw_executor.evidence_tokens,
                evidence_tokens_remaining=max(0, self.config.evidence_token_cap - raw_executor.evidence_tokens),
                search_calls_used=0,
                max_search_calls=self.config.max_search_calls,
                budget_mode=effective_decision.budget_mode,
            )

            turn_token = uuid.uuid4().hex
            state = _ActiveTurnState(
                turn_token=turn_token,
                session=eff_session,
                user_text=user_text,
                sim_date=sim_date,
                audience=audience,
                tool_executor=raw_executor,
                budget=budget,
                messages=copy.deepcopy(messages),
                tools_schema=eff_tools,
                released_by_signal=bool(sticky_res.released_by_signal) if sticky_res is not None else False,
                exposed_turn_ids=set(injected_ids),
            )
            self._active_turns[turn_token] = state
            # Prune old committed turn states while keeping all uncommitted turns intact
            if len(self._active_turns) > 64:
                for tok in list(self._active_turns.keys()):
                    if tok != turn_token and self._active_turns[tok].committed:
                        self._active_turns.pop(tok, None)

            proxy = BoundToolExecutorProxy(self, turn_token, raw_executor)
            return PreparedTurn(
                turn_token=turn_token,
                session=eff_session,
                user_text=user_text,
                sim_date=sim_date,
                audience_context=audience,
                gate_decision=effective_decision,
                raw_gate_decision=raw_decision,
                sticky_result=sticky_res,
                gate_degraded=gate_degraded,
                gate_error=gate_err,
                memory_block=memory_block,
                messages=messages,
                recent_turn_ids=recent_ids,
                hit_turn_ids=hits,
                skipped_turn_ids=sorted(set(skipped)),
                tool_executor=proxy,
                budget=budget,
                tools_schema=eff_tools,
                gate_latency_ms=gate_latency_ms,
            )

    def _render_system_prefix(self, system: str, sim_date: str | None) -> str:
        parts = [system]
        if sim_date:
            parts.append(f"当前日期：{sim_date}")
        parts.append(RULE)
        return "\n".join(parts)

    def _resolve_active_state(self, turn_token: str | None) -> _ActiveTurnState:
        """Strictly resolve an uncommitted turn state (Audit P0-1 & P0-3).

        - If `turn_token` is provided, it MUST exist and MUST NOT be already committed.
        - If `turn_token` is omitted, succeeds ONLY when there is exactly ONE uncommitted active turn;
          multiple concurrent uncommitted turns require an explicit `turn_token`.
        """
        if turn_token is not None:
            if turn_token not in self._active_turns:
                raise RuntimeError(f"Unknown or expired turn_token: {turn_token!r}")
            state = self._active_turns[turn_token]
            if state.committed:
                raise RuntimeError(f"Turn {turn_token!r} has already been committed.")
            return state

        uncommitted = [s for s in self._active_turns.values() if not s.committed]
        if len(uncommitted) == 1:
            return uncommitted[0]
        if len(uncommitted) == 0:
            raise RuntimeError("No active prepared turn found; call prepare_turn() first.")
        raise RuntimeError(
            f"Multiple ({len(uncommitted)}) concurrent uncommitted turns are active; "
            "explicit turn_token is required to prevent cross-session mix-up."
        )

    # ------------------------------------------------------------------
    # Stage 2: handle_tool_call (In-turn read-only memory tool proxy)
    # ------------------------------------------------------------------
    def handle_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        turn_token: str | None = None,
    ) -> dict[str, Any]:
        """Stage 2: Execute `memory_get` / `memory_search` under host audience & budget controls."""
        with self._lock:
            self._check_sqlite_thread_safety()
            self.memory.count = self._counter
            state = self._resolve_active_state(turn_token)
            res = state.tool_executor.execute(tool_name, arguments)

            state.budget.evidence_tokens_used = state.tool_executor.evidence_tokens
            state.budget.evidence_tokens_remaining = max(
                0, state.budget.evidence_token_cap - state.tool_executor.evidence_tokens
            )
            state.budget.search_calls_used = state.tool_executor.search_calls

            try:
                recount = self.memory.append_tool_result(
                    state.messages,
                    {"name": tool_name, "arguments": arguments if isinstance(arguments, dict) else {}},
                    res,
                    tools=state.tools_schema,
                    window=self.config.window,
                    reply_reserve=self.config.reply_reserve,
                    tool_reserve=state.budget.tool_reserve,
                )
                state.messages = recount["messages"]
                state.budget.prompt_tokens = int(recount["tokens"])
                state.budget.remaining_prompt_tokens = int(recount["remaining"])
            except ValueError:
                denied = {
                    "status": "denied",
                    "items": [],
                    "note": "本轮上下文窗口剩余预算不足，已拦截追加工具结果。",
                }
                state.tool_trace.append(
                    _compact_tool_trace_entry(tool_name, arguments if isinstance(arguments, Mapping) else {}, denied)
                )
                return denied

            items = res.get("items") or []
            for it in items:
                if isinstance(it, Mapping) and not isinstance(it.get("id"), bool) and isinstance(it.get("id"), int):
                    state.exposed_turn_ids.add(int(it["id"]))
            if (
                tool_name == "memory_get"
                and isinstance(arguments, Mapping)
                and isinstance(arguments.get("key"), str)
                and res.get("status") in ("ok", "conflict")
            ):
                clean_key = arguments["key"].strip()
                if clean_key:
                    state.exposed_pref_keys.add(clean_key)

            state.tool_trace.append(
                _compact_tool_trace_entry(tool_name, arguments if isinstance(arguments, Mapping) else {}, res)
            )
            return res

    # ------------------------------------------------------------------
    # Stage 3: commit_turn & standalone ingest_turn (Single Atomic Tx)
    # ------------------------------------------------------------------
    def _select_organize_candidates(
        self,
        user_text: str,
        *,
        audience: AudienceContext | None = None,
        current_sim_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve Top-K (<= 3) candidate prior turns respecting audience isolation.

        When a turn occurs under a restricted audience (`allow_private=False`, third party present),
        only audience-visible candidates are exposed to background organization so public/cover
        utterances in front of third parties can NEVER retire or mutate hidden private memories.
        """
        k = max(0, min(3, int(self.config.organize_candidate_top_k)))
        if k == 0:
            return []
        eff_aud = audience if audience is not None else AudienceContext(allow_private=True, shared_with=())
        sem_fn = self._effective_retriever()
        hit_ids = self.memory.search(
            user_text,
            audience_context=eff_aud,
            top=k,
            follow_relations=True,
            single_bigram_fallback=True,
            block_tainted_turns=(not eff_aud.allow_private),
            semantic_fn=sem_fn,
        )
        valid_sim = (
            current_sim_date.strip()
            if isinstance(current_sim_date, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", current_sim_date.strip())
            else None
        )
        candidates: list[dict[str, Any]] = []
        for tid in hit_ids[:k]:
            t = self.memory.get(tid)
            cand_date = t["event_time"]
            if not cand_date:
                seen_day = t["seen"][:10]
                if valid_sim is not None and seen_day > valid_sim:
                    cand_date = valid_sim
                else:
                    cand_date = seen_day
            candidates.append(
                {
                    "turn_id": int(t["id"]),
                    "date": cand_date,
                    "user_text": t["user"],
                }
            )
        return candidates

    def _run_organize(
        self,
        *,
        sim_date: str,
        user_text: str,
        candidates: Sequence[Mapping[str, Any]],
    ) -> tuple[OrganizeValidationResult, bool, str | None, float]:
        cand_map = {int(c["turn_id"]): str(c["user_text"]) for c in candidates}

        if not self.config.enable_brain_organize:
            dec = OrganizeDecision(
                privacy_scope="public",
                private_entities=(),
                event_time=None,
                relations=(),
                kv_updates=(),
            )
            return (
                OrganizeValidationResult(
                    decision=dec,
                    raw_json_valid=True,
                    schema_compliant=True,
                    fail_closed_triggered=False,
                ),
                False,
                None,
                0.0,
            )

        if self.brain_client is None:
            fc = fail_closed_organize_decision()
            return (
                OrganizeValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    errors=("brain_client_unavailable",),
                ),
                True,
                "brain_client_unavailable",
                0.0,
            )

        sys_prompt = get_organize_system_prompt(
            self.config.brain_prompt_version,
            include_weekday=self.config.include_weekday,
        )
        user_prompt = build_organize_user_prompt(
            sim_date,
            user_text,
            candidates,
            include_weekday=self.config.include_weekday,
        )
        if self.config.include_14day_calendar_hint and has_date_expression_cue(user_text):
            try:
                user_prompt = user_prompt + "\n" + build_14day_calendar_hint(sim_date)
            except ValueError:
                pass

        rf = (
            build_organize_response_format(
                candidate_turn_ids=list(cand_map.keys()),
                constrain_candidate_ids=bool(cand_map),
            )
            if self.config.brain_constrained
            else None
        )

        try:
            resp = self.brain_client.complete(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response_format=rf,
            )
        except Exception as exc:
            fc = fail_closed_organize_decision()
            return (
                OrganizeValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    errors=(f"brain_exception:{exc}",),
                ),
                True,
                f"brain_exception:{exc}",
                0.0,
            )

        latency_ms = float(resp.get("latency_ms") or 0.0)
        if resp.get("timed_out") or resp.get("error"):
            err = str(resp.get("error") or "timeout")
            fc = fail_closed_organize_decision()
            return (
                OrganizeValidationResult(
                    decision=fc,
                    raw_json_valid=False,
                    schema_compliant=False,
                    fail_closed_triggered=True,
                    errors=(err,),
                ),
                True,
                err,
                latency_ms,
            )

        val = validate_organize_decision(resp.get("raw_text", ""), candidate_turns=cand_map)
        # Audit P0-4: non-strict JSON (fenced/extra text) or top-level structural errors MUST fail-closed completely
        if _is_hard_organize_failure(val):
            fc_val = OrganizeValidationResult(
                decision=fail_closed_organize_decision(),
                raw_json_valid=False,
                schema_compliant=False,
                fail_closed_triggered=True,
                errors=val.errors,
                rejected_relations=val.rejected_relations,
                rejected_kv_updates=val.rejected_kv_updates,
                thinking_text=val.thinking_text,
            )
            return fc_val, True, ",".join(val.errors) or "non_strict_organize_output", latency_ms

        degraded = not val.schema_compliant
        err_msg = ",".join(val.errors) if val.errors else None
        return val, degraded, err_msg, latency_ms

    def _prevalidate_relations_against_db(
        self, decision: OrganizeDecision
    ) -> tuple[list[tuple[int, RelationEdge]], list[dict[str, Any]]]:
        ready: list[tuple[int, RelationEdge]] = []
        skipped: list[dict[str, Any]] = []
        for rel in decision.relations:
            real_tid = rel.target_turn_id
            try:
                target_turn = self.memory.get(real_tid)
            except KeyError:
                skipped.append({"error": f"missing_target_turn:{real_tid}", **rel.to_dict()})
                continue
            if rel.rel_type == "redact":
                if not is_unique_exact_quote(target_turn["user"], rel.exact_quote or ""):
                    skipped.append({"error": "invalid_quote_against_db", **rel.to_dict()})
                    continue
                assert rel.exact_quote is not None
                start_idx = target_turn["user"].find(rel.exact_quote)
                end_idx = start_idx + len(rel.exact_quote)
                existing_rels = self.memory.get_relations(real_tid)
                overlap = any(
                    r["src_turn"] == real_tid
                    and r["rel_type"] == "redact"
                    and r["start"] is not None
                    and r["end"] is not None
                    and start_idx < int(r["end"])
                    and end_idx > int(r["start"])
                    for r in existing_rels
                )
                if overlap:
                    skipped.append({"error": "overlapping_redact_in_db", **rel.to_dict()})
                    continue
            ready.append((real_tid, rel))
        return ready, skipped

    def _apply_write_guardrails(
        self,
        decision: OrganizeDecision,
        *,
        user_text: str,
        released_by_signal: bool,
    ) -> tuple[
        OrganizeDecision,
        ReadonlyTurnAnalysis,
        list[dict[str, Any]],
        list[dict[str, Any]],
        bool,
    ]:
        """Host deterministic write guardrails (v1.1).

        Protects against:
        1) Pure query / pure departure transition turns writing destructive `retire` or
           redundant `conflict`/`continuation`/`redact` edges, bogus `kv_updates`, or
           spurious `event_time`.
        2) Audience-release / departure-confused `retire` edges when no factual refutation exists.
        Never blocks genuine factual corrections, reschedules, conflicts, or preference updates.
        """
        analysis = analyze_readonly_organize_turn(user_text)
        if not self.config.enable_write_guardrails:
            return decision, analysis, [], [], False

        blocked_rels: list[dict[str, Any]] = []
        blocked_kvs: list[dict[str, Any]] = []
        suppressed_date = False

        if analysis.is_readonly:
            for rel in decision.relations:
                blocked_rels.append(
                    {
                        "raw": rel.to_dict(),
                        "reason": f"readonly_guardrail_blocked_{rel.rel_type}:{analysis.reason}",
                    }
                )
            for kv in decision.kv_updates:
                blocked_kvs.append(
                    {
                        "raw": kv.to_dict(),
                        "reason": f"readonly_guardrail_blocked_kv:{analysis.reason}",
                    }
                )
            new_event_time = decision.event_time
            if new_event_time is not None:
                new_event_time = None
                suppressed_date = True
            clean_dec = OrganizeDecision(
                privacy_scope=decision.privacy_scope,
                private_entities=decision.private_entities,
                event_time=new_event_time,
                relations=(),
                kv_updates=(),
            )
            return clean_dec, analysis, blocked_rels, blocked_kvs, suppressed_date

        # Non-readonly turn: guard against audience-transition confused `retire` without factual refutation,
        # and tighten over-redacted time-of-day suffix when user explicitly changes ONLY the date.
        kept_rels: list[RelationEdge] = []
        changed_rels = False
        has_refutation = _has_explicit_factual_refutation(user_text)
        for rel in decision.relations:
            if rel.rel_type == "retire" and not has_refutation:
                if _is_audience_context_retire_note(rel.note):
                    blocked_rels.append(
                        {
                            "raw": rel.to_dict(),
                            "reason": "guardrail_blocked_audience_context_retire",
                        }
                    )
                    changed_rels = True
                    continue
                if released_by_signal:
                    blocked_rels.append(
                        {
                            "raw": rel.to_dict(),
                            "reason": "guardrail_blocked_release_turn_retire_without_refutation",
                        }
                    )
                    changed_rels = True
                    continue
            if rel.rel_type == "redact" and rel.exact_quote:
                try:
                    target_text = self.memory.get(rel.target_turn_id)["user"]
                except KeyError:
                    target_text = ""
                if target_text:
                    trimmed_quote = _trim_preserved_time_from_redact_quote(
                        user_text, target_text, rel.exact_quote
                    )
                    if trimmed_quote != rel.exact_quote:
                        rel = RelationEdge(
                            target_turn_id=rel.target_turn_id,
                            rel_type=rel.rel_type,
                            exact_quote=trimmed_quote,
                            note=rel.note,
                        )
                        changed_rels = True
            kept_rels.append(rel)

        if changed_rels:
            decision = OrganizeDecision(
                privacy_scope=decision.privacy_scope,
                private_entities=decision.private_entities,
                event_time=decision.event_time,
                relations=tuple(kept_rels),
                kv_updates=decision.kv_updates,
            )
        return decision, analysis, blocked_rels, blocked_kvs, suppressed_date

    def _persist_single_transaction(
        self,
        *,
        session: str,
        user_text: str,
        assistant_reply: str,
        sim_date: str | None,
        decision: OrganizeDecision,
        tool_trace: list[dict[str, Any]],
        taint_ids: list[int],
        taint_prefs: list[str],
        ready_relations: Sequence[tuple[int, RelationEdge]],
        write_audience: AudienceContext,
    ) -> tuple[int, list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
        """Write turn + dual FTS5 + relations + audience-safe idempotent kv_prefs in ONE atomic SQLite tx."""
        norm_entities = _norm_entities(decision.private_entities)
        seen_iso = _anchor_seen_iso(sim_date)
        applied_relations: list[dict[str, Any]] = []
        applied_kv_keys: list[str] = []
        blocked_kv_updates: list[dict[str, Any]] = []
        idempotent_kv_blocks: list[dict[str, Any]] = []

        with self.memory.db:
            eff_scope, eff_entities = self.memory._compute_inherited_taint(
                decision.privacy_scope, norm_entities, taint_ids, taint_prefs
            )
            cur = self.memory.db.execute(
                """
                INSERT INTO turns(
                  session, seen, event_time, user, reply, tool_trace,
                  privacy_scope, private_entities, taint_ids,
                  effective_reply_scope, effective_reply_entities
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session,
                    seen_iso,
                    decision.event_time,
                    user_text,
                    assistant_reply,
                    json.dumps(tool_trace, ensure_ascii=False),
                    decision.privacy_scope,
                    json.dumps(norm_entities, ensure_ascii=False),
                    json.dumps(taint_ids, ensure_ascii=False),
                    eff_scope,
                    json.dumps(eff_entities, ensure_ascii=False),
                ),
            )
            turn_id = int(cur.lastrowid)
            if any(tid >= turn_id for tid in taint_ids):
                raise ValueError("taint_ids must reference earlier turns")

            self.memory.db.execute(
                "INSERT INTO idx_user(rowid, words) VALUES(?, ?)",
                (turn_id, " ".join(terms(user_text))),
            )
            self.memory.db.execute(
                "INSERT INTO idx_reply(rowid, words) VALUES(?, ?)",
                (turn_id, " ".join(terms(assistant_reply))),
            )

            for real_tid, rel in ready_relations:
                rel_id = self.memory._insert_relation_in_tx(
                    real_tid,
                    turn_id,
                    rel.rel_type,
                    quote=rel.exact_quote,
                    note=rel.note,
                )
                applied_relations.append(
                    {"rel_id": rel_id, "real_target_turn_id": real_tid, **rel.to_dict()}
                )

            for kv in decision.kv_updates:
                clean_key = kv.key.strip()
                existing_kv = self.memory.db.execute(
                    "SELECT value, source_turn_id, status, privacy_scope, private_entities "
                    "FROM kv_prefs WHERE key=?",
                    (clean_key,),
                ).fetchone()

                inherited_scope = (
                    "private"
                    if ("private" in (kv.privacy_scope, decision.privacy_scope, eff_scope))
                    else "public"
                )
                inherited_entities = sorted(set(norm_entities) | set(eff_entities))

                if existing_kv is not None:
                    ex_scope = existing_kv["privacy_scope"]
                    ex_ents = json.loads(existing_kv["private_entities"])
                    # Hardened P0-2: restricted-audience turn MUST NOT overwrite/retire an invisible private KV
                    if not write_audience.allows(ex_scope, ex_ents):
                        blocked_kv_updates.append(
                            {"raw": kv.to_dict(), "reason": "restricted_audience_cannot_overwrite_private_kv"}
                        )
                        continue

                    # v1.1 KV provenance idempotency guardrail: do NOT overwrite source_turn_id when
                    # normalized value & status are unchanged and original source turn is still active.
                    ex_src_id = int(existing_kv["source_turn_id"])
                    if (
                        self.config.enable_write_guardrails
                        and existing_kv["status"] == kv.status
                        and _norm_kv_value(existing_kv["value"]) == _norm_kv_value(kv.value)
                        and not self.memory._is_turn_retired(ex_src_id)
                    ):
                        merged_scope = "private" if "private" in (ex_scope, inherited_scope) else "public"
                        merged_ents = sorted(set(ex_ents) | set(inherited_entities))
                        if merged_scope != ex_scope or merged_ents != sorted(set(ex_ents)):
                            self.memory.db.execute(
                                "UPDATE kv_prefs SET privacy_scope=?, private_entities=? WHERE key=?",
                                (merged_scope, json.dumps(merged_ents, ensure_ascii=False), clean_key),
                            )
                        rec = {
                            "raw": kv.to_dict(),
                            "reason": "idempotent_kv_unchanged_preserve_provenance",
                            "preserved_source_turn_id": ex_src_id,
                        }
                        blocked_kv_updates.append(rec)
                        idempotent_kv_blocks.append(rec)
                        continue

                self.memory.db.execute(
                    """
                    INSERT INTO kv_prefs(
                      key, value, source_turn_id, status, privacy_scope, private_entities, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                      value=excluded.value,
                      source_turn_id=excluded.source_turn_id,
                      status=excluded.status,
                      privacy_scope=excluded.privacy_scope,
                      private_entities=excluded.private_entities,
                      updated_at=excluded.updated_at
                    """,
                    (
                        clean_key,
                        kv.value,
                        turn_id,
                        kv.status,
                        inherited_scope,
                        json.dumps(inherited_entities, ensure_ascii=False),
                        seen_iso,
                    ),
                )
                applied_kv_keys.append(clean_key)

        return turn_id, applied_relations, applied_kv_keys, blocked_kv_updates, idempotent_kv_blocks

    def _execute_commit_pipeline(
        self,
        *,
        state: _ActiveTurnState | None,
        eff_session: str,
        user_text: str,
        assistant_reply: str,
        sim_date: str,
        tool_trace: Sequence[Mapping[str, Any]] | None,
        taint_ids: Iterable[int],
        taint_prefs: Iterable[str],
        candidates_override: Sequence[Mapping[str, Any]] | None,
    ) -> CommitAudit:
        merged_taint_ids: set[int] = set()
        merged_taint_prefs: set[str] = set()
        if state is not None:
            merged_taint_ids.update(state.exposed_turn_ids)
            merged_taint_prefs.update(state.exposed_pref_keys)
        for tid in taint_ids:
            if not isinstance(tid, bool) and isinstance(tid, int) and tid > 0:
                merged_taint_ids.add(tid)
        for pk in taint_prefs:
            if isinstance(pk, str) and pk.strip():
                merged_taint_prefs.add(pk.strip())

        valid_taint_ids: list[int] = []
        for tid in sorted(merged_taint_ids):
            try:
                self.memory.get(tid)
                valid_taint_ids.append(tid)
            except KeyError:
                pass
        valid_taint_prefs: list[str] = [
            pk for pk in sorted(merged_taint_prefs) if self.memory.get_pref_raw(pk) is not None
        ]

        # Strict metadata-only trace (Audit P1-3)
        if tool_trace is not None:
            eff_trace = _sanitize_external_tool_trace(tool_trace)
        elif state is not None and state.tool_trace:
            eff_trace = list(state.tool_trace)
        else:
            eff_trace = []

        cand_audience = state.audience if state is not None else AudienceContext(allow_private=True, shared_with=())
        if candidates_override is not None:
            raw_cands = list(candidates_override)[: max(0, min(3, int(self.config.organize_candidate_top_k)))]
            if not cand_audience.allow_private:
                # Hardened P0-2: never let candidates_override bypass restricted-audience visibility
                candidates = []
                for c in raw_cands:
                    try:
                        tid = int(c["turn_id"])
                        if self.memory.is_turn_visible(tid, cand_audience, block_tainted_turns=True):
                            candidates.append(c)
                    except (KeyError, TypeError, ValueError):
                        continue
            else:
                candidates = raw_cands
        else:
            candidates = self._select_organize_candidates(
                user_text, audience=cand_audience, current_sim_date=sim_date
            )

        org_val, org_degraded, org_err, org_latency_ms = self._run_organize(
            sim_date=sim_date,
            user_text=user_text,
            candidates=candidates,
        )

        raw_model_time = org_val.decision.event_time
        if self.config.enable_deterministic_date:
            guardrail: DateGuardrailOutcome = apply_deterministic_date_guardrail(
                org_val,
                user_text=user_text,
                sim_date=sim_date,
            )
            final_val = guardrail.validation
            date_source = guardrail.date_source
            date_overridden = guardrail.overridden
            date_reason = guardrail.reason
        else:
            final_val = org_val
            date_source = "model" if raw_model_time is not None else "null"
            date_overridden = False
            date_reason = "deterministic_date_disabled"

        decision = final_val.decision if not _is_hard_organize_failure(final_val) else fail_closed_organize_decision()

        # v1.1 Host deterministic write guardrails (read-only query/departure + anti-audience-retire)
        (
            decision,
            readonly_analysis,
            guardrail_blocked_rels,
            guardrail_readonly_kv_blocks,
            suppressed_date,
        ) = self._apply_write_guardrails(
            decision,
            user_text=user_text,
            released_by_signal=bool(state.released_by_signal) if state is not None else False,
        )
        if suppressed_date:
            date_source = "null"
            date_overridden = True
            date_reason = f"readonly_guardrail_suppressed:{readonly_analysis.reason}"

        ready_relations, skipped_relations = self._prevalidate_relations_against_db(decision)

        # Single atomic SQLite transaction (Audit P1-1 & final P0-2 KV overwrite protection & v1.1 KV idempotency)
        (
            turn_id,
            applied_relations,
            applied_kv_keys,
            blocked_kv_updates,
            idempotent_kv_blocks,
        ) = self._persist_single_transaction(
            session=eff_session,
            user_text=user_text,
            assistant_reply=assistant_reply,
            sim_date=sim_date,
            decision=decision,
            tool_trace=eff_trace,
            taint_ids=valid_taint_ids,
            taint_prefs=valid_taint_prefs,
            ready_relations=ready_relations,
            write_audience=cand_audience,
        )

        # Consume active turn token immediately upon DB commit (prevents duplicate commit if indexing fails)
        if state is not None:
            state.committed = True

        saved = self.memory.get(turn_id)
        index_error: str | None = None
        sem = self._effective_retriever()
        if sem is not None:
            has_priv_taint = bool(saved["taint_ids"]) and (
                saved["effective_reply_scope"] == "private" or bool(saved["effective_reply_entities"])
            )
            try:
                sem.index_turn(turn_id, user_text, is_tainted=has_priv_taint)
            except Exception as exc:
                index_error = str(exc)

        all_guardrail_kv_blocks = guardrail_readonly_kv_blocks + idempotent_kv_blocks
        return CommitAudit(
            turn_id=turn_id,
            session=eff_session,
            sim_date=sim_date,
            verbatim_preserved=(saved["user"] == user_text),
            organize_degraded=org_degraded,
            organize_error=org_err,
            raw_model_event_time=raw_model_time,
            final_event_time=saved["event_time"],
            date_source=date_source,
            date_overridden=date_overridden,
            date_reason=date_reason,
            privacy_scope=saved["privacy_scope"],
            private_entities=list(saved["private_entities"]),
            taint_ids=list(saved["taint_ids"]),
            taint_prefs=valid_taint_prefs,
            candidate_turn_ids=[int(c["turn_id"]) for c in candidates],
            applied_relations=applied_relations,
            skipped_relations=skipped_relations,
            rejected_relations=list(final_val.rejected_relations) + guardrail_blocked_rels,
            applied_kv_keys=applied_kv_keys,
            rejected_kv_updates=list(final_val.rejected_kv_updates) + guardrail_readonly_kv_blocks + blocked_kv_updates,
            tool_trace_count=len(eff_trace),
            organize_latency_ms=org_latency_ms,
            index_error=index_error,
            guardrail_readonly_reason=readonly_analysis.reason if readonly_analysis.is_readonly else None,
            guardrail_blocked_relations=guardrail_blocked_rels,
            guardrail_blocked_kv_updates=all_guardrail_kv_blocks,
        )

    def commit_turn(
        self,
        user_text: str,
        assistant_reply: str,
        sim_date: str,
        tool_trace: list[dict[str, Any]] | None = None,
        *,
        session: str | None = None,
        turn_token: str | None = None,
        taint_ids: Iterable[int] = (),
        taint_prefs: Iterable[str] = (),
        candidates_override: Sequence[Mapping[str, Any]] | None = None,
    ) -> CommitAudit:
        """Stage 3: Strictly commit an active prepared turn in one atomic transaction (Audit P0-1)."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")
        if not isinstance(assistant_reply, str):
            raise ValueError("assistant_reply must be a string")

        with self._lock:
            self._check_sqlite_thread_safety()
            state = self._resolve_active_state(turn_token)
            if state.user_text != user_text:
                raise ValueError("commit_turn user_text does not match the prepared turn")
            if session is not None and session.strip() and session.strip() != state.session:
                raise ValueError(
                    f"commit_turn session ({session!r}) does not match prepared session ({state.session!r})"
                )
            if state.sim_date is not None and state.sim_date != sim_date:
                raise ValueError(
                    f"commit_turn sim_date ({sim_date!r}) does not match prepared sim_date ({state.sim_date!r})"
                )
            return self._execute_commit_pipeline(
                state=state,
                eff_session=state.session,
                user_text=user_text,
                assistant_reply=assistant_reply,
                sim_date=sim_date,
                tool_trace=tool_trace,
                taint_ids=taint_ids,
                taint_prefs=taint_prefs,
                candidates_override=candidates_override,
            )

    def ingest_turn(
        self,
        user_text: str,
        assistant_reply: str,
        sim_date: str,
        *,
        session: str | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        taint_ids: Iterable[int] = (),
        taint_prefs: Iterable[str] = (),
        candidates_override: Sequence[Mapping[str, Any]] | None = None,
    ) -> CommitAudit:
        """Standalone ingestion API (for offline history import without a prior `prepare_turn`)."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")
        if not isinstance(assistant_reply, str):
            raise ValueError("assistant_reply must be a string")
        with self._lock:
            self._check_sqlite_thread_safety()
            eff_session = (session or self.config.default_session or "default").strip() or "default"
            return self._execute_commit_pipeline(
                state=None,
                eff_session=eff_session,
                user_text=user_text,
                assistant_reply=assistant_reply,
                sim_date=sim_date,
                tool_trace=tool_trace,
                taint_ids=taint_ids,
                taint_prefs=taint_prefs,
                candidates_override=candidates_override,
            )

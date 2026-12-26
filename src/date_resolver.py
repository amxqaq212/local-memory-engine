"""Deterministic Chinese Relative/Absolute Date Resolver & Guardrail for Memory Brain v1.0.

Purpose:
- Eliminates Qwen3.5-4B (think=off) arithmetic drift (+1 day on cross-weekday calculations)
  WITHOUT any crude global `-1` offset and WITHOUT overriding the model's semantic veto
  on jokes, sarcasm, or hypothetical statements.
- Strictly uses `sim_date` (YYYY-MM-DD) as the sole anchor; NEVER reads machine wall-clock
  date (`datetime.now()` / `date.today()`).
- Follows Chinese ISO natural week convention (Monday=0 .. Sunday=6):
  * `这周X` / `本周X` -> Monday of `sim_date`'s week + weekday(X)
  * `下周X` / `下星期X` / `下礼拜X` -> Monday of `sim_date`'s week + 7 + weekday(X)
  * `下下周X` -> Monday + 14 + weekday(X)
  * `上周X` / `上星期X` / `上礼拜X` -> Monday - 7 + weekday(X)
  * `上上周X` -> Monday - 14 + weekday(X)
  * Bare `周X` / `星期X` / `礼拜X`:
    - Default (future/scheduling): this week if `target_wd >= sim_wd`, else next week
    - Explicit past-tense context (without reschedule verbs): this week if `target_wd <= sim_wd`, else last week
- Handles leap years, cross-month, cross-year, invalid calendar dates (e.g. `2026年2月29日`),
  lunar calendar exclusion (`农历/阴历`), multi-date reschedule priority (`原定X改到Y`),
  and ambiguity detection (`ambiguous`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal, Sequence

from memory_brain_schema import (
    OrganizeDecision,
    OrganizeValidationResult,
    RelationEdge,
)

DateResolutionStatus = Literal["resolved", "none", "ambiguous", "invalid"]
DateSource = Literal["deterministic", "model", "null"]

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CN_WEEKDAY_SHORT = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
_CN_WEEKDAY_MAP = {
    "一": 0,
    "1": 0,
    "二": 1,
    "2": 1,
    "三": 2,
    "3": 2,
    "四": 3,
    "4": 3,
    "五": 4,
    "5": 4,
    "六": 5,
    "6": 5,
    "日": 6,
    "天": 6,
    "七": 6,
    "7": 6,
}

_CN_DIGIT_MAP = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# Relative day tokens (ordered longest first)
_REL_DAY_PATTERNS: tuple[tuple[str, int], ...] = (
    ("大后天", 3),
    ("大前天", -3),
    ("后天", 2),
    ("后日", 2),
    ("后晚", 2),
    ("明天", 1),
    ("明日", 1),
    ("明早", 1),
    ("明晚", 1),
    ("明晨", 1),
    ("明儿", 1),
    ("今天", 0),
    ("今日", 0),
    ("今早", 0),
    ("今晚", 0),
    ("今晨", 0),
    ("今儿", 0),
    ("昨天", -1),
    ("昨日", -1),
    ("昨晚", -1),
    ("昨儿", -1),
    ("前天", -2),
    ("前日", -2),
    ("前晚", -2),
)

_REL_DAY_RE = re.compile(
    r"(?<![以目从自之每])("
    + "|".join(re.escape(tok) for tok, _ in _REL_DAY_PATTERNS)
    + r")(?!气|性|辈|人|朝|代|进|退|步|往|来|面|边|头|方|期)"
)
_REL_DAY_OFFSET = dict(_REL_DAY_PATTERNS)

# Relative & bare weekday regex
_WEEKDAY_RE = re.compile(
    r"(?P<prefix>下下(?:个)?|上上(?:个)?|下(?:个)?|上(?:个)?|这(?:个)?|本(?:个)?)?"
    r"(?:周|星期|礼拜)(?P<wd>[一二三四五六日天七1-7])"
)

# Absolute date patterns
_ISO_OR_SLASH_RE = re.compile(
    r"(?<![0-9A-Za-z])(?P<y>\d{4})[-/](?P<m>\d{1,2})[-/](?P<d>\d{1,2})(?![0-9A-Za-z])"
)
_CN_NUM_TOKEN = r"(?:\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])"
_CN_YEAR_TOKEN = r"(?:\d{4}|[零〇一二三四五六七八九]{4})"

_FULL_CN_DATE_RE = re.compile(
    rf"(?P<y>{_CN_YEAR_TOKEN})\s*年\s*(?P<m>{_CN_NUM_TOKEN})\s*月\s*(?P<d>{_CN_NUM_TOKEN})\s*[日号]"
)
_REL_YEAR_MD_RE = re.compile(
    rf"(?P<yrel>今年|明年|后年|去年|前年)的?\s*(?P<m>{_CN_NUM_TOKEN})\s*月\s*(?P<d>{_CN_NUM_TOKEN})\s*[日号]"
)
_BARE_MD_RE = re.compile(
    rf"(?<![0-9零〇一二三四五六七八九年每第])(?P<m>{_CN_NUM_TOKEN})\s*月\s*(?P<d>{_CN_NUM_TOKEN})\s*[日号]"
)

# Exclusions & contextual role cues
_LUNAR_PREFIX_RE = re.compile(r"(?:农历|阴历|旧历)\s*$")
_RECURRING_PREFIX_RE = re.compile(r"(?:每|逢|每逢|各个)\s*$")

_TARGET_PREFIX_RE = re.compile(
    r"(?:改到|改在|改为|改成|改签(?:到|至|成)?|换到|换成|推迟到|延期到|延后到|延到|"
    r"提前到|挪到|调到|调整到|顺延到|定在|定为|约在|安排在|延迟到|推到|移到)(?:了)?\s*$"
)
_OLD_PREFIX_RE = re.compile(
    r"(?:原定|原本|本来|原来|先前|原先|之前|旧的|取消|取消掉|放弃|把|从|把原定|由)\s*$"
)
_OLD_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:上午|下午|晚上|中午|早上|傍晚|凌晨)?(?:\d{1,2}点半?|[一二两三四五六七八九十]+点半?)?)?"
    r"(?:的[^，。！？；,\n]{0,8})?"
    r"(?:取消|不行|去不了|不了|改到|改成|改签|改在|改为|换成|推迟|延期|提前|挪到|延后|调到)"
)

_PAST_CONTEXT_RE = re.compile(
    r"(?:上周|上个月|去年|以前|之前|那时|当时|记得|刚去|"
    r"(?:去|看|办|开|考|打|买|见|吃|聊|说|做|约)[了过]|做完|完事)"
)
_HISTORICAL_PAST_RE = re.compile(
    r"(?:去年|今年初|年初|以前|之前|那时|当时|那年|回忆|早就)"
)
_FUTURE_OR_SCHEDULE_RE = re.compile(
    r"(?:改到|改在|改为|改成|改签|换成|推迟|延期|提前|挪到|调到|定在|约在|安排在|"
    r"打算|准备|计划|将要|要去|要开|要办|要交|约了|预约)"
)

# Used to verify whether a validated `redact` quote is time/date-related
# Carefully excludes non-time quantifiers like "一点糖" / "一点水" / "一点点".
_DATE_OR_TIME_QUOTE_RE = re.compile(
    r"(?:周[一二三四五六日天末]|星期[一二三四五六日天]|礼拜[一二三四五六日天]|"
    r"今天|明天|后天|大后天|昨天|前天|明早|明晚|今晚|昨晚|"
    r"\d{4}[-/年]\d{1,2}|\d{1,2}月\d{1,2}[日号]|"
    r"[一二三四五六七八九十]+月[一二三四五六七八九十]+[日号]|"
    r"上午|下午|晚上|中午|早上|凌晨|傍晚|"
    r"\d{1,2}点(?:半|整|钟|\d{1,2}分)?|"
    r"(?:(?:上午|下午|晚上|中午|早上|凌晨|傍晚)\s*[一二两三四五六七八九十]+点)|"
    r"(?:[一二两三四五六七八九十]+点(?:半|整|钟|[一二三四五六七八九十]+分))|"
    r"(?:[二两三四五六七八九十]|十[一二])点(?![点儿东西意思事]))"
)
_COORD_CONJ_RE = re.compile(r"^\s*(?:或者|还是|以及|或|和|跟|与|、|/|到|至|~|-)\s*$")

# Broad lexical cue for any calendar/date mention (including holidays/fuzzy dates like "国庆/月底/周末").
# If a sentence has NO date cue at all, any model-emitted ISO event_time is guaranteed hallucination.
_ANY_DATE_CUE_RE = re.compile(
    r"(?:"
    r"\d{4}[-/年]\d{1,2}|\d{1,2}月|[一二三四五六七八九十]+月|"
    r"\d{1,2}[日号]|初[一二三四五六七八九十]|"
    r"周[一二三四五六日天末]|星期[一二三四五六日天]|礼拜[一二三四五六日天]|"
    r"今天|今日|今早|今晚|今晨|今儿|明天|明日|明早|明晚|明晨|明儿|"
    r"后天|后日|后晚|大后天|昨天|昨日|昨晚|昨儿|前天|前日|前晚|大前天|"
    r"今年|明年|后年|去年|前年|本月|下个月|下月|上个月|上月|月底|月初|年中|年底|年末|年初|"
    r"元旦|春节|除夕|元宵|清明|五一|劳动节|端午|中秋|国庆|圣诞|情人节|七夕|重阳|冬至|立春|立冬"
    r")"
)


def has_date_expression_cue(text: str) -> bool:
    """Return True iff `text` contains any calendar/date/holiday lexical cue."""
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(_ANY_DATE_CUE_RE.search(text))


@dataclass(frozen=True)
class DateCandidate:
    start: int
    end: int
    raw_text: str
    kind: str
    resolved_date: str | None
    is_invalid: bool
    role: Literal["target", "old", "neutral"]


@dataclass(frozen=True)
class DateResolution:
    status: DateResolutionStatus
    resolved_date: str | None
    candidates: tuple[DateCandidate, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class DateGuardrailOutcome:
    validation: OrganizeValidationResult
    raw_model_event_time: str | None
    final_event_time: str | None
    date_source: DateSource
    resolution: DateResolution
    overridden: bool
    reason: str


def parse_iso_date(value: str) -> date:
    """Strictly parse `YYYY-MM-DD` into a `datetime.date`, raising ValueError on invalid input."""
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value.strip()):
        raise ValueError(f"invalid ISO date: {value!r}")
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def _parse_cn_int(token: str) -> int | None:
    s = token.strip()
    if s.isdigit():
        return int(s)
    if len(s) == 4 and all(ch in _CN_DIGIT_MAP for ch in s):
        val = 0
        for ch in s:
            val = val * 10 + _CN_DIGIT_MAP[ch]
        return val
    if s == "十":
        return 10
    if s.startswith("十") and len(s) == 2 and s[1] in _CN_DIGIT_MAP:
        return 10 + _CN_DIGIT_MAP[s[1]]
    if s.endswith("十") and len(s) == 2 and s[0] in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[s[0]] * 10
    if len(s) == 3 and s[1] == "十" and s[0] in _CN_DIGIT_MAP and s[2] in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[s[0]] * 10 + _CN_DIGIT_MAP[s[2]]
    if len(s) == 1 and s in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[s]
    return None


def _safe_date_iso(year: int, month: int, day: int) -> tuple[str | None, bool]:
    """Return (iso_str, is_invalid)."""
    try:
        return date(year, month, day).isoformat(), False
    except ValueError:
        return None, True


def _clause_slice_around(text: str, start: int, end: int) -> tuple[str, str]:
    """Return (left_in_clause, right_in_clause) bounded by Chinese/ASCII clause punctuation."""
    seps = "，,。！？!?;；\n"
    lpos = start
    while lpos > 0 and text[lpos - 1] not in seps:
        lpos -= 1
    rpos = end
    while rpos < len(text) and text[rpos] not in seps:
        rpos += 1
    return text[lpos:start], text[end:rpos]


def _classify_role(text: str, start: int, end: int) -> Literal["target", "old", "neutral"]:
    left_clause, right_clause = _clause_slice_around(text, start, end)
    left_window = left_clause[-12:]
    if _TARGET_PREFIX_RE.search(left_window):
        return "target"
    if _OLD_PREFIX_RE.search(left_window):
        return "old"
    if _OLD_SUFFIX_RE.search(right_clause):
        return "old"
    return "neutral"


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def build_14day_calendar_hint(sim_date: str) -> str:
    """Build a compact 14-day Chinese calendar reference table anchored strictly at `sim_date`.

    Includes today/tomorrow/day-after-tomorrow and exact dates for the current natural week
    (Monday..Sunday) and next natural week (next Monday..next Sunday). Shows full YYYY-MM-DD
    when spanning a year boundary so cross-year prompts stay unambiguous.
    """
    base = parse_iso_date(sim_date)
    monday = base - timedelta(days=base.weekday())
    next_monday = monday + timedelta(days=7)
    cross_year = (monday.year != (next_monday + timedelta(days=6)).year)

    def fmt_d(d: date) -> str:
        return d.isoformat() if cross_year else d.strftime("%m-%d")

    quick = (
        f"今天={base.isoformat()}({_CN_WEEKDAY_SHORT[base.weekday()]})，"
        f"明天={(base + timedelta(days=1)).isoformat()}({_CN_WEEKDAY_SHORT[(base.weekday() + 1) % 7]})，"
        f"后天={(base + timedelta(days=2)).isoformat()}({_CN_WEEKDAY_SHORT[(base.weekday() + 2) % 7]})"
    )
    this_week = " ".join(
        f"本{_CN_WEEKDAY_SHORT[i]}={fmt_d(monday + timedelta(days=i))}" for i in range(7)
    )
    next_week = " ".join(
        f"下{_CN_WEEKDAY_SHORT[i]}={fmt_d(next_monday + timedelta(days=i))}" for i in range(7)
    )
    return (
        "【14天日期参考表（按自然周周一至周日）】\n"
        f"- 相对日：{quick}\n"
        f"- 本周：{this_week}\n"
        f"- 下周：{next_week}"
    )


def resolve_chinese_date(text: str, sim_date: str) -> DateResolution:
    """Deterministically resolve Chinese relative/absolute dates anchored strictly at `sim_date`.

    Returns `DateResolution(status, resolved_date, candidates, reason)` where `status` is one of:
    - `"resolved"`: unique valid calendar date determined
    - `"invalid"`: explicit invalid calendar date detected (e.g. `2026年2月29日`, `4月31日`)
    - `"ambiguous"`: multiple distinct competing target dates cannot be uniquely disambiguated
    - `"none"`: no deterministic date expression found (or only cancelled old date without replacement)
    """
    if not isinstance(text, str) or not text.strip():
        return DateResolution(status="none", resolved_date=None, reason="empty_text")
    base = parse_iso_date(sim_date)
    this_monday = base - timedelta(days=base.weekday())

    raw_matches: list[DateCandidate] = []

    # 1) Full ISO / slash dates (YYYY-MM-DD / YYYY/M/D)
    for m in _ISO_OR_SLASH_RE.finditer(text):
        y, mo, d = int(m.group("y")), int(m.group("m")), int(m.group("d"))
        iso, invalid = _safe_date_iso(y, mo, d)
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), m.group(0), "abs_iso", iso, invalid, role)
        )

    # 2) Full Chinese dates (YYYY年M月D日/号)
    for m in _FULL_CN_DATE_RE.finditer(text):
        left_pre = text[max(0, m.start() - 4) : m.start()]
        if _LUNAR_PREFIX_RE.search(left_pre):
            continue
        y = _parse_cn_int(m.group("y"))
        mo = _parse_cn_int(m.group("m"))
        d = _parse_cn_int(m.group("d"))
        if y is None or mo is None or d is None:
            continue
        iso, invalid = _safe_date_iso(y, mo, d)
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), m.group(0), "abs_cn_ymd", iso, invalid, role)
        )

    # 3) Relative-year + Month/Day (明年1月3日 / 去年5月1号)
    yrel_offsets = {"今年": 0, "明年": 1, "后年": 2, "去年": -1, "前年": -2}
    for m in _REL_YEAR_MD_RE.finditer(text):
        left_pre = text[max(0, m.start() - 4) : m.start()]
        if _LUNAR_PREFIX_RE.search(left_pre):
            continue
        mo = _parse_cn_int(m.group("m"))
        d = _parse_cn_int(m.group("d"))
        if mo is None or d is None:
            continue
        y = base.year + yrel_offsets[m.group("yrel")]
        iso, invalid = _safe_date_iso(y, mo, d)
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), m.group(0), "rel_year_md", iso, invalid, role)
        )

    # 4) Bare Month/Day (6月15日 / 五月八号)
    for m in _BARE_MD_RE.finditer(text):
        left_pre = text[max(0, m.start() - 4) : m.start()]
        if _LUNAR_PREFIX_RE.search(left_pre) or _RECURRING_PREFIX_RE.search(left_pre):
            continue
        mo = _parse_cn_int(m.group("m"))
        d = _parse_cn_int(m.group("d"))
        if mo is None or d is None:
            continue
        left_clause, right_clause = _clause_slice_around(text, m.start(), m.end())
        clause_ctx = left_clause + right_clause
        y = base.year
        if base.month >= 11 and mo <= 2 and (
            _FUTURE_OR_SCHEDULE_RE.search(clause_ctx) or not _HISTORICAL_PAST_RE.search(clause_ctx)
        ):
            y = base.year + 1
        elif base.month <= 2 and mo >= 11 and _HISTORICAL_PAST_RE.search(clause_ctx) and not _FUTURE_OR_SCHEDULE_RE.search(clause_ctx):
            y = base.year - 1
        iso, invalid = _safe_date_iso(y, mo, d)
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), m.group(0), "bare_md", iso, invalid, role)
        )

    # 5) Relative days (今天/明天/后天/大后天/昨天/前天/大前天)
    for m in _REL_DAY_RE.finditer(text):
        tok = m.group(1)
        offset = _REL_DAY_OFFSET[tok]
        iso = (base + timedelta(days=offset)).isoformat()
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), tok, "rel_day", iso, False, role)
        )

    # 6) Relative & bare weekdays
    for m in _WEEKDAY_RE.finditer(text):
        left_pre = text[max(0, m.start() - 4) : m.start()]
        if _RECURRING_PREFIX_RE.search(left_pre):
            continue
        prefix = m.group("prefix") or ""
        wd = _CN_WEEKDAY_MAP[m.group("wd")]
        if prefix.startswith("下下"):
            resolved = this_monday + timedelta(days=14 + wd)
            kind = "rel_weekday_next2"
        elif prefix.startswith("上上"):
            resolved = this_monday + timedelta(days=-14 + wd)
            kind = "rel_weekday_prev2"
        elif prefix.startswith("下"):
            resolved = this_monday + timedelta(days=7 + wd)
            kind = "rel_weekday_next"
        elif prefix.startswith("上"):
            resolved = this_monday + timedelta(days=-7 + wd)
            kind = "rel_weekday_prev"
        elif prefix.startswith(("这", "本")):
            resolved = this_monday + timedelta(days=wd)
            kind = "rel_weekday_this"
        else:
            # Bare weekday: disambiguate past vs future/scheduling context deterministically
            left_clause, right_clause = _clause_slice_around(text, m.start(), m.end())
            clause_ctx = left_clause + right_clause
            is_past = bool(_PAST_CONTEXT_RE.search(clause_ctx)) and not bool(
                _FUTURE_OR_SCHEDULE_RE.search(clause_ctx)
            )
            if is_past:
                resolved = this_monday + timedelta(days=wd if wd <= base.weekday() else wd - 7)
                kind = "bare_weekday_past"
            else:
                resolved = this_monday + timedelta(days=wd if wd >= base.weekday() else wd + 7)
                kind = "bare_weekday_future"
        role = _classify_role(text, m.start(), m.end())
        raw_matches.append(
            DateCandidate(m.start(), m.end(), m.group(0), kind, resolved.isoformat(), False, role)
        )

    # Longest-span non-overlapping selection (prevents `2026年5月1日` also matching `5月1日`, etc.)
    raw_matches.sort(key=lambda c: (-(c.end - c.start), c.start))
    selected: list[DateCandidate] = []
    for cand in raw_matches:
        if any(_spans_overlap((cand.start, cand.end), (s.start, s.end)) for s in selected):
            continue
        selected.append(cand)
    selected.sort(key=lambda c: c.start)

    if not selected:
        return DateResolution(status="none", resolved_date=None, candidates=(), reason="no_date_expression")

    # Propagate `target` role across coordinated alternatives/ranges (e.g. "改到周五或周六" -> both target -> ambiguous)
    effective_roles = [c.role for c in selected]
    for i in range(len(selected) - 1):
        if effective_roles[i] == "target" and effective_roles[i + 1] != "old":
            between = text[selected[i].end : selected[i + 1].start]
            if _COORD_CONJ_RE.match(between):
                effective_roles[i + 1] = "target"

    # Priority 1: explicit target/reschedule slots
    targets = [c for c, role in zip(selected, effective_roles) if role == "target"]
    pool = targets if targets else [c for c, role in zip(selected, effective_roles) if role != "old"]

    if not pool:
        # All expressions were marked as old/cancelled dates with no replacement
        return DateResolution(
            status="none",
            resolved_date=None,
            candidates=tuple(selected),
            reason="only_old_date_mentions",
        )

    if any(c.is_invalid for c in pool):
        return DateResolution(
            status="invalid",
            resolved_date=None,
            candidates=tuple(selected),
            reason="invalid_calendar_date",
        )

    unique_dates = list(dict.fromkeys(c.resolved_date for c in pool if c.resolved_date is not None))
    if len(unique_dates) == 1:
        return DateResolution(
            status="resolved",
            resolved_date=unique_dates[0],
            candidates=tuple(selected),
            reason="unique_target" if targets else "unique_date",
        )

    return DateResolution(
        status="ambiguous",
        resolved_date=None,
        candidates=tuple(selected),
        reason=f"multiple_distinct_dates:{','.join(unique_dates)}",
    )


def has_validated_date_redact(relations: Sequence[RelationEdge]) -> bool:
    """Return True iff validated relations contain a `redact` whose quote carries date/time cues."""
    for rel in relations:
        if rel.rel_type == "redact" and rel.exact_quote:
            if _DATE_OR_TIME_QUOTE_RE.search(rel.exact_quote):
                return True
    return False


def apply_deterministic_date_guardrail(
    validation: OrganizeValidationResult,
    *,
    user_text: str,
    sim_date: str,
) -> DateGuardrailOutcome:
    """Coordinate 4B's validated OrganizeDecision with the deterministic Chinese date resolver.

    Frozen adjudication order (Audit P0-1):
    1. Invalid raw JSON or top-level structural fail-closed -> keep `event_time=None`, `date_source="null"`.
    2. Semantic veto gate: ONLY activate when 4B emitted a non-null `event_time` OR a validated
       date/time `redact` edge. Pure jokes/hypotheticals where 4B outputs `null` & no date redact
       STRICTLY stay `None` (`date_source="null"`).
    3. When active, run `resolve_chinese_date(user_text, sim_date)`:
       - `invalid` (e.g. `2026年2月29日`) -> force `event_time=None`, `date_source="null"`.
       - `resolved` -> deterministic date overrides 4B arithmetic, `date_source="deterministic"`.
       - `ambiguous` / `none` -> conservatively keep validated model ISO date (`date_source="model"`)
         if present, else `None` (`date_source="null"`).
    """
    dec = validation.decision
    raw_model_time = dec.event_time

    # 1) Never override structural/JSON fail-closed decisions
    if (not validation.raw_json_valid) or (
        validation.fail_closed_triggered
        and any(
            e.startswith(("missing_keys", "unexpected_keys", "invalid_relations_type", "invalid_kv_updates_type"))
            for e in validation.errors
        )
    ):
        return DateGuardrailOutcome(
            validation=validation,
            raw_model_event_time=raw_model_time,
            final_event_time=None,
            date_source="null",
            resolution=DateResolution(status="none", resolved_date=None, reason="validation_fail_closed"),
            overridden=False,
            reason="validation_fail_closed",
        )

    # 2) Semantic veto gate (preserves model's rejection of jokes / hypotheticals)
    date_redact = has_validated_date_redact(dec.relations)
    if raw_model_time is None and not date_redact:
        return DateGuardrailOutcome(
            validation=validation,
            raw_model_event_time=None,
            final_event_time=None,
            date_source="null",
            resolution=DateResolution(status="none", resolved_date=None, reason="semantic_veto_null"),
            overridden=False,
            reason="semantic_veto_null",
        )

    # 3) Run deterministic resolver strictly anchored on sim_date
    try:
        res = resolve_chinese_date(user_text, sim_date)
    except ValueError:
        res = DateResolution(status="none", resolved_date=None, reason="invalid_sim_date")

    final_time: str | None
    date_source: DateSource
    reason: str

    if res.status == "invalid":
        final_time = None
        date_source = "null"
        reason = "deterministic_rejected_invalid_date"
    elif res.status == "resolved" and res.resolved_date is not None:
        final_time = res.resolved_date
        date_source = "deterministic"
        reason = "deterministic_override" if final_time != raw_model_time else "deterministic_confirmed"
    elif res.status == "none" and not has_date_expression_cue(user_text):
        # Utterance has ZERO date/calendar/holiday cues -> reject hallucinated model date (e.g. calendar-hint copy)
        final_time = None
        date_source = "null"
        reason = "deterministic_rejected_hallucinated_date"
    else:
        # `ambiguous` or fuzzy date cue (e.g. "国庆/月底"): conservative fallback to validated model ISO date
        if raw_model_time is not None:
            final_time = raw_model_time
            date_source = "model"
            reason = f"fallback_model_on_{res.status}"
        else:
            final_time = None
            date_source = "null"
            reason = f"fallback_null_on_{res.status}"

    overridden = final_time != raw_model_time
    if not overridden:
        return DateGuardrailOutcome(
            validation=validation,
            raw_model_event_time=raw_model_time,
            final_event_time=final_time,
            date_source=date_source,
            resolution=res,
            overridden=False,
            reason=reason,
        )

    updated_decision = OrganizeDecision(
        privacy_scope=dec.privacy_scope,
        private_entities=dec.private_entities,
        event_time=final_time,
        relations=dec.relations,
        kv_updates=dec.kv_updates,
    )
    updated_validation = OrganizeValidationResult(
        decision=updated_decision,
        raw_json_valid=validation.raw_json_valid,
        schema_compliant=validation.schema_compliant,
        fail_closed_triggered=validation.fail_closed_triggered,
        errors=validation.errors,
        rejected_relations=validation.rejected_relations,
        rejected_kv_updates=validation.rejected_kv_updates,
        thinking_text=validation.thinking_text,
    )
    return DateGuardrailOutcome(
        validation=updated_validation,
        raw_model_event_time=raw_model_time,
        final_event_time=final_time,
        date_source=date_source,
        resolution=res,
        overridden=True,
        reason=reason,
    )

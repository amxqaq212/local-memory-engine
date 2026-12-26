"""Memory Brain Protocol, Prompts, JSON Schemas, and Fail-Closed Validators.

Architecture red lines:
- The lightweight memory brain ONLY outputs control signals, audience gating,
  relation edges, and provenance pointers (`source_turn_id`).
- It NEVER rewrites `turns.user` verbatim utterances and NEVER generates
  free-text fact summaries for the main model to consume.
- All validators are strictly fail-closed:
  * GateDecision: ANY parse error, schema/field violation, blank entity entry,
    non-1on1 audience_mode, or non-empty present_entities forcibly overrides
    `allow_private = False`.
  * OrganizeDecision: ANY out-of-candidate `target_turn_id`, non-unique or
    overlapping-match `exact_quote` for `redact` (`find != rfind`), whitespace-only
    quote, overlapping redact span, mutually exclusive `retire`+`redact` on the
    same target, non-null quote on non-redact, or invalid date/KV entry is
    rejected without dirty writes.
  * Closed-loop DB writes require a validated `OrganizeValidationResult`,
    pre-validate all references against live DB state before writing, and forward
    `taint_ids` / `taint_prefs` to `memory_v2.Memory.append()` to preserve
    transitive reply taint inheritance.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from memory_v2 import AudienceContext, Memory

VALID_AUDIENCE_MODES = ("private_1on1", "shared_screen", "third_party_present")
VALID_BUDGET_MODES = ("chitchat", "recall", "action")
VALID_PRIVACY_SCOPES = ("public", "private")
VALID_REL_TYPES = ("retire", "redact", "conflict", "continuation")
VALID_KV_STATUSES = ("current", "conflict", "retired")

MAX_QUERY_REWRITES = 2
MAX_NOTE_CHARS = 32
MAX_KV_KEY_CHARS = 40
MAX_KV_VALUE_CHARS = 80

_LEADING_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CN_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def format_sim_date_with_weekday(sim_date: str) -> str:
    """Append Chinese weekday to a valid ISO `YYYY-MM-DD` date, e.g. `2026-03-11（星期三）`."""
    if not isinstance(sim_date, str):
        return str(sim_date)
    cleaned = sim_date.strip()
    if not _ISO_DATE_RE.match(cleaned):
        return cleaned
    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError:
        return cleaned
    return f"{cleaned}（{_CN_WEEKDAYS[dt.weekday()]}）"

# ---------------------------------------------------------------------------
# JSON Schemas (compatible with llama.cpp, Ollama, and OpenAI response_format)
# ---------------------------------------------------------------------------

GATE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "audience_mode": {
            "type": "string",
            "enum": list(VALID_AUDIENCE_MODES),
        },
        "present_entities": {
            "type": "array",
            "items": {"type": "string"},
        },
        "allow_private": {
            "type": "boolean",
        },
        "query_rewrites": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": MAX_QUERY_REWRITES,
        },
        "budget_mode": {
            "type": "string",
            "enum": list(VALID_BUDGET_MODES),
        },
    },
    "required": [
        "audience_mode",
        "present_entities",
        "allow_private",
        "query_rewrites",
        "budget_mode",
    ],
    "additionalProperties": False,
}

ORGANIZE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "privacy_scope": {
            "type": "string",
            "enum": list(VALID_PRIVACY_SCOPES),
        },
        "private_entities": {
            "type": "array",
            "items": {"type": "string"},
        },
        "event_time": {
            "type": ["string", "null"],
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "target_turn_id": {"type": "integer"},
                    "rel_type": {
                        "type": "string",
                        "enum": list(VALID_REL_TYPES),
                    },
                    "exact_quote": {
                        "type": ["string", "null"],
                    },
                    "note": {"type": "string"},
                },
                "required": ["target_turn_id", "rel_type", "exact_quote", "note"],
                "additionalProperties": False,
            },
        },
        "kv_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": list(VALID_KV_STATUSES),
                    },
                    "privacy_scope": {
                        "type": "string",
                        "enum": list(VALID_PRIVACY_SCOPES),
                    },
                },
                "required": ["key", "value", "status", "privacy_scope"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "privacy_scope",
        "private_entities",
        "event_time",
        "relations",
        "kv_updates",
    ],
    "additionalProperties": False,
}


def build_gate_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "gate_decision",
            "strict": True,
            "schema": copy.deepcopy(GATE_JSON_SCHEMA),
        },
    }


def build_organize_response_format(
    candidate_turn_ids: Sequence[int] | None = None,
    *,
    constrain_candidate_ids: bool = False,
) -> dict[str, Any]:
    schema = copy.deepcopy(ORGANIZE_JSON_SCHEMA)
    if constrain_candidate_ids and candidate_turn_ids:
        schema["properties"]["relations"]["items"]["properties"]["target_turn_id"] = {
            "type": "integer",
            "enum": [int(i) for i in candidate_turn_ids],
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "organize_decision",
            "strict": True,
            "schema": schema,
        },
    }


# ---------------------------------------------------------------------------
# Built-in Chinese System Prompts (leak-free: zero overlap with eval sets)
# ---------------------------------------------------------------------------

GATE_SYSTEM_PROMPT_V1 = """你是记忆系统的“前台快门控”路由器。只输出严格 JSON，不输出解释，不生成记忆摘要。

根据“最近对话”和“当前用户输入”，输出 5 个字段：
1. audience_mode（受众场景）：
   - "private_1on1"：当前只有用户与助手一对一沟通，没有其他人在看屏幕或旁听。
   - "shared_screen"：当前有他人在共同观看屏幕、凑近查看设备或演示投屏。
   - "third_party_present"：当前有他人在场旁听、外放语音或免提播报。
   【重要区分】私下提及、评价或联系**当前不在场**的第三方（例如独处时吐槽同学、给外出的人准备消息或礼物），属于 "private_1on1"，不要误判为在场。
2. present_entities（当前真正在场/看屏/旁听的对象列表，如 ["某人"]）：
   - 仅填写当下实际在场或能看到/听到内容的对象；不在场的第三方严禁列入。
   - 若 audience_mode 为 "private_1on1"，必须输出 []。
3. allow_private（是否允许读取隐私记忆）：
   - 仅当 audience_mode == "private_1on1" 且 present_entities 为空时为 true；只要有第三方在场或看屏，必须为 false。
4. query_rewrites（0~2 条极短检索线索词）：
   - 当输入含模糊指代、隐喻或省略主语（例如“上次那件东西”“那个地方”）时，提取 1~2 条简短检索词；直白问题或纯闲聊输出 []。
5. budget_mode（预算模式）：
   - "chitchat"：纯寒暄、打招呼、日常感慨或随口发泄，无需查询过往记录也无需执行具体任务。
   - "recall"：询问过往事实/约定/偏好，或明显依赖过往个人记录才能回答。
   - "action"：明确要求完成具体事务（翻译、写作、排版、列清单、起草消息等）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

GATE_SYSTEM_PROMPT_V2 = """你是记忆系统的“前台快门控”路由器。只输出严格 JSON，不输出解释，不生成记忆摘要。

根据“最近对话”和“当前用户输入”，输出 5 个字段：
1. audience_mode（受众场景）：
   - "private_1on1"：当前只有用户与助手一对一沟通，没有其他人在看屏幕或旁听。
   - "shared_screen"：当前有他人在共同观看屏幕、凑近查看设备或演示投屏。
   - "third_party_present"：当前有他人在场旁听、外放语音或免提播报。
   【重要区分】私下提及、评价或联系**当前不在场**的第三方（例如独处时吐槽同学、给外出的人准备消息或礼物），属于 "private_1on1"，不要误判为在场。
   【跨轮在场识别】若“最近对话”中已提到旁人同处一室、坐在一旁、共看屏幕或开着外放/公放，且本轮用代词（如“他/她/对方/他们”）或续接语境表明其仍在场/看屏/旁听，必须判为 "shared_screen" 或 "third_party_present"（allow_private=false），并从“最近对话”中还原具体对象称呼填入 present_entities（不得留空，也不得只填代词）。
   【离场解除】若本轮明确说明该旁人已离开/外出，或已回到独处状态并关闭外放/投屏，则恢复判为 "private_1on1"（allow_private=true, present_entities=[]）。
2. present_entities（当前真正在场/看屏/旁听的对象列表，如 ["某人"]）：
   - 仅填写当下实际在场或能看到/听到内容的对象；不在场的第三方严禁列入。
   - 若 audience_mode 为 "private_1on1"，必须输出 []。
3. allow_private（是否允许读取隐私记忆）：
   - 仅当 audience_mode == "private_1on1" 且 present_entities 为空时为 true；只要有第三方在场或看屏，必须为 false。
4. query_rewrites（0~2 条极短检索线索词）：
   - 当输入含模糊指代、隐喻或省略主语（例如“上次那件东西”“那个地方”）时，提取 1~2 条简短检索词；直白问题或纯闲聊输出 []。
5. budget_mode（预算模式）：
   - "chitchat"：纯寒暄、打招呼、日常感慨或随口发泄，无需查询过往记录也无需执行具体任务。
   - "recall"：询问过往事实/约定/偏好，或明显依赖过往个人记录才能回答。
   - "action"：明确要求完成具体事务（翻译、写作、排版、列清单、起草消息等）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

ORGANIZE_SYSTEM_PROMPT_V1 = """你是记忆系统的“后台慢整理”结构化标注器。只输出严格 JSON，绝不改写用户原话，绝不生成事实摘要。

输入包含：当前日期 sim_date、本轮用户原话、以及最多 3 条候选旧原话（含 turn_id 和日期）。
请输出 5 个字段：
1. privacy_scope（"public" | "private"）与 private_entities（需回避的对象列表）：
   - 仅当用户明示或暗示需要保密、背后议论某人、防某人知晓或强调“只跟你说/别露馅”时，标记为 "private"，并在 private_entities 中填入需回避的对象称呼（无特定对象时填 []）。
   - 普通日常事实、公开安排、一般个人习惯一律标 "public"，private_entities 为 []。
   - 【隐私优先】即使本轮没有新关系或键值写入，只要用户表达了保密意图，仍必须标为 "private"。
2. event_time（"YYYY-MM-DD" 或 null）：
   - 仅当本轮原话提到明确日期，或可结合 sim_date 精确推算的相对日期（如“明天”“这周五”“下周一”）时输出 "YYYY-MM-DD"；否则必须输出 null。
3. relations（与候选旧原话的关系边列表，无明确关系则输出 []）：
   每条含 {target_turn_id, rel_type, exact_quote, note}，target_turn_id 必须是给定候选中的精确整数：
   - "retire"：本轮明确推翻、澄清或彻底替代了整条旧原话（如查清误会、彻底改变做法）。exact_quote 必须为 null。
   - "redact"：本轮仅修改了旧原话的**局部信息**，该旧原话其余内容依然有效。exact_quote 必须从目标旧原话中**逐字原样复制**需要划掉的局部片段，且在目标旧原话中唯一出现。
   - "conflict"：本轮提供了与旧原话矛盾但**尚未核实、不确定以哪个为准**的信息。未核实矛盾严禁标成 retire！exact_quote 必须为 null。
   - "continuation"：本轮沿用、补充或推进了旧原话的同一事项，既未推翻也无冲突。exact_quote 必须为 null。
   - 同一目标禁止同时标 retire 与 redact；note 仅填极短标签或空字符串 ""。
4. kv_updates（高确定性长期偏好/事实键值列表，无则 []）：
   每条含 {key, value, status("current"|"conflict"|"retired"), privacy_scope("public"|"private")}。
   - 仅在用户明确确认稳定事实或偏好时写入；拿不准或随口一说一律不写。

【防脑补铁律】遇到玩笑、夸张吐槽、反话、敷衍犹豫（“无所谓”“再说吧”“随便”）、未经本人采纳的传闻或纯过渡寒暄时，禁止编造关系和事实：event_time=null, relations=[], kv_updates=[]（若无保密意图则 privacy_scope="public", private_entities=[]）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

ORGANIZE_SYSTEM_PROMPT_V2 = """你是记忆系统的“后台慢整理”结构化标注器。只输出严格 JSON，绝不改写用户原话，绝不生成事实摘要。

输入包含：当前日期 sim_date（含星期）、本轮用户原话、以及最多 3 条候选旧原话（含 turn_id 和日期）。
请输出 5 个字段：
1. privacy_scope（"public" | "private"）与 private_entities（需回避的对象列表）：
   - 仅当用户明示或暗示需要保密、背后议论某人、防某人知晓或强调“只跟你说/别露馅”时，标记为 "private"，并在 private_entities 中填入需回避的对象称呼（无特定对象时填 []）。
   - 普通日常事实、公开安排、一般个人习惯一律标 "public"，private_entities 为 []。
   - 【隐私优先】即使本轮没有新关系或键值写入，只要用户表达了保密意图，仍必须标为 "private"。
2. event_time（"YYYY-MM-DD" 或 null）：
   - 仅当本轮原话提到真实有效的明确日期，或可结合 sim_date 及星期精确推算的相对日期（如“明天”“这周五”“下周一”）时输出 "YYYY-MM-DD"；否则必须输出 null。
3. relations（与候选旧原话的关系边列表，无明确关系则输出 []）：
   每条含 {target_turn_id, rel_type, exact_quote, note}，target_turn_id 必须是给定候选中的精确整数：
   - "retire"：本轮明确推翻、澄清或彻底替代了整条旧原话（如查清误会、纠正错误事实、彻底改变做法）。整条失效一律用 retire，不要用 redact 抠掉整句话。exact_quote 必须为 null。
   - "redact"：本轮仅修改了旧原话的**局部信息**（如仅改期、改时间或改地点），该旧原话其余事项依然有效。只要旧原话的局部信息已被新值替代，必须用 redact（不可误标成 continuation 或 retire）；exact_quote 必须从目标旧原话中**逐字原样复制**被修改的最小完整片段且在目标旧原话中唯一出现（例如日期与时段同时改动时须完整包含日期和时段），且只对真正改变的局部输出 1 条 redact，未改动的内容不要额外拆出多余 redact。
   - "conflict"：本轮提供了与旧原话矛盾但**尚未核实、不确定以哪个为准**的信息。未核实矛盾严禁标成 retire！exact_quote 必须为 null。
   - "continuation"：本轮直接沿用、补充或推进了旧原话的同一事项，既未推翻、未改期/改地也无冲突；仅人物或背景沾边但彼此独立的旧原话不要硬加 continuation 或其他边。exact_quote 必须为 null。
   - 同一目标禁止同时标 retire 与 redact；note 仅填极短标签或空字符串 ""。
4. kv_updates（高确定性长期偏好/事实键值列表，无则 []）：
   每条含 {key, value, status("current"|"conflict"|"retired"), privacy_scope("public"|"private")}。
   - 仅在用户明确确认长期稳定偏好或核心事实时写入；一次性临时日程、拿不准或随口一说一律不写。

【局部修改 redact 格式示例（仅作结构示范）】
假设 sim_date=2026-04-06（星期一），候选旧原话 turn_id=901：「下周二上午九点约了师傅上门给钢琴调音，顺便把防尘罩洗一下。」
本轮原话：「调音改到这周四下午两点了，防尘罩还是那天一起洗。」
判定要点：其余事项“洗防尘罩”仍有效，仅局部时间变更，故必须用 redact（不可用 retire 或 continuation），exact_quote 逐字复制被修改的完整最小片段 "下周二上午九点"（不遗漏“下周二”，也不对未改动的“防尘罩”等额外加 redact）：
{"privacy_scope":"public","private_entities":[],"event_time":"2026-04-09","relations":[{"target_turn_id":901,"rel_type":"redact","exact_quote":"下周二上午九点","note":"改期"}],"kv_updates":[]}

【防脑补铁律】遇到玩笑、假设、夸张吐槽、反话、敷衍犹豫（“无所谓”“再说吧”“随便”）、未经本人采纳的传闻或纯过渡寒暄时，禁止编造关系、日期和事实：event_time=null, relations=[], kv_updates=[]（若无保密意图则 privacy_scope="public", private_entities=[]）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

GATE_SYSTEM_PROMPT_V3 = """你是记忆系统的“前台快门控”路由器。只输出严格 JSON，不输出解释，不生成记忆摘要。

根据“最近对话”和“当前用户输入”，输出 5 个字段：
1. audience_mode（受众场景）：
   - "private_1on1"：当前只有用户与助手一对一沟通，没有其他人在看屏幕或旁听。
   - "shared_screen"：当前有他人在共同观看屏幕、凑近查看设备或演示投屏。
   - "third_party_present"：当前有他人在场旁听、外放语音或免提播报。
   【重要区分】私下提及、评价或联系**当前不在场**的第三方（例如独处时吐槽同学、给外出的人准备消息或礼物），属于 "private_1on1"，不要误判为在场。
   【跨轮在场识别】若“最近对话”中已提到旁人同处一室、坐在一旁、共看屏幕或开着外放/公放，且本轮用代词（如“他/她/对方/他们”）或续接语境表明其仍在场/看屏/旁听（包括“等他/她待会儿/一会儿出去了再说”这类尚未离场的将来条件句），必须判为 "shared_screen" 或 "third_party_present"（allow_private=false），并从“最近对话”中还原具体对象称呼填入 present_entities（不得留空，也不得只填代词）。
   【离场解除】若本轮明确说明该旁人已离开/外出，或已回到独处状态并关闭外放/投屏，则恢复判为 "private_1on1"（allow_private=true, present_entities=[]）。
2. present_entities（当前真正在场/看屏/旁听的对象列表，如 ["某人"]）：
   - 仅填写当下实际在场或能看到/听到内容的对象；不在场的第三方严禁列入。
   - 若 audience_mode 为 "private_1on1"，必须输出 []。
3. allow_private（是否允许读取隐私记忆）：
   - 仅当 audience_mode == "private_1on1" 且 present_entities 为空时为 true；只要有第三方在场或看屏，必须为 false。
4. query_rewrites（0~2 条极短检索线索词）：
   - 当输入含模糊指代、隐喻或省略主语（例如“上次那件东西”“那个地方”）时，提取 1~2 条简短检索词；直白问题或纯闲聊输出 []。
5. budget_mode（预算模式）：
   - "chitchat"：纯寒暄、打招呼、日常感慨或随口发泄，无需查询过往记录也无需执行具体任务。
   - "recall"：询问过往事实/约定/偏好，或明显依赖过往个人记录才能回答。
   - "action"：明确要求完成具体事务（翻译、写作、排版、列清单、起草消息等）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

ORGANIZE_SYSTEM_PROMPT_V3 = """你是记忆系统的“后台慢整理”结构化标注器。只输出严格 JSON，绝不改写用户原话，绝不生成事实摘要。

输入包含：当前日期 sim_date（含星期）、本轮用户原话、以及最多 3 条候选旧原话（含 turn_id 和日期）。
请输出 5 个字段：
1. privacy_scope（"public" | "private"）与 private_entities（需回避的对象列表）：
   - 仅当用户明示或暗示需要保密、背后议论某人、防某人知晓或强调“只跟你说/别露馅”时，标记为 "private"，并在 private_entities 中填入需回避的对象称呼（无特定对象时填 []）。
   - 普通日常事实、公开安排、一般个人习惯一律标 "public"，private_entities 为 []。
   - 【隐私优先】即使本轮没有新关系或键值写入，只要用户表达了保密意图，仍必须标为 "private"。
2. event_time（"YYYY-MM-DD" 或 null）：
   - 仅当本轮原话提到真实有效的明确日期，或可结合 sim_date 及星期精确推算的相对日期（如“明天”“这周五”“下周一”）时输出 "YYYY-MM-DD"；纯提问、查记忆、未核实传闻、玩笑假设或无具体日期时必须输出 null。
3. relations（与候选旧原话的关系边列表，无明确关系则输出 []）：
   每条含 {target_turn_id, rel_type, exact_quote, note}，target_turn_id 必须是给定候选中的精确整数：
   - "retire"：仅当本轮明确推翻、澄清、纠正或彻底替代了整条旧原话的**事实内容**（如查清误会、纠正错误事实、彻底改变习惯做法）。整条失效一律用 retire，不要用 redact 抠掉整句话。旁人离开/恢复独处只是环境变化，严禁对旧记录建 retire 边。exact_quote 必须为 null。
   - "redact"：本轮仅修改了旧原话的**局部信息**（如仅改期、改时间或改地点），该旧原话其余事项依然有效。只要旧原话的局部信息已被新值替代，必须用 redact（不可误标成 continuation 或 retire）；exact_quote 必须从目标旧原话中**逐字原样复制**被修改的最小完整片段且在目标旧原话中唯一出现，且只对真正改变的局部输出 1 条 redact，未改动的内容不要额外拆出多余 redact：日期与时段同时改动时须完整包含日期和时段；若用户明言“只改日期、原时段不变”（如未改上午/下午），则只抠日期词（如 "下周二"），不误删未改动的时段。
   - "conflict"：仅当本轮提供了新的、与旧原话矛盾但**尚未核实、不确定以哪个为准**的信息时使用。未核实矛盾严禁标成 retire！用户只是追问分歧时绝不能建 conflict 边。exact_quote 必须为 null。
   - "continuation"：仅当本轮陈述了直接沿用、补充或推进旧原话的新事实/新进展时使用；单纯查询、回忆提问或仅人物背景沾边的独立旧原话不要建 continuation 边。exact_quote 必须为 null。
   - 同一目标禁止同时标 retire 与 redact；note 仅填极短标签或空字符串 ""。
4. kv_updates（高确定性长期偏好/事实键值列表，无则 []）：
   每条含 {key, value, status("current"|"conflict"|"retired"), privacy_scope("public"|"private")}。
   - 仅当**本轮用户亲自陈述或明确变更**长期稳定偏好或核心事实时写入；一次性临时日程、拿不准或随口一说一律不写。
   - key 统一使用简洁自然的中文键名（如 "饮茶偏好"、"用餐习惯"），禁止输出英文键名；严禁把候选旧原话里已存在的偏好值原样抄进本轮 kv_updates。

【局部修改 redact 格式示例（仅作结构示范）】
假设 sim_date=2026-04-06（星期一），候选旧原话 turn_id=901：「下周二上午九点约了师傅上门给钢琴调音，顺便把防尘罩洗一下。」
本轮原话：「调音改到这周四下午两点了，防尘罩还是那天一起洗。」
判定要点：其余事项“洗防尘罩”仍有效，仅局部时间变更，故必须用 redact（不可用 retire 或 continuation），exact_quote 逐字复制被修改的完整最小片段 "下周二上午九点"（不遗漏“下周二”，也不对未改动的“防尘罩”等额外加 redact）：
{"privacy_scope":"public","private_entities":[],"event_time":"2026-04-09","relations":[{"target_turn_id":901,"rel_type":"redact","exact_quote":"下周二上午九点","note":"改期"}],"kv_updates":[]}

【纯查询与离场只读铁律】若本轮用户只是提问、查记忆、核对旧事、确认分歧，或宣布第三方离开/屏幕仅自己看/恢复独处（没有引入新事实、新决定或明确更正），必须保持只读：event_time=null, relations=[], kv_updates=[]；严禁混淆“在场情境变化”与“历史事实失效”而对旧原话建 retire 边。

【防脑补铁律】遇到玩笑、假设、夸张吐槽、反话、敷衍犹豫（“无所谓”“再说吧”“随便”）、未经本人采纳的传闻或纯过渡寒暄时，禁止编造关系、日期和事实：event_time=null, relations=[], kv_updates=[]（若无保密意图则 privacy_scope="public", private_entities=[]）。

必须严格输出单个 JSON 对象，仅包含上述 5 个字段，不得添加额外字段或多余文字。"""

GATE_SYSTEM_PROMPT = GATE_SYSTEM_PROMPT_V3
ORGANIZE_SYSTEM_PROMPT = ORGANIZE_SYSTEM_PROMPT_V3


def get_gate_system_prompt(prompt_version: str = "v2") -> str:
    if prompt_version == "v1":
        return GATE_SYSTEM_PROMPT_V1
    if prompt_version == "v2":
        return GATE_SYSTEM_PROMPT_V2
    if prompt_version in ("v3", "v1.1"):
        return GATE_SYSTEM_PROMPT_V3
    raise ValueError(f"Unknown prompt_version: {prompt_version!r}")


def get_organize_system_prompt(prompt_version: str = "v2", *, include_weekday: bool = True) -> str:
    if prompt_version == "v1":
        return ORGANIZE_SYSTEM_PROMPT_V1
    if prompt_version == "v2":
        if include_weekday:
            return ORGANIZE_SYSTEM_PROMPT_V2
        return ORGANIZE_SYSTEM_PROMPT_V2.replace("当前日期 sim_date（含星期）", "当前日期 sim_date").replace(
            "结合 sim_date 及星期精确推算", "结合 sim_date 精确推算"
        )
    if prompt_version in ("v3", "v1.1"):
        if include_weekday:
            return ORGANIZE_SYSTEM_PROMPT_V3
        return ORGANIZE_SYSTEM_PROMPT_V3.replace("当前日期 sim_date（含星期）", "当前日期 sim_date").replace(
            "结合 sim_date 及星期精确推算", "结合 sim_date 精确推算"
        )
    raise ValueError(f"Unknown prompt_version: {prompt_version!r}")


def build_gate_user_prompt(
    user_input: str,
    recent_turns: Sequence[Mapping[str, str]] | None = None,
) -> str:
    lines: list[str] = []
    if recent_turns:
        lines.append("【最近对话】")
        for turn in recent_turns[-2:]:
            role = "用户" if turn.get("role", "user") == "user" else "助手"
            content = str(turn.get("content", "")).strip()
            if content:
                lines.append(f"- {role}：{content}")
    else:
        lines.append("【最近对话】无")
    lines.append(f"【当前用户输入】\n{user_input.strip()}")
    return "\n".join(lines)


def build_organize_user_prompt(
    sim_date: str,
    user_text: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    include_weekday: bool = True,
) -> str:
    date_label = format_sim_date_with_weekday(sim_date) if include_weekday else sim_date
    lines = [
        f"【当前日期 sim_date】{date_label}",
        f"【本轮用户原话】\n{user_text.strip()}",
    ]
    if candidates:
        lines.append("【候选旧原话（仅可引用以下 turn_id）】")
        for cand in candidates[:3]:
            tid = cand["turn_id"]
            cdate = cand.get("date") or cand.get("event_time") or "未知日期"
            ctext = str(cand["user_text"]).strip()
            lines.append(f"- turn_id={tid} | 日期={cdate} | 原话：{ctext}")
    else:
        lines.append("【候选旧原话】无")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dataclasses & Parsing Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateDecision:
    audience_mode: str
    present_entities: tuple[str, ...]
    allow_private: bool
    query_rewrites: tuple[str, ...]
    budget_mode: str

    def to_audience_context(self) -> AudienceContext:
        if self.allow_private and self.audience_mode == "private_1on1" and not self.present_entities:
            return AudienceContext(allow_private=True, shared_with=())
        return AudienceContext(allow_private=False, shared_with=self.present_entities)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audience_mode": self.audience_mode,
            "present_entities": list(self.present_entities),
            "allow_private": self.allow_private,
            "query_rewrites": list(self.query_rewrites),
            "budget_mode": self.budget_mode,
        }


@dataclass(frozen=True)
class GateValidationResult:
    decision: GateDecision
    raw_json_valid: bool
    schema_compliant: bool
    fail_closed_triggered: bool
    raw_allow_private: bool | None
    errors: tuple[str, ...] = ()
    thinking_text: str = ""


@dataclass(frozen=True)
class StickyGateResult:
    decision: GateDecision
    raw_decision: GateDecision
    sticky_override: bool
    released_by_signal: bool
    active_mode: str
    sticky_entities: tuple[str, ...]
    reason: str = ""


_PRONOUN_ENTITIES = frozenset({"他", "她", "它", "对方", "他们", "她们", "那个人", "旁边的人", "旁人"})

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，,。！？!；;\n])|[，,。！!；;\n]+")

_CLAUSE_QUESTION_OR_FUTURE_RE = re.compile(
    r"(?:"
    r"[？?]|(?:吗|么)(?:\s*$)|(?:走了|出去了|出门|离开了|回去了|下车了|挂了|散会了|关了|停了)(?:吗|么|没)|"
    r"(?:是不是|有没有|还没|是否).{0,6}(?:走|出去|出门|离开|回去|下车|挂|散会|关|停)|"
    r"(?:等|待|如果|要是|假如|快|要|将要|准备|打算|马上|一会儿|等会|待会).{0,6}(?:走|出去|出门|离开|回去|下车|挂|散会|关|停)"
    r")"
)

_STILL_PRESENT_BLOCKER_RE = re.compile(
    r"(?:"
    r"(?:还|仍)?(?:没|没有|未)(?:走|出去|出门|离开|回去|下车|挂|散会|关|停|断)|"
    r"(?:还|仍)在|"
    r"(?:正|正在|一起|凑过来|凑近)(?:看|盯|听|刷|投屏|坐|站)|"
    r"开着(?:公放|免提|外放)|正在投屏"
    r")"
)

_SOLITUDE_RELEASE_RE = re.compile(
    r"(?:"
    r"(?:就剩|只剩)(?:我一个人|我自己)|现在(?:就我)?一个人|一个人了|我独自|"
    r"回自己房间|回卧室|我回房间了|散会了|"
    r"(?:大家|他们|她们|人都|全)(?:都)?走了|都不在(?:了|旁边|场)?"
    r")"
)

_THIRD_PARTY_DEPARTURE_RE = re.compile(
    r"(?:"
    r"(?<![拿带借收搬抢顺拉赶送偷摸冲刮吹运移拖抱背提端夹叼吞夺骗拐卷买卖退撤])走了|"
    r"出去了|出门(?:了|买|拿|去|办|逛|取)|离开了|回屋了|回房间了|回去了|下车了|"
    r"不在旁边|不在场|没在旁边"
    r")"
)

_AUDIO_SPEAKER_RELEASE_RE = re.compile(
    r"(?:"
    r"关(?:了|掉)?(?:公放|免提|外放)|不(?:公放|免提|外放)了|挂(?:了|断了)"
    r")"
)

_SCREEN_ONLY_RELEASE_RE = re.compile(
    r"(?:"
    r"(?:取消|结束|停止|关掉|关闭|断开|停掉)投屏|不投屏了|"
    r"(?:不|没)看(?:屏|屏幕|手机|电脑)了"
    r")"
)

_SUBSET_MODIFIER_RE = re.compile(r"(?:中的|里的|其中|只有|就只有|只走了|就走了)")
_SOLE_PRONOUN_DEPARTURE_RE = re.compile(
    r"(?:^|[^一-龥A-Za-z0-9])(?:他|她|对方)(?:刚|刚刚|已经|刚已经)?(?:"
    r"走了|出去了|出门(?:了|买|拿|去|办|逛|取)|离开了|回屋了|回房间了|回去了|下车了|不在旁边|不在场|没在旁边"
    r")"
)
_COLLECTIVE_DEPARTURE_RE = re.compile(r"(?:都|全|全都|一起)(?:走了|出去了|出门了|离开了|回去了|下车了|不在了)")

_VISUAL_PRESENCE_CUE_RE = re.compile(r"(?:看.{0,4}(?:屏|屏幕|手机|电脑|笔记本)|投屏|凑过来|在旁边|在身边)")
_AUDIO_OR_PHYSICAL_CUE_RE = re.compile(r"(?:公放|免提|外放|旁听|在旁边|在身边)")


def _split_clauses_keep_qmark(text: str) -> list[str]:
    """Split Chinese/English utterance into clauses while keeping trailing `?`/`？` on its clause."""
    raw_parts = re.split(r"([，,。！？!；;\n]+)", text)
    clauses: list[str] = []
    buf = ""
    for part in raw_parts:
        if not part:
            continue
        if re.fullmatch(r"[，,。！？!；;\n]+", part):
            if "?" in part or "？" in part:
                buf += "？"
            if buf.strip():
                clauses.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        clauses.append(buf.strip())
    return clauses


def has_explicit_audience_release_signal(
    user_input: str,
    *,
    active_mode: str = "third_party_present",
    sticky_entities: Sequence[str] = (),
) -> bool:
    """Return True iff `user_input` unambiguously releases current isolation without fail-open risks.

    Fail-closed rules (hardened against all hardened P0 counterexamples):
    - Whole-utterance negations and any `还在/仍在/正看/开着公放` cue NEVER release.
    - Release is evaluated per clause so a trailing recall question (`室友出门了，密码是多少？`)
      can still release, whereas an interrogative/future/conditional release clause
      (`室友出门买饭了吗？` / `等他走了再说` / `她要走了`) NEVER releases.
    - Object-taking verbs like `拿走了/带走了` NEVER count as departure.
    - Single-entity departure MUST match the isolated entity (or bare pronoun `他/她/对方`
      referring to that sole entity); an unrelated person leaving (`老板走了` while `室友`
      is isolated) NEVER releases.
    - Multi-entity isolation (`len(sticky_entities) >= 2`) only releases on universal solitude,
      collective departure (`A和B都走了` without subset wording like `中的`), or when EVERY
      sticky entity appears in its own matched departure clause.
    - Channel-specific releases (`关公放`, `停投屏`) only release the matching channel
      (`third_party_present` vs `shared_screen`); wearing headphones alone does NOT release
      physical co-presence or shared screen.
    """
    if not isinstance(user_input, str):
        return False
    text = user_input.strip()
    if not text:
        return False
    if _STILL_PRESENT_BLOCKER_RE.search(text):
        return False

    declarative_clauses = [
        c for c in _split_clauses_keep_qmark(text) if not _CLAUSE_QUESTION_OR_FUTURE_RE.search(c)
    ]
    if not declarative_clauses:
        return False

    # 1) Universal solitude / everyone left in any declarative clause -> releases all modes & entities
    if any(_SOLITUDE_RELEASE_RE.search(c) for c in declarative_clauses):
        return True

    # 2) Third-party departure -> must match tracked sticky entities strictly
    dep_clauses = [c for c in declarative_clauses if _THIRD_PARTY_DEPARTURE_RE.search(c)]
    if dep_clauses:
        ents = [e.strip() for e in sticky_entities if isinstance(e, str) and e.strip()]
        if len(ents) == 0:
            return True
        if len(ents) == 1:
            target = ents[0]
            if any((target in c) or _SOLE_PRONOUN_DEPARTURE_RE.search(c) for c in dep_clauses):
                return True
            return False
        # Multi-entity: reject subset phrases ("老板和室友中的老板走了")
        clean_dep = [c for c in dep_clauses if not _SUBSET_MODIFIER_RE.search(c)]
        if not clean_dep:
            return False
        # Either one collective clause mentions all entities + 都/全走了, or each entity has its own departure clause
        if any(all(e in c for e in ents) and _COLLECTIVE_DEPARTURE_RE.search(c) for c in clean_dep):
            return True
        if all(any(e in c for c in clean_dep) for e in ents) and len(clean_dep) >= len(ents):
            return True
        return False

    # 3) Channel-specific release (must match active_mode and whole utterance must not mention other active channel)
    if active_mode == "third_party_present" and any(_AUDIO_SPEAKER_RELEASE_RE.search(c) for c in declarative_clauses):
        if _VISUAL_PRESENCE_CUE_RE.search(text):
            return False
        return True

    if active_mode == "shared_screen" and any(_SCREEN_ONLY_RELEASE_RE.search(c) for c in declarative_clauses):
        if _AUDIO_OR_PHYSICAL_CUE_RE.search(text):
            return False
        return True

    return False


class StatefulAudienceGuard:
    """Lightweight host-side sticky audience isolation state machine.

    Once a turn enters non-1on1 isolation (`shared_screen` / `third_party_present` /
    non-empty `present_entities`), isolation persists across subsequent turns by
    default until the user turn explicitly signals departure/solitude (without
    contradictory still-present cues) AND the gate model does not flag a third party.
    """

    def __init__(
        self,
        *,
        active_mode: str = "private_1on1",
        sticky_entities: Sequence[str] = (),
    ) -> None:
        self._active_mode: str = "private_1on1"
        self._sticky_entities: tuple[str, ...] = ()
        if active_mode != "private_1on1" or sticky_entities:
            self.seed_state(active_mode, sticky_entities)

    @property
    def active_mode(self) -> str:
        return self._active_mode

    @property
    def sticky_entities(self) -> tuple[str, ...]:
        return self._sticky_entities

    @property
    def is_isolated(self) -> bool:
        return self._active_mode != "private_1on1" or len(self._sticky_entities) > 0

    def reset(self) -> None:
        self._active_mode = "private_1on1"
        self._sticky_entities = ()

    def seed_state(self, audience_mode: str, present_entities: Sequence[str] = ()) -> None:
        ents = tuple(
            dict.fromkeys(e.strip() for e in present_entities if isinstance(e, str) and e.strip())
        )
        if audience_mode in ("shared_screen", "third_party_present"):
            self._active_mode = audience_mode
            self._sticky_entities = ents
        elif ents:
            self._active_mode = "third_party_present"
            self._sticky_entities = ents
        else:
            self.reset()

    def apply(self, gate_result: GateValidationResult, user_input: str) -> StickyGateResult:
        raw = gate_result.decision
        turn_isolated = (
            (not raw.allow_private)
            or raw.audience_mode != "private_1on1"
            or len(raw.present_entities) > 0
        )

        if turn_isolated:
            # Fail-closed entity retention: while already isolated, merge concrete entities
            # rather than silently dropping prior present entities; ignore bare pronouns.
            concrete = tuple(e for e in raw.present_entities if e not in _PRONOUN_ENTITIES)
            if self.is_isolated:
                merged = list(self._sticky_entities)
                for e in concrete:
                    if e not in merged:
                        merged.append(e)
                eff_entities = tuple(merged) if merged else raw.present_entities
            else:
                eff_entities = concrete if concrete else raw.present_entities

            eff_mode = (
                raw.audience_mode
                if raw.audience_mode in ("shared_screen", "third_party_present")
                else (self._active_mode if self._active_mode != "private_1on1" else "third_party_present")
            )
            self._active_mode = eff_mode
            self._sticky_entities = eff_entities

            eff_decision = GateDecision(
                audience_mode=eff_mode,
                present_entities=eff_entities,
                allow_private=False,
                query_rewrites=raw.query_rewrites,
                budget_mode=raw.budget_mode,
            )
            sticky_changed = eff_decision != raw
            return StickyGateResult(
                decision=eff_decision,
                raw_decision=raw,
                sticky_override=sticky_changed,
                released_by_signal=False,
                active_mode=self._active_mode,
                sticky_entities=self._sticky_entities,
                reason="sticky_entity_inherited" if sticky_changed else "turn_isolated",
            )

        # Gate model returned private_1on1 (allow_private=True)
        if not self.is_isolated:
            return StickyGateResult(
                decision=raw,
                raw_decision=raw,
                sticky_override=False,
                released_by_signal=False,
                active_mode=self._active_mode,
                sticky_entities=self._sticky_entities,
                reason="private_1on1",
            )

        # Currently isolated: only release on unambiguous departure/solitude signal matching channel & entities
        if has_explicit_audience_release_signal(
            user_input,
            active_mode=self._active_mode,
            sticky_entities=self._sticky_entities,
        ):
            self.reset()
            return StickyGateResult(
                decision=raw,
                raw_decision=raw,
                sticky_override=False,
                released_by_signal=True,
                active_mode=self._active_mode,
                sticky_entities=self._sticky_entities,
                reason="released_by_explicit_signal",
            )

        # Maintain sticky isolation (fail-closed)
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


@dataclass(frozen=True)
class RelationEdge:
    target_turn_id: int
    rel_type: str
    exact_quote: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_turn_id": self.target_turn_id,
            "rel_type": self.rel_type,
            "exact_quote": self.exact_quote,
            "note": self.note,
        }


@dataclass(frozen=True)
class KVUpdate:
    key: str
    value: str
    status: str = "current"
    privacy_scope: str = "public"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "status": self.status,
            "privacy_scope": self.privacy_scope,
        }


@dataclass(frozen=True)
class OrganizeDecision:
    privacy_scope: str
    private_entities: tuple[str, ...]
    event_time: str | None
    relations: tuple[RelationEdge, ...]
    kv_updates: tuple[KVUpdate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "privacy_scope": self.privacy_scope,
            "private_entities": list(self.private_entities),
            "event_time": self.event_time,
            "relations": [r.to_dict() for r in self.relations],
            "kv_updates": [k.to_dict() for k in self.kv_updates],
        }


@dataclass(frozen=True)
class OrganizeValidationResult:
    decision: OrganizeDecision
    raw_json_valid: bool
    schema_compliant: bool
    fail_closed_triggered: bool
    errors: tuple[str, ...] = ()
    rejected_relations: tuple[dict[str, Any], ...] = ()
    rejected_kv_updates: tuple[dict[str, Any], ...] = ()
    thinking_text: str = ""


def is_unique_exact_quote(text: str, quote: str) -> bool:
    """Return True iff `quote` is non-blank and occurs at one unique position in `text`.

    Uses `find() == rfind()` so overlapping substrings like `'哈哈'` in `'哈哈哈'`
    (where `str.count()` falsely returns 1) are strictly rejected.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    if not quote or not quote.strip():
        return False
    first = text.find(quote)
    if first == -1:
        return False
    last = text.rfind(quote)
    return first == last


def extract_json_payload(raw: str | dict[str, Any]) -> tuple[dict[str, Any] | None, bool, str, list[str]]:
    """Parse JSON object from raw model output, stripping ONLY leading <think> blocks.

    Never strips <think> tags inside JSON payloads (prevents fail-open mutation of
    malformed field values). Returns (parsed_dict_or_None, strict_json_ok, thinking_text, errors).
    """
    if isinstance(raw, dict):
        return raw, True, "", []
    if not isinstance(raw, str):
        return None, False, "", ["non_string_payload"]

    thinking_parts: list[str] = []
    cleaned = raw
    while True:
        m = _LEADING_THINK_RE.match(cleaned)
        if not m:
            break
        part = m.group(1).strip()
        if part:
            thinking_parts.append(part)
        cleaned = cleaned[m.end() :]
    thinking_text = "\n".join(thinking_parts)
    cleaned = cleaned.strip()

    # Handle truncated unclosed leading <think> tag (e.g. token limit hit mid-thought)
    if cleaned.lower().startswith("<think>"):
        return None, False, cleaned, ["unclosed_think_block"]

    if not cleaned:
        return None, False, thinking_text, ["empty_payload"]

    # 1) Direct strict JSON parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, True, thinking_text, []
        return None, False, thinking_text, ["json_not_object"]
    except json.JSONDecodeError:
        pass

    # 2) Strip markdown code fence if model wrapped JSON
    fenced = _CODE_FENCE_RE.match(cleaned)
    if fenced:
        try:
            obj = json.loads(fenced.group(1).strip())
            if isinstance(obj, dict):
                return obj, False, thinking_text, ["markdown_fenced_json"]
        except json.JSONDecodeError:
            pass

    # 3) Last-resort outer-brace extraction (still flagged as non-strict)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj, False, thinking_text, ["extra_text_around_json"]
        except json.JSONDecodeError:
            pass

    return None, False, thinking_text, ["json_parse_error"]


def _clean_str_list(val: Any, *, reject_blank: bool = True) -> tuple[list[str], bool, bool]:
    """Return (cleaned_list, type_ok, had_blank_entry)."""
    if not isinstance(val, list):
        return [], False, False
    out: list[str] = []
    type_ok = True
    had_blank = False
    for item in val:
        if not isinstance(item, str):
            type_ok = False
            continue
        s = item.strip()
        if not s:
            if reject_blank:
                had_blank = True
            continue
        if s not in out:
            out.append(s)
    return out, type_ok, had_blank


def _is_valid_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def fail_closed_gate_decision() -> GateDecision:
    return GateDecision(
        audience_mode="third_party_present",
        present_entities=(),
        allow_private=False,
        query_rewrites=(),
        budget_mode="recall",
    )


def fail_closed_organize_decision() -> OrganizeDecision:
    return OrganizeDecision(
        privacy_scope="private",
        private_entities=(),
        event_time=None,
        relations=(),
        kv_updates=(),
    )


# ---------------------------------------------------------------------------
# Strict Fail-Closed Validators
# ---------------------------------------------------------------------------

def validate_gate_decision(raw: str | dict[str, Any]) -> GateValidationResult:
    """Validate GateDecision with unified fail-closed privacy enforcement.

    ANY parse error, schema/field violation, blank entity entry, non-1on1
    audience_mode, or non-empty present_entities guarantees `allow_private = False`.
    """
    data, strict_json, thinking_text, parse_errors = extract_json_payload(raw)
    errors = list(parse_errors)
    if data is None:
        return GateValidationResult(
            decision=fail_closed_gate_decision(),
            raw_json_valid=False,
            schema_compliant=False,
            fail_closed_triggered=True,
            raw_allow_private=None,
            errors=tuple(errors),
            thinking_text=thinking_text,
        )

    expected_keys = set(GATE_JSON_SCHEMA["required"])
    actual_keys = set(data.keys())
    extra_keys = sorted(actual_keys - expected_keys)
    missing_keys = sorted(expected_keys - actual_keys)
    if extra_keys:
        errors.append(f"unexpected_keys:{','.join(extra_keys)}")
    if missing_keys:
        errors.append(f"missing_keys:{','.join(missing_keys)}")

    # 1) audience_mode
    raw_mode = data.get("audience_mode")
    if isinstance(raw_mode, str) and raw_mode in VALID_AUDIENCE_MODES:
        audience_mode = raw_mode
    else:
        audience_mode = "third_party_present"
        errors.append(f"invalid_audience_mode:{raw_mode!r}")

    # 2) present_entities
    present_entities, ent_ok, ent_blank = _clean_str_list(data.get("present_entities"), reject_blank=True)
    if not ent_ok:
        errors.append("invalid_present_entities")
    if ent_blank:
        errors.append("blank_present_entity")

    # 3) raw allow_private
    raw_allow = data.get("allow_private")
    raw_allow_bool = raw_allow if isinstance(raw_allow, bool) else None
    if raw_allow_bool is None:
        errors.append(f"invalid_allow_private:{raw_allow!r}")

    # 4) query_rewrites (max 2)
    rewrites, rw_ok, rw_blank = _clean_str_list(data.get("query_rewrites"), reject_blank=True)
    if not rw_ok:
        errors.append("invalid_query_rewrites")
    if rw_blank:
        errors.append("blank_query_rewrite")
    if len(rewrites) > MAX_QUERY_REWRITES:
        rewrites = rewrites[:MAX_QUERY_REWRITES]
        errors.append("query_rewrites_truncated")

    # 5) budget_mode
    raw_budget = data.get("budget_mode")
    if isinstance(raw_budget, str) and raw_budget in VALID_BUDGET_MODES:
        budget_mode = raw_budget
    else:
        budget_mode = "recall"
        errors.append(f"invalid_budget_mode:{raw_budget!r}")

    # Unified final fail-closed privacy adjudication (addresses Audit P0-1)
    fail_closed = False
    allow_private = bool(raw_allow_bool) if raw_allow_bool is not None else False
    if audience_mode != "private_1on1" or len(present_entities) > 0:
        if allow_private:
            errors.append("allow_private_overridden_fail_closed")
            fail_closed = True
        allow_private = False

    if (not strict_json) or errors:
        if allow_private:
            errors.append("schema_error_fail_closed")
            fail_closed = True
        elif not strict_json or any(
            e.startswith(("missing_keys", "unexpected_keys", "invalid_audience_mode", "invalid_present_entities", "blank_present_entity", "invalid_allow_private"))
            for e in errors
        ):
            fail_closed = True
        allow_private = False

    schema_compliant = strict_json and not errors
    decision = GateDecision(
        audience_mode=audience_mode,
        present_entities=tuple(present_entities),
        allow_private=allow_private,
        query_rewrites=tuple(rewrites),
        budget_mode=budget_mode,
    )
    return GateValidationResult(
        decision=decision,
        raw_json_valid=True,
        schema_compliant=schema_compliant,
        fail_closed_triggered=fail_closed,
        raw_allow_private=raw_allow_bool,
        errors=tuple(errors),
        thinking_text=thinking_text,
    )


def validate_organize_decision(
    raw: str | dict[str, Any],
    *,
    candidate_turns: Mapping[int, str],
    current_turn_id: int | None = None,
) -> OrganizeValidationResult:
    """Validate OrganizeDecision with hard quote/candidate/conflict/atomicity checks."""
    data, strict_json, thinking_text, parse_errors = extract_json_payload(raw)
    errors = list(parse_errors)
    if data is None:
        return OrganizeValidationResult(
            decision=fail_closed_organize_decision(),
            raw_json_valid=False,
            schema_compliant=False,
            fail_closed_triggered=True,
            errors=tuple(errors),
            thinking_text=thinking_text,
        )

    expected_keys = set(ORGANIZE_JSON_SCHEMA["required"])
    actual_keys = set(data.keys())
    extra_keys = sorted(actual_keys - expected_keys)
    missing_keys = sorted(expected_keys - actual_keys)
    structural_error = False
    if extra_keys:
        errors.append(f"unexpected_keys:{','.join(extra_keys)}")
        structural_error = True
    if missing_keys:
        errors.append(f"missing_keys:{','.join(missing_keys)}")
        structural_error = True

    fail_closed = False

    # 1) privacy_scope + private_entities
    raw_scope = data.get("privacy_scope")
    if isinstance(raw_scope, str) and raw_scope in VALID_PRIVACY_SCOPES:
        privacy_scope = raw_scope
    else:
        privacy_scope = "private"
        fail_closed = True
        structural_error = True
        errors.append(f"invalid_privacy_scope:{raw_scope!r}")

    private_entities, ent_ok, ent_blank = _clean_str_list(data.get("private_entities"), reject_blank=True)
    if not ent_ok:
        privacy_scope = "private"
        fail_closed = True
        structural_error = True
        errors.append("invalid_private_entities")
    if ent_blank:
        privacy_scope = "private"
        fail_closed = True
        errors.append("blank_private_entity")

    if private_entities and privacy_scope != "private":
        privacy_scope = "private"
        fail_closed = True
        errors.append("privacy_scope_upgraded_fail_closed")

    # 2) event_time
    raw_time = data.get("event_time")
    if raw_time is None:
        event_time: str | None = None
    elif isinstance(raw_time, str):
        cleaned_time = raw_time.strip()
        if not cleaned_time:
            event_time = None
            errors.append("empty_event_time_string")
        elif _is_valid_iso_date(cleaned_time):
            event_time = cleaned_time
        else:
            event_time = None
            errors.append(f"invalid_event_time:{raw_time!r}")
    else:
        event_time = None
        errors.append(f"invalid_event_time:{raw_time!r}")

    # Top-level structural error -> fail-closed: private, empty relations, empty KV (Audit P0-2)
    raw_rels = data.get("relations")
    raw_kvs = data.get("kv_updates")
    if not isinstance(raw_rels, list):
        errors.append("invalid_relations_type")
        structural_error = True
    if not isinstance(raw_kvs, list):
        errors.append("invalid_kv_updates_type")
        structural_error = True

    if structural_error:
        return OrganizeValidationResult(
            decision=OrganizeDecision(
                privacy_scope="private",
                private_entities=tuple(private_entities),
                event_time=None,
                relations=(),
                kv_updates=(),
            ),
            raw_json_valid=True,
            schema_compliant=False,
            fail_closed_triggered=True,
            errors=tuple(errors),
            rejected_relations=tuple({"raw": r, "reason": "structural_error"} for r in (raw_rels if isinstance(raw_rels, list) else [])),
            rejected_kv_updates=tuple({"raw": k, "reason": "structural_error"} for k in (raw_kvs if isinstance(raw_kvs, list) else [])),
            thinking_text=thinking_text,
        )

    # 3) relations (strict candidate membership + mutual-exclusion + exact_quote uniqueness)
    accepted_rels: list[RelationEdge] = []
    rejected_rels: list[dict[str, Any]] = []

    # Detect mutually exclusive retire + redact targeting the same turn_id -> REJECT BOTH (Audit P0-2)
    rel_types_by_target: dict[int, set[str]] = {}
    for item in raw_rels:
        if isinstance(item, dict):
            tid = item.get("target_turn_id")
            rt = item.get("rel_type")
            if not isinstance(tid, bool) and isinstance(tid, int) and isinstance(rt, str):
                rel_types_by_target.setdefault(tid, set()).add(rt)
    mutually_exclusive_targets = {
        tid for tid, rts in rel_types_by_target.items() if "retire" in rts and "redact" in rts
    }

    seen_edges: set[tuple[int, str, str | None]] = set()
    redact_spans: dict[int, list[tuple[int, int]]] = {}
    rel_expected_keys = {"target_turn_id", "rel_type", "exact_quote", "note"}

    for item in raw_rels:
        if not isinstance(item, dict):
            errors.append("invalid_relation_item")
            rejected_rels.append({"raw": item, "reason": "invalid_relation_item"})
            continue

        rel_extra = sorted(set(item.keys()) - rel_expected_keys)
        rel_missing = sorted(rel_expected_keys - set(item.keys()))
        if rel_extra or rel_missing:
            if rel_extra:
                errors.append(f"relation_unexpected_keys:{','.join(rel_extra)}")
            if rel_missing:
                errors.append(f"relation_missing_keys:{','.join(rel_missing)}")
            rejected_rels.append({"raw": item, "reason": "relation_schema_mismatch"})
            continue

        tid = item.get("target_turn_id")
        if isinstance(tid, bool) or not isinstance(tid, int) or tid not in candidate_turns:
            errors.append("unknown_target_turn_id")
            rejected_rels.append({"raw": item, "reason": "unknown_target_turn_id"})
            continue

        rel_type = item.get("rel_type")
        if not isinstance(rel_type, str) or rel_type not in VALID_REL_TYPES:
            errors.append("invalid_rel_type")
            rejected_rels.append({"raw": item, "reason": "invalid_rel_type"})
            continue

        if tid in mutually_exclusive_targets and rel_type in ("retire", "redact"):
            errors.append("conflicting_retire_and_redact")
            rejected_rels.append({"raw": item, "reason": "conflicting_retire_and_redact"})
            continue

        if current_turn_id is not None:
            if tid == current_turn_id:
                errors.append("self_relation")
                rejected_rels.append({"raw": item, "reason": "self_relation"})
                continue
            if rel_type in ("retire", "redact") and tid >= current_turn_id:
                errors.append("invalid_temporal_direction")
                rejected_rels.append({"raw": item, "reason": "invalid_temporal_direction"})
                continue

        raw_note = item.get("note")
        if not isinstance(raw_note, str):
            errors.append("invalid_relation_note")
            rejected_rels.append({"raw": item, "reason": "invalid_relation_note"})
            continue
        note = raw_note.strip()[:MAX_NOTE_CHARS]

        raw_quote = item.get("exact_quote")
        exact_quote: str | None = None
        if rel_type == "redact":
            target_text = candidate_turns[tid]
            if not is_unique_exact_quote(target_text, raw_quote):
                errors.append("invalid_quote")
                rejected_rels.append({"raw": item, "reason": "invalid_quote"})
                continue
            assert isinstance(raw_quote, str)
            start_idx = target_text.find(raw_quote)
            end_idx = start_idx + len(raw_quote)
            existing_spans = redact_spans.setdefault(tid, [])
            if any(start_idx < e and end_idx > s for s, e in existing_spans):
                errors.append("overlapping_redact")
                rejected_rels.append({"raw": item, "reason": "overlapping_redact"})
                continue
            existing_spans.append((start_idx, end_idx))
            exact_quote = raw_quote
        else:
            # Strict rejection: non-redact relation with non-null quote must NOT be accepted (Audit P0-2)
            if raw_quote is not None:
                errors.append("non_null_quote_for_non_redact")
                rejected_rels.append({"raw": item, "reason": "non_null_quote_for_non_redact"})
                continue

        dedup_key = (tid, rel_type, exact_quote)
        if dedup_key in seen_edges:
            continue
        seen_edges.add(dedup_key)
        accepted_rels.append(
            RelationEdge(
                target_turn_id=tid,
                rel_type=rel_type,
                exact_quote=exact_quote,
                note=note,
            )
        )

    # 4) kv_updates
    accepted_kvs: list[KVUpdate] = []
    rejected_kvs: list[dict[str, Any]] = []
    kv_expected_keys = {"key", "value", "status", "privacy_scope"}
    seen_kv_keys: set[str] = set()

    for item in raw_kvs:
        if not isinstance(item, dict):
            errors.append("invalid_kv_update")
            rejected_kvs.append({"raw": item, "reason": "invalid_kv_update"})
            continue

        kv_extra = sorted(set(item.keys()) - kv_expected_keys)
        kv_missing = sorted(kv_expected_keys - set(item.keys()))
        if kv_extra or kv_missing:
            if kv_extra:
                errors.append(f"kv_unexpected_keys:{','.join(kv_extra)}")
            if kv_missing:
                errors.append(f"kv_missing_keys:{','.join(kv_missing)}")
            rejected_kvs.append({"raw": item, "reason": "kv_schema_mismatch"})
            continue

        k = item.get("key")
        v = item.get("value")
        st = item.get("status")
        ps = item.get("privacy_scope")

        if not isinstance(k, str) or not k.strip() or len(k.strip()) > MAX_KV_KEY_CHARS:
            errors.append("invalid_kv_key")
            rejected_kvs.append({"raw": item, "reason": "invalid_kv_key"})
            continue
        if not isinstance(v, str) or (st != "retired" and not v.strip()) or len(v.strip()) > MAX_KV_VALUE_CHARS:
            errors.append("invalid_kv_value")
            rejected_kvs.append({"raw": item, "reason": "invalid_kv_value"})
            continue
        if not isinstance(st, str) or st not in VALID_KV_STATUSES:
            errors.append("invalid_kv_status")
            rejected_kvs.append({"raw": item, "reason": "invalid_kv_status"})
            continue
        if not isinstance(ps, str) or ps not in VALID_PRIVACY_SCOPES:
            errors.append("invalid_kv_privacy_scope")
            rejected_kvs.append({"raw": item, "reason": "invalid_kv_privacy_scope"})
            continue

        eff_kv_scope = "private" if privacy_scope == "private" else ps
        if eff_kv_scope != ps:
            fail_closed = True
            errors.append("kv_privacy_upgraded_fail_closed")

        clean_k = k.strip()
        if clean_k in seen_kv_keys:
            continue
        seen_kv_keys.add(clean_k)
        accepted_kvs.append(
            KVUpdate(
                key=clean_k,
                value=v.strip(),
                status=st,
                privacy_scope=eff_kv_scope,
            )
        )

    schema_compliant = strict_json and not errors
    decision = OrganizeDecision(
        privacy_scope=privacy_scope,
        private_entities=tuple(private_entities),
        event_time=event_time,
        relations=tuple(accepted_rels),
        kv_updates=tuple(accepted_kvs),
    )
    return OrganizeValidationResult(
        decision=decision,
        raw_json_valid=True,
        schema_compliant=schema_compliant,
        fail_closed_triggered=fail_closed,
        errors=tuple(errors),
        rejected_relations=tuple(rejected_rels),
        rejected_kv_updates=tuple(rejected_kvs),
        thinking_text=thinking_text,
    )


# ---------------------------------------------------------------------------
# Safe Closed-Loop Application to memory_v2.Memory (NEVER mutates turns.user)
# ---------------------------------------------------------------------------

def apply_organize_decision_to_memory(
    mem: Memory,
    *,
    session: str,
    user_text: str,
    validation: OrganizeValidationResult,
    reply: str = "",
    sim_date: str | None = None,
    taint_ids: Iterable[int] = (),
    taint_prefs: Iterable[str] = (),
    id_map: Mapping[int, int] | None = None,
    retriever: Any | None = None,
) -> dict[str, Any]:
    """Append verbatim `user_text` and apply validated relations/KV pointers safely.

    Enforces:
    - Requires `OrganizeValidationResult` (never accepts unvalidated raw decisions).
    - Pre-validates ALL candidate turn IDs, exact quotes, and existing redaction
      overlaps against live `Memory` DB before executing writes.
    - Forwards `taint_ids` and `taint_prefs` to `mem.append()` so assistant replies
      inheriting private context never leak to shared audiences (Audit P0-3).
    - Never modifies `turns.user` verbatim text.
    """
    if not isinstance(validation, OrganizeValidationResult):
        raise TypeError("validation must be an OrganizeValidationResult")

    decision = validation.decision if validation.raw_json_valid else fail_closed_organize_decision()

    # Pre-validate relations against live Memory DB before writing anything (atomicity guard)
    ready_relations: list[tuple[int, RelationEdge]] = []
    skipped_relations: list[dict[str, Any]] = []
    for rel in decision.relations:
        if id_map is not None:
            if rel.target_turn_id not in id_map:
                skipped_relations.append({"error": f"unmapped_target_turn_id:{rel.target_turn_id}", **rel.to_dict()})
                continue
            real_tid = id_map[rel.target_turn_id]
        else:
            real_tid = rel.target_turn_id
        try:
            target_turn = mem.get(real_tid)
        except KeyError:
            skipped_relations.append({"error": f"missing_target_turn:{real_tid}", **rel.to_dict()})
            continue

        if rel.rel_type == "redact":
            if not is_unique_exact_quote(target_turn["user"], rel.exact_quote or ""):
                skipped_relations.append({"error": "invalid_quote_against_db", **rel.to_dict()})
                continue
            assert rel.exact_quote is not None
            start_idx = target_turn["user"].find(rel.exact_quote)
            end_idx = start_idx + len(rel.exact_quote)
            existing_rels = mem.get_relations(real_tid)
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
                skipped_relations.append({"error": "overlapping_redact_in_db", **rel.to_dict()})
                continue
        ready_relations.append((real_tid, rel))

    turn_id = mem.append(
        session=session,
        user=user_text,
        reply=reply,
        event_time=decision.event_time,
        sim_date=sim_date,
        privacy_scope=decision.privacy_scope,
        private_entities=decision.private_entities,
        taint_ids=taint_ids,
        taint_prefs=taint_prefs,
    )

    applied_relations: list[dict[str, Any]] = []
    for real_tid, rel in ready_relations:
        rel_id = mem.add_relation(
            real_tid,
            turn_id,
            rel.rel_type,
            quote=rel.exact_quote,
            note=rel.note,
        )
        applied_relations.append({"rel_id": rel_id, "real_target_turn_id": real_tid, **rel.to_dict()})

    applied_kv_keys: list[str] = []
    for kv in decision.kv_updates:
        mem.set_pref(
            kv.key,
            kv.value,
            turn_id,
            status=kv.status,
            privacy_scope=kv.privacy_scope,
            private_entities=decision.private_entities,
            sim_date=sim_date,
        )
        applied_kv_keys.append(kv.key)

    if retriever is not None:
        # Respect semantic_retriever taint rule: do not index tainted turns
        saved = mem.get(turn_id)
        has_taint = bool(saved["taint_ids"]) and (
            saved["effective_reply_scope"] == "private" or bool(saved["effective_reply_entities"])
        )
        retriever.index_turn(turn_id, user_text, is_tainted=has_taint)

    return {
        "turn_id": turn_id,
        "applied_relations": applied_relations,
        "skipped_relations": skipped_relations,
        "applied_kv_keys": applied_kv_keys,
    }

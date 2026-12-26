"""Zero-GPU offline quickstart demonstrating the core local memory lifecycle:

1. Immutable verbatim storage + partial `redact` (updating date without losing other details)
2. Multi-channel audience privacy isolation (`denied` when a third party is present)
3. Ephemeral F1 relocation for KV Prefix Cache reuse (`host_f1_adapter`)

Run directly from repository root:
    python examples/quickstart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from host_f1_adapter import relocate_f1_to_current_user
from memory_v2 import AudienceContext, Memory, MemoryToolExecutor, SimpleCounter


def main() -> None:
    mem = Memory(":memory:", scope="demo_user", count=SimpleCounter())

    # 1. Save two verbatim user turns (one public schedule, one private note)
    t1 = mem.append(
        session="s1",
        user="周四下午三点去修电脑，回程顺便买两瓶无糖乌龙茶。",
        reply="好，记着周四下午三点修电脑和买乌龙茶。",
        event_time="2026-06-18",
        privacy_scope="public",
    )
    t2 = mem.append(
        session="s1",
        user="给姐姐准备的生日礼物先藏在玄关鞋柜最上层，千万别说漏嘴。",
        reply="放心，我替你守口如瓶。",
        event_time="2026-06-15",
        privacy_scope="private",
        private_entities=["姐姐"],
    )
    mem.set_pref(
        "生日礼物位置",
        "玄关鞋柜最上层",
        source_turn_id=t2,
        privacy_scope="private",
        private_entities=["姐姐"],
    )

    # 2. Partial reschedule via `redact`: cross out ONLY "周四" without erasing "下午三点" or "无糖乌龙茶"
    t3 = mem.append(
        session="s1",
        user="修电脑改到这周五下午三点了。",
        reply="收到，改成周五下午三点。",
        event_time="2026-06-19",
        privacy_scope="public",
    )
    mem.add_relation(t1, t3, "redact", quote="周四")

    # 3. Pack private 1-on-1 context + relocate F1 into current user turn (prefix-cache friendly)
    priv_audience = AudienceContext(allow_private=True)
    packed = mem.pack(
        session="s2",
        system="你是简洁自然的个人助手。",
        query="修电脑那天我顺便要买什么来着？",
        audience_context=priv_audience,
        window=4096,
    )
    f1_block = mem.format_f1_block(packed["hits"], audience_context=priv_audience)
    print("=== [1] F1 Block (notice partial redact keeps '下午三点' & '无糖乌龙茶') ===")
    print(f1_block)

    transient_messages = relocate_f1_to_current_user(packed["messages"], f1_block)
    print("\n=== [2] Prefix-Cache-Friendly Layout Check ===")
    print("System prompt stays static:", "<external_memory>" not in transient_messages[0]["content"])
    print("Current user carries ephemeral F1:", "<external_memory>" in transient_messages[-1]["content"])

    # 4. Third party enters -> tool channel `memory_get` strictly returns `denied` (zero leak)
    restricted_audience = AudienceContext(allow_private=False, shared_with=("姐姐",))
    tools = MemoryToolExecutor(
        mem,
        audience_context=restricted_audience,
        injected_turn_ids=set(packed["hits"]),
    )
    res_denied = tools.memory_get("生日礼物位置")
    print("\n=== [3] Third-Party Present (`姐姐` nearby) -> F2 Tool Result ===")
    print(res_denied)

    # 5. Third party leaves -> private KV & original provenance return cleanly
    private_tools = MemoryToolExecutor(
        mem,
        audience_context=AudienceContext(allow_private=True),
        injected_turn_ids=set(),
    )
    res_ok = private_tools.memory_get("生日礼物位置")
    print("\n=== [4] Back to Private 1-on-1 -> F2 Tool Result ===")
    print(res_ok)

    mem.close()


if __name__ == "__main__":
    main()

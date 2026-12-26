"""Minimal host-layer adapter for KV Prefix Cache friendly, ephemeral F1 injection.

Why this exists:
- `MemoryOrchestrator.prepare_turn()` appends the F1 `<external_memory>` block to the
  tail of the `system` message by default.
- For local runtimes (`llama.cpp`, `MLX`, `vLLM`) and hybrid-recurrent architectures,
  mutating `system` every turn busts the KV Prefix Cache.
- Moving `<external_memory>` to the head of the *current* (last) `user` message keeps
  `tools + system + recent_turns` 100% static/append-only while preserving the core
  engine untouched.

CRITICAL INVARIANT (Ephemeral Injection):
- Only send the wrapped `messages` list to the LLM for the current inference call.
- NEVER persist the wrapped `user` string into your host's `recent_turns` history.
- Always pass the raw, unwrapped `prepared.user_text` to `orch.commit_turn()`.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def relocate_f1_to_current_user(
    messages: list[dict[str, Any]],
    memory_block: str | None,
) -> list[dict[str, Any]]:
    """Return a transient copy of `messages` with `<external_memory>` moved from
    the `system` tail to the head of the current (last) `user` turn.

    Does NOT mutate the input list. Raises ValueError if the expected block is missing
    from the system prompt or if historical turns already contain `<external_memory>`.
    """
    out = deepcopy(messages)
    if not memory_block:
        if out and "<external_memory>" in (out[0].get("content") or ""):
            raise ValueError("unexpected <external_memory> block in system prompt")
        return out

    if not out or out[0].get("role") != "system":
        raise ValueError("first message must be role='system'")
    if out[-1].get("role") != "user":
        raise ValueError("last message before generation must be role='user'")

    suffix = "\n\n" + memory_block
    sys_content = out[0].get("content") or ""
    if not sys_content.endswith(suffix):
        raise ValueError("expected F1 memory_block at the tail of system prompt")

    out[0]["content"] = sys_content[: -len(suffix)]
    if "<external_memory>" in out[0]["content"]:
        raise ValueError("residual <external_memory> still present in system prompt")

    for mid in out[1:-1]:
        if "<external_memory>" in (mid.get("content") or ""):
            raise ValueError("historical recent_turns must NEVER persist <external_memory>")

    raw_user = out[-1].get("content") or ""
    out[-1]["content"] = f"{memory_block}\n\n{raw_user}"
    return out


if __name__ == "__main__":
    sample_block = "<external_memory>\n[2026-06-15] 周五下午三点去修电脑。\n</external_memory>"
    sample_msgs = [
        {"role": "system", "content": "你是简洁自然的个人助手。\n\n" + sample_block},
        {"role": "user", "content": "嗨"},
        {"role": "assistant", "content": "怎么啦？"},
        {"role": "user", "content": "提醒一下我修电脑是哪天来着？"},
    ]
    transient_req = relocate_f1_to_current_user(sample_msgs, sample_block)
    assert "<external_memory>" not in transient_req[0]["content"]
    assert transient_req[-1]["content"].startswith(sample_block)
    assert sample_msgs[-1]["content"] == "提醒一下我修电脑是哪天来着？"  # original untouched
    print("relocate_f1_to_current_user self-check passed.")

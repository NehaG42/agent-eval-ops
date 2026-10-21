"""Tests for deterministic SQLiteLLMCache."""

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agent_eval_ops.cache import SQLiteLLMCache


def test_cache_roundtrip_preserves_tool_calls(tmp_path: Path) -> None:
    cache = SQLiteLLMCache(tmp_path / "cache.sqlite")
    msgs = [HumanMessage(content="Lookup ORD-1042")]
    tools = [{"name": "lookup_order", "parameters": {"order_id": "string"}}]

    key = cache.make_key(
        model="gpt-6.1-luna",
        base_url="https://api.openai.com/v1",
        reasoning_effort="low",
        messages=msgs,
        tool_schemas=tools,
    )
    assert cache.get(key) is None
    assert cache.session_misses == 1

    original = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "lookup_order", "args": {"order_id": "ORD-1042"}}],
        usage_metadata={"input_tokens": 50, "output_tokens": 18, "total_tokens": 68},
    )
    cache.set(key, "gpt-6.1-luna", original)

    hit = cache.get(key)
    assert hit is not None
    assert cache.session_hits == 1
    assert hit.tool_calls == original.tool_calls
    assert hit.usage_metadata == original.usage_metadata
    assert cache.stats()["total_cached_entries"] == 1

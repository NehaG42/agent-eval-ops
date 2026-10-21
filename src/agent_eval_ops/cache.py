"""Deterministic SQLite disk cache for LangChain tool-calling LLM responses.

Guarantees identical (model, base_url, reasoning_effort, messages, tools) calls
are served from disk with zero repeat API calls, preserving AIMessage.tool_calls
and usage_metadata faithfully.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage


def _serialize_message(msg: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": msg.type,
        "content": msg.content,
    }
    if isinstance(msg, AIMessage) and msg.tool_calls:
        payload["tool_calls"] = msg.tool_calls
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id:
        payload["tool_call_id"] = tool_call_id
    name = getattr(msg, "name", None)
    if name:
        payload["name"] = name
    return payload


class SQLiteLLMCache:
    """Thread-safe SQLite-backed deterministic cache for ChatModel invocations."""

    def __init__(self, db_path: str | Path = ".cache/llm_cache.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_hits = 0
        self.session_misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        *,
        model: str,
        base_url: str,
        reasoning_effort: str,
        messages: list[BaseMessage],
        tool_schemas: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> str:
        canonical = {
            "model": model,
            "base_url": base_url.rstrip("/"),
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "messages": [_serialize_message(m) for m in messages],
            "tools": tool_schemas,
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> AIMessage | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            self.session_misses += 1
            return None

        self.session_hits += 1
        data = json.loads(row[0])
        return AIMessage(
            content=data.get("content", ""),
            tool_calls=data.get("tool_calls", []),
            usage_metadata=data.get("usage_metadata"),
            additional_kwargs={"_cache_hit": True},
        )

    def set(self, cache_key: str, model: str, message: AIMessage) -> None:
        payload = {
            "content": message.content,
            "tool_calls": list(message.tool_calls or []),
            "usage_metadata": dict(message.usage_metadata) if message.usage_metadata else None,
        }
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (cache_key, model, response_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, model, json.dumps(payload, default=str), now),
            )
            conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
            by_model = dict(
                conn.execute(
                    "SELECT model, COUNT(*) FROM llm_cache GROUP BY model"
                ).fetchall()
            )
        return {
            "db_path": str(self.db_path),
            "total_cached_entries": total,
            "entries_by_model": by_model,
            "session_hits": self.session_hits,
            "session_misses": self.session_misses,
        }

    def clear(self) -> int:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
            conn.execute("DELETE FROM llm_cache")
            conn.commit()
        return int(count)

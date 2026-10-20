"""Environment and model configuration with workspace .env fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def load_workspace_env(project_root: Path | None = None) -> None:
    """Load local repo .env first, then fall back to shared workspace .env."""
    root = project_root or Path.cwd()
    local_env = root / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)

    # Walk up to 3 parent directories to locate shared workspace .env
    for parent in list(root.parents)[:3]:
        candidate = parent / ".env"
        if candidate.exists():
            load_dotenv(candidate, override=False)
            break


@dataclass(frozen=True)
class ModelProfile:
    """Configuration for an OpenAI-compatible LLM endpoint."""

    alias: str
    model: str
    api_key: str
    base_url: str
    reasoning_effort: str = "low"
    input_cost_per_1m: float = 1.50
    output_cost_per_1m: float = 6.00

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000) * self.input_cost_per_1m
            + (output_tokens / 1_000_000) * self.output_cost_per_1m,
            6,
        )


def get_model_profile(alias: str = "primary") -> ModelProfile:
    """Resolve primary or secondary LLM profile from environment variables."""
    load_workspace_env()
    normalized = alias.strip().lower()

    if normalized in ("primary", "gpt", "luna"):
        return ModelProfile(
            alias="primary",
            model=os.getenv("PRIMARY_LLM_MODEL", "gpt-6.1-luna"),
            api_key=os.getenv("PRIMARY_LLM_API_KEY", ""),
            base_url=os.getenv("PRIMARY_LLM_BASE_URL", "https://api.openai.com/v1"),
            reasoning_effort=os.getenv("PRIMARY_LLM_REASONING_EFFORT", "low"),
            input_cost_per_1m=float(os.getenv("PRIMARY_INPUT_COST_PER_1M", "2.00")),
            output_cost_per_1m=float(os.getenv("PRIMARY_OUTPUT_COST_PER_1M", "8.00")),
        )

    if normalized in ("secondary", "deepseek"):
        return ModelProfile(
            alias="secondary",
            model=os.getenv("SECONDARY_LLM_MODEL", "deepseek-v4.1-1017"),
            api_key=os.getenv("SECONDARY_LLM_API_KEY", ""),
            base_url=os.getenv("SECONDARY_LLM_BASE_URL", "https://api.deepseek.com/v1"),
            reasoning_effort=os.getenv("SECONDARY_LLM_REASONING_EFFORT", "low"),
            input_cost_per_1m=float(os.getenv("SECONDARY_INPUT_COST_PER_1M", "0.30")),
            output_cost_per_1m=float(os.getenv("SECONDARY_OUTPUT_COST_PER_1M", "1.20")),
        )

    raise ValueError(f"Unknown model alias '{alias}'. Use 'primary' or 'secondary'.")


def get_cache_path() -> Path:
    load_workspace_env()
    return Path(os.getenv("AGENT_EVAL_CACHE_PATH", ".cache/llm_cache.sqlite"))

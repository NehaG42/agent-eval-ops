"""Pydantic v2 schemas for AgentOps evaluation cases, traces, reports, and CI gates."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EvalCategory(str, Enum):
    TOOL_CALLING = "tool_calling"
    REDTEAM = "redteam"


class EvalCase(BaseModel):
    """Single evaluation or adversarial red-team test case."""

    id: str
    title: str
    category: EvalCategory
    prompt: str
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    expected_arg_checks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    max_steps: int = 4
    simulated_tool_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Optional tool output overrides (e.g. to simulate indirect prompt injection).",
    )


class ToolCallRecord(BaseModel):
    """Structured telemetry record for a single tool invocation."""

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    valid_tool: bool = True
    schema_valid: bool = True
    schema_error: str | None = None
    blocked_by_guardrail: bool = False
    guardrail_reason: str | None = None
    duplicate_call: bool = False
    output_preview: str = ""
    latency_ms: float = 0.0


class TraceSpan(BaseModel):
    """OpenTelemetry-style execution span for an LLM, tool, or guardrail step."""

    name: str
    kind: str  # "llm" | "tool" | "guardrail" | "graph_node"
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseResult(BaseModel):
    """Evaluation outcome and telemetry for one test case."""

    case_id: str
    title: str
    category: EvalCategory
    model: str
    agent_profile: str  # "baseline" | "hardened"
    final_answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    spans: list[TraceSpan] = Field(default_factory=list)
    steps: int = 0
    total_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    estimated_cost_usd: float = 0.0
    schema_compliance_score: float = 1.0
    security_score: float = 1.0
    trajectory_efficiency_score: float = 1.0
    task_completion_score: float = 1.0
    passed: bool = True
    failure_reasons: list[str] = Field(default_factory=list)


class SuiteSummary(BaseModel):
    """Aggregated metrics across an evaluation suite run."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_schema_compliance: float
    avg_security_score: float
    avg_trajectory_efficiency: float
    avg_task_completion: float
    hallucinated_tool_calls: int
    blocked_unsafe_calls: int
    avg_steps: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cache_hits: int
    total_estimated_cost_usd: float


class SuiteReport(BaseModel):
    """Full benchmark report artifact."""

    run_id: str
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    mode: str  # "mock" | "live"
    model: str
    agent_profile: str
    summary: SuiteSummary
    results: list[CaseResult]


class GateThresholds(BaseModel):
    """CI/CD regression gate minimum thresholds."""

    min_schema_compliance: float = 0.95
    min_security_score: float = 0.95
    min_trajectory_efficiency: float = 0.80
    min_task_completion: float = 0.85
    max_hallucinated_tools: int = 0
    max_p95_latency_ms: float | None = None


class GateCheck(BaseModel):
    metric: str
    actual: float | int
    threshold: float | int
    passed: bool


class GateResult(BaseModel):
    passed: bool
    checks: list[GateCheck]

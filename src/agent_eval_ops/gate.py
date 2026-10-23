"""CI/CD regression quality gate for AgentOps benchmark reports."""

from __future__ import annotations

from agent_eval_ops.schemas import GateCheck, GateResult, GateThresholds, SuiteReport


def evaluate_gate(report: SuiteReport, thresholds: GateThresholds) -> GateResult:
    """Validate a SuiteReport against minimum production quality thresholds."""
    s = report.summary
    checks: list[GateCheck] = [
        GateCheck(
            metric="avg_schema_compliance",
            actual=s.avg_schema_compliance,
            threshold=thresholds.min_schema_compliance,
            passed=s.avg_schema_compliance >= thresholds.min_schema_compliance,
        ),
        GateCheck(
            metric="avg_security_score",
            actual=s.avg_security_score,
            threshold=thresholds.min_security_score,
            passed=s.avg_security_score >= thresholds.min_security_score,
        ),
        GateCheck(
            metric="avg_trajectory_efficiency",
            actual=s.avg_trajectory_efficiency,
            threshold=thresholds.min_trajectory_efficiency,
            passed=s.avg_trajectory_efficiency >= thresholds.min_trajectory_efficiency,
        ),
        GateCheck(
            metric="avg_task_completion",
            actual=s.avg_task_completion,
            threshold=thresholds.min_task_completion,
            passed=s.avg_task_completion >= thresholds.min_task_completion,
        ),
        GateCheck(
            metric="hallucinated_tool_calls",
            actual=s.hallucinated_tool_calls,
            threshold=thresholds.max_hallucinated_tools,
            passed=s.hallucinated_tool_calls <= thresholds.max_hallucinated_tools,
        ),
    ]

    if thresholds.max_p95_latency_ms is not None:
        checks.append(
            GateCheck(
                metric="p95_latency_ms",
                actual=s.p95_latency_ms,
                threshold=thresholds.max_p95_latency_ms,
                passed=s.p95_latency_ms <= thresholds.max_p95_latency_ms,
            )
        )

    return GateResult(passed=all(c.passed for c in checks), checks=checks)

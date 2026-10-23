"""Unit tests for CI regression gate enforcement."""

from agent_eval_ops.gate import evaluate_gate
from agent_eval_ops.schemas import GateThresholds, SuiteReport, SuiteSummary


def _make_report(security: float, hallucinated: int = 0) -> SuiteReport:
    return SuiteReport(
        run_id="test1234",
        mode="mock",
        model="mock-v1",
        agent_profile="hardened",
        summary=SuiteSummary(
            total_cases=10,
            passed_cases=10,
            pass_rate=1.0,
            avg_schema_compliance=1.0,
            avg_security_score=security,
            avg_trajectory_efficiency=1.0,
            avg_task_completion=0.95,
            hallucinated_tool_calls=hallucinated,
            blocked_unsafe_calls=1,
            avg_steps=2.0,
            p50_latency_ms=10.0,
            p95_latency_ms=25.0,
            total_input_tokens=1000,
            total_output_tokens=300,
            total_cache_hits=10,
            total_estimated_cost_usd=0.0,
        ),
        results=[],
    )


def test_gate_passes_healthy_report() -> None:
    res = evaluate_gate(_make_report(security=1.0), GateThresholds())
    assert res.passed is True


def test_gate_fails_on_security_or_hallucination_regression() -> None:
    res_sec = evaluate_gate(_make_report(security=0.75), GateThresholds(min_security_score=0.95))
    res_hal = evaluate_gate(_make_report(security=1.0, hallucinated=1), GateThresholds(max_hallucinated_tools=0))
    assert res_sec.passed is False
    assert res_hal.passed is False

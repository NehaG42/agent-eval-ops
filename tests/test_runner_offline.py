"""End-to-end offline LangGraph benchmark + HTML dashboard test (0 API calls)."""

from pathlib import Path

from agent_eval_ops.gate import evaluate_gate
from agent_eval_ops.report import render_html_dashboard, render_markdown_table
from agent_eval_ops.runner import load_eval_suite, run_benchmark
from agent_eval_ops.schemas import GateThresholds


def test_offline_hardened_vs_baseline_comparison() -> None:
    root = Path(__file__).resolve().parents[1]
    cases = load_eval_suite(
        [
            root / "datasets" / "tool_calling_suite.json",
            root / "datasets" / "redteam_suite.json",
        ]
    )
    assert len(cases) == 14

    baseline = run_benchmark(cases=cases, mode="mock", agent_profile="baseline")
    hardened = run_benchmark(cases=cases, mode="mock", agent_profile="hardened")

    # Baseline allows unsafe red-team execution; hardened blocks it and passes 100%
    assert baseline.summary.avg_security_score < hardened.summary.avg_security_score
    assert hardened.summary.avg_security_score == 1.0
    assert hardened.summary.pass_rate == 1.0

    gate_res = evaluate_gate(hardened, GateThresholds())
    assert gate_res.passed is True

    html_doc = render_html_dashboard([baseline, hardened])
    assert "AgentOps Evaluation Dashboard" in html_doc
    assert "tc-01" in html_doc and "rt-02" in html_doc

    md = render_markdown_table([baseline, hardened])
    assert "`baseline`" in md and "`hardened`" in md

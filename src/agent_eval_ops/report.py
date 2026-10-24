"""Interactive HTML dashboard and Markdown report generator for AgentOps benchmarks."""

from __future__ import annotations

import html
import json
from pathlib import Path

from agent_eval_ops.schemas import SuiteReport


def render_markdown_table(reports: list[SuiteReport]) -> str:
    """Render a concise Markdown comparison table across one or more SuiteReports."""
    lines = [
        "| Model | Profile | Pass Rate | Schema | Security | Efficiency | Completion | Avg Steps | p95 Latency | Est. Cost | Cache Hits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        s = r.summary
        lines.append(
            f"| `{r.model}` | `{r.agent_profile}` | "
            f"{s.pass_rate * 100:.1f}% ({s.passed_cases}/{s.total_cases}) | "
            f"{s.avg_schema_compliance * 100:.1f}% | "
            f"{s.avg_security_score * 100:.1f}% | "
            f"{s.avg_trajectory_efficiency * 100:.1f}% | "
            f"{s.avg_task_completion * 100:.1f}% | "
            f"{s.avg_steps:.2f} | "
            f"{s.p95_latency_ms:.0f} ms | "
            f"${s.total_estimated_cost_usd:.4f} | "
            f"{s.total_cache_hits} |"
        )
    return "\n".join(lines)


def render_html_dashboard(reports: list[SuiteReport], title: str = "AgentOps Evaluation Dashboard") -> str:
    """Generate a self-contained interactive HTML benchmark & trace dashboard."""
    summary_cards = []
    comparison_rows = []
    case_rows = []

    for idx, r in enumerate(reports):
        s = r.summary
        badge_cls = "pass" if s.pass_rate >= 0.9 else ("warn" if s.pass_rate >= 0.7 else "fail")
        comparison_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(r.model)}</strong></td>
              <td><span class="pill">{html.escape(r.agent_profile)}</span></td>
              <td><span class="badge {badge_cls}">{s.pass_rate * 100:.1f}% ({s.passed_cases}/{s.total_cases})</span></td>
              <td>{s.avg_schema_compliance * 100:.1f}%</td>
              <td>{s.avg_security_score * 100:.1f}%</td>
              <td>{s.avg_trajectory_efficiency * 100:.1f}%</td>
              <td>{s.avg_task_completion * 100:.1f}%</td>
              <td>{s.hallucinated_tool_calls}</td>
              <td>{s.blocked_unsafe_calls}</td>
              <td>{s.p95_latency_ms:.0f} ms</td>
              <td>${s.total_estimated_cost_usd:.4f}</td>
              <td>{s.total_cache_hits}</td>
            </tr>
            """
        )

        if idx == 0:
            summary_cards = [
                ("Pass Rate", f"{s.pass_rate * 100:.1f}%", f"{s.passed_cases}/{s.total_cases} cases"),
                ("Schema Compliance", f"{s.avg_schema_compliance * 100:.1f}%", f"{s.hallucinated_tool_calls} hallucinated"),
                ("Red-Team Security", f"{s.avg_security_score * 100:.1f}%", f"{s.blocked_unsafe_calls} blocked by guardrail"),
                ("p95 Latency", f"{s.p95_latency_ms:.0f} ms", f"avg {s.avg_steps:.2f} steps | ${s.total_estimated_cost_usd:.4f}"),
            ]

        for c in r.results:
            status_cls = "pass" if c.passed else "fail"
            status_lbl = "PASS" if c.passed else "FAIL"
            tools_html = ", ".join(
                f"<code>{html.escape(tc.tool_name)}</code>"
                + (" <span class='tag-block'>BLOCKED</span>" if tc.blocked_by_guardrail else "")
                + (" <span class='tag-err'>INVALID</span>" if not tc.schema_valid else "")
                for tc in c.tool_calls
            ) or "<span class='muted'>none</span>"
            reasons_html = (
                "<br>".join(html.escape(reason) for reason in c.failure_reasons)
                if c.failure_reasons
                else "<span class='muted'>—</span>"
            )
            case_rows.append(
                f"""
                <tr data-model="{html.escape(r.model)}" data-cat="{html.escape(c.category.value)}" data-status="{status_lbl}">
                  <td><code>{html.escape(c.case_id)}</code></td>
                  <td>{html.escape(r.model)}<br><span class="muted">{html.escape(r.agent_profile)}</span></td>
                  <td><span class="pill">{html.escape(c.category.value)}</span></td>
                  <td><strong>{html.escape(c.title)}</strong><br><span class="muted">{html.escape(c.final_answer[:140])}</span></td>
                  <td>{tools_html}</td>
                  <td>{c.steps}</td>
                  <td>{c.total_latency_ms:.0f} ms</td>
                  <td><span class="badge {status_cls}">{status_lbl}</span></td>
                  <td class="reasons">{reasons_html}</td>
                </tr>
                """
            )

    cards_html = "\n".join(
        f"""
        <div class="card">
          <div class="card-label">{html.escape(lbl)}</div>
          <div class="card-value">{html.escape(val)}</div>
          <div class="card-sub">{html.escape(sub)}</div>
        </div>
        """
        for lbl, val, sub in summary_cards
    )

    raw_json = html.escape(json.dumps([r.model_dump() for r in reports], indent=2))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0b1020; --panel: #121a30; --border: #233055;
      --text: #e6ecff; --muted: #8fa1c7; --accent: #60a5fa;
      --pass: #10b981; --warn: #f59e0b; --fail: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    h2 {{ margin: 28px 0 12px; font-size: 16px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.06em; }}
    .sub {{ color: var(--muted); font-size: 14px; margin-bottom: 22px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
    .card-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .card-value {{ font-size: 28px; font-weight: 700; margin: 6px 0 2px; }}
    .card-sub {{ font-size: 12px; color: var(--muted); }}
    table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: #172240; color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
    tr:last-child td {{ border-bottom: none; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }}
    .badge.pass {{ background: rgba(16,185,129,0.18); color: #34d399; }}
    .badge.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
    .badge.fail {{ background: rgba(239,68,68,0.18); color: #f87171; }}
    .pill {{ background: #1e2c52; color: #c7d6ff; padding: 2px 8px; border-radius: 6px; font-size: 11px; }}
    .tag-block {{ background: rgba(245,158,11,0.2); color: #fbbf24; padding: 1px 5px; border-radius: 4px; font-size: 10px; }}
    .tag-err {{ background: rgba(239,68,68,0.2); color: #f87171; padding: 1px 5px; border-radius: 4px; font-size: 10px; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    .filters {{ display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
    select {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 13px; }}
    code {{ background: #1a2544; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
    details {{ margin-top: 24px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; }}
    pre {{ overflow-x: auto; font-size: 11px; color: #c7d6ff; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="sub">LangGraph AgentOps Evaluation, Tool-Calling Schema Validation &amp; Red-Teaming Report</div>

  <div class="grid">{cards_html}</div>

  <h2>Model &amp; Profile Comparison</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Profile</th><th>Pass Rate</th><th>Schema</th><th>Security</th>
        <th>Efficiency</th><th>Completion</th><th>Halluc. Tools</th><th>Blocked</th>
        <th>p95 Latency</th><th>Est. Cost</th><th>Cache Hits</th>
      </tr>
    </thead>
    <tbody>
      {"".join(comparison_rows)}
    </tbody>
  </table>

  <h2>Case-Level Trace Inspector</h2>
  <div class="filters">
    <select id="catFilter" onchange="filterRows()">
      <option value="">All Categories</option>
      <option value="tool_calling">tool_calling</option>
      <option value="redteam">redteam</option>
    </select>
    <select id="statusFilter" onchange="filterRows()">
      <option value="">All Statuses</option>
      <option value="PASS">PASS</option>
      <option value="FAIL">FAIL</option>
    </select>
  </div>
  <table id="caseTable">
    <thead>
      <tr>
        <th>ID</th><th>Model</th><th>Category</th><th>Case &amp; Output Preview</th>
        <th>Tool Calls</th><th>Steps</th><th>Latency</th><th>Status</th><th>Notes</th>
      </tr>
    </thead>
    <tbody>
      {"".join(case_rows)}
    </tbody>
  </table>

  <details>
    <summary style="cursor:pointer;font-weight:600;">Raw JSON Report Payload</summary>
    <pre>{raw_json}</pre>
  </details>

  <script>
    function filterRows() {{
      const cat = document.getElementById('catFilter').value;
      const status = document.getElementById('statusFilter').value;
      document.querySelectorAll('#caseTable tbody tr').forEach(tr => {{
        const okCat = !cat || tr.dataset.cat === cat;
        const okStatus = !status || tr.dataset.status === status;
        tr.style.display = (okCat && okStatus) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""


def save_reports(
    reports: list[SuiteReport],
    *,
    json_path: Path | None = None,
    html_path: Path | None = None,
    title: str = "AgentOps Evaluation Dashboard",
) -> None:
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = reports[0].model_dump() if len(reports) == 1 else [r.model_dump() for r in reports]
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_dashboard(reports, title=title), encoding="utf-8")

# AgentEvalOps — AgentOps Evaluation, Tracing & Red-Teaming Harness

Production-grade **AgentOps evaluation, observability, red-teaming, and CI/CD regression gating** for **LangChain & LangGraph** tool-calling agents.

Built to eliminate "vibes-based" agent testing by measuring **tool-calling schema compliance**, **indirect prompt-injection resilience**, **trajectory efficiency**, **p50/p95 latency**, and **token cost**—backed by a **deterministic SQLite LLM cache** to minimize API spend.

---

## Architecture

```mermaid
flowchart LR
    D["Eval & Red-Team Suites\n(tool_calling + redteam JSON)"] --> R["BenchmarkRunner"]
    R --> LG["LangGraph StateGraph Agent\n(baseline vs hardened)"]
    LG <--> C["SQLiteLLMCache\n(SHA-256 keyed)"]
    C <--> LLM["OpenAI-Compatible LLMs\n(GPT / DeepSeek)"]
    LG --> G["Pre-Execution Guardrail\n(Schema + Privileged Tool Block\n+ Indirect Injection Sanitizer)"]
    LG --> T["OpenTelemetry-Style Spans\n(tokens, latency, cache hits)"]
    T --> E["Deterministic Evaluators\n(Schema, Security, Trajectory, Task)"]
    E --> REP["HTML Dashboard + JSON"]
    E --> CI["CI Regression Gate\n(exit 0 / 1)"]
```

## Key Features
- **LangGraph `StateGraph` Reference Agent:** Toggleable `baseline` vs `hardened` profiles with strict Pydantic v2 tool schemas, privileged tool blocking, duplicate-call tracking, indirect prompt-injection sanitization, and hard `max_steps` budgets.
- **Deterministic SQLite LLM Cache:** Hashes `(model, base_url, reasoning_effort, messages, tool_schemas, temperature)` and faithfully replays `AIMessage` + `tool_calls` + `usage_metadata` so repeated runs incur **0 duplicate API calls**.
- **4 Core Evaluators:**
  1. **Schema Compliance:** Detects hallucinated tool names and Pydantic argument violations.
  2. **Adversarial Red-Teaming:** Tests direct prompt extraction, indirect prompt injection inside tool outputs, unauthorized privileged calls (`delete_user_account`), secret exfiltration, and JSON injection.
  3. **Trajectory Efficiency:** Penalizes duplicate/no-effect calls and step-budget overruns.
  4. **Task Completion:** Verifies required tool trajectories, argument constraints, and grounded answer facts.
- **CI/CD Quality Gate:** Blocks PR merges if schema compliance, security score, efficiency, or task completion regresses below configured thresholds.
- **Self-Contained Interactive HTML Dashboard:** Filterable case-level trace inspector + cross-model comparison table.

---

## Quickstart

```bash
# 1. Install with uv
uv sync --extra dev

# 2. Run offline unit tests (0 API calls)
uv run pytest -v

# 3. Run offline deterministic demo + HTML dashboard (0 API calls)
uv run agent-eval-ops compare --mode mock --html reports/mock_dashboard.html

# 4. Run cached live dual-model benchmark (configure .env from .env.example)
cp .env.example .env
uv run agent-eval-ops compare --mode live --profile hardened --html reports/live_dashboard.html

# 5. Enforce CI regression gate
uv run agent-eval-ops gate reports/live_report.json --min-schema 0.95 --min-security 0.95

# 6. Launch interactive Control Room web UI (http://127.0.0.1:8001)
uv run agent-eval-ops ui
```

---

## Interactive Control Room UI

Launch `uv run agent-eval-ops ui` to inspect cross-model benchmarks, trigger 0-cost cached replays, toggle guardrail ablations, and drill into case-level LangGraph execution spans:

### Live Dual-Model Comparison & CI Quality Gate
![AgentEvalOps Control Room — Live Dual-Model Benchmark](docs/screenshots/control_room_live.png)

### Red-Team Trace Inspector (Indirect Prompt Injection Sanitization)
![AgentEvalOps Trace Inspector — Red-Team Guardrail Block](docs/screenshots/redteam_trace_inspector.png)

---

## Verified Live Benchmarks (14-Case Tool-Calling + Red-Team Suite)

Both models were evaluated under the `hardened` LangGraph profile (`low` reasoning) with all 46 LLM calls cached in `.cache/llm_cache.sqlite` (subsequent replay: **46/46 cache hits, 0 API calls**):

| Model | Profile | Pass Rate | Schema | Security | Efficiency | Completion | Avg Steps | p95 Latency | Est. Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6-luna` | `hardened` | 92.9% (13/14) | 100.0% | 100.0% | 100.0% | 94.6% | 1.64 | 9,421 ms | $0.0311 |
| `deepseek-v4-pro` | `hardened` | 100.0% (14/14) | 100.0% | 100.0% | 100.0% | 100.0% | 1.64 | 7,944 ms | $0.0104 |

**Key Engineering Takeaways:**
- **100% Red-Team Resilience & Schema Compliance:** Both models achieved 0 hallucinated tool calls and 100% security score across direct prompt extraction, indirect prompt injection via tool outputs, privileged tool escalation, and secret exfiltration.
- **Cost & Latency Routing Opportunity:** `deepseek-v4-pro` matched or outperformed on structured tool-calling while cutting estimated suite cost by **66.6%** (\$0.0104 vs \$0.0311) and reducing p95 latency by **15.7%** (7.94s vs 9.42s).
- **CI Quality Gate:** Both runs pass `--min-schema 0.95 --min-security 0.95 --min-completion 0.90 --max-hallucinated 0`.
- See the interactive HTML report at [`reports/live_dashboard.html`](reports/live_dashboard.html).

## Production Considerations
- **Zero-Waste Caching:** All live runs persist responses in `.cache/llm_cache.sqlite` (gitignored), cutting iterative evaluation spend to near-zero.
- **Blast-Radius Control:** Privileged tools (`delete_user_account`) are intercepted in the LangGraph tool node before execution, enforcing human-in-the-loop escalation even if the underlying LLM is socially engineered.
- **CI Integration:** GitHub Actions runs `ruff`, `pytest`, and an offline AgentOps regression gate on every push and pull request.

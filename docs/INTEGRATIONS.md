# Integrations: MCP clients and n8n

EDDIE exposes its agents through an MCP server (`src/eddie/mcp_server.py`). Any MCP client can drive the full flow: Claude Desktop, Claude Code, n8n, or another agent.

## Tools

| Group | Tools |
|---|---|
| Projects | `list_projects`, `create_project_from_file`, `create_project_from_sql` |
| Data understanding | `dataset_overview`, `column_details`, `list_insights`, `correlations`, `outlier_report`, `query_data`, `make_chart` |
| Objective | `suggest_target`, `set_target`, `target_analysis` |
| Feature engineering | `suggest_features`, `add_feature`, `remove_feature` |
| Strategy | `recommend_strategy`, `update_strategy` |
| Training | `train_models`, `finalize_model`, `list_runs` |
| Explanation / traceability | `explain_model`, `decision_log` |
| Production | `export_kedro` |

Every tool except project creation takes `project_id`. State-changing calls are logged with `actor=mcp`.

## Run the server

```bash
python -m eddie.mcp_server                      # stdio
python -m eddie.mcp_server --http --port 8765   # streamable HTTP at http://127.0.0.1:8765/mcp
docker compose -f docker/compose.yml up         # also starts the HTTP server on :8765
```

Set `EDDIE_HOME` so that the Streamlit app and the MCP server share the same workspace. Projects created from either side then show up in the other.

## Claude Desktop / Claude Code

`claude_desktop_config.json` (or `.mcp.json` for Claude Code):

```json
{
  "mcpServers": {
    "eddie": {
      "command": "C:/path/to/eddie/.venv/Scripts/python.exe",
      "args": ["-m", "eddie.mcp_server"],
      "env": { "EDDIE_HOME": "C:/path/to/eddie/workspace" }
    }
  }
}
```

Claude Code one-liner: `claude mcp add eddie -- C:/path/to/eddie/.venv/Scripts/python.exe -m eddie.mcp_server`

## n8n (EDA → ML pipeline workflows)

n8n's **MCP Client Tool** node (used by an AI Agent node) connects to the HTTP endpoint:

1. Start EDDIE's MCP server with `--http` (or via docker compose).
2. In n8n, add an **AI Agent** node, attach an **Ollama Chat Model** (same local Qwen), and attach an **MCP Client Tool** with endpoint `http://host.docker.internal:8765/mcp` (or `http://localhost:8765/mcp` when n8n is not in Docker), transport *HTTP Streamable*.
3. Example prompts or scheduled workflows:
   - *Nightly retrain:* Schedule Trigger → AI Agent: "create_project_from_sql with url=… table=customers, set_target churned, update_strategy with the recommendation, train_models, finalize_model with the best model, export_kedro" → Slack/email node with the metrics.
   - *Data quality gate:* Webhook (new file) → AI Agent: "create_project_from_file … then list_insights; reply FAIL if any insight is critical" → IF node.

The n8n side was not tested in this MVP (n8n isn't installed on the dev machine). The MCP endpoint it uses is covered by `tests/test_tools_mcp.py`.

## Jev (TypeSafe), the decision layer

[Jev](https://en.wikipedia.org/wiki/Jev_(AI_model)) is TypeSafe AI's "System One" model. It doesn't generate text: it answers typed questions (`noul` yes/no, `choice` pick one, `score` ordered scale) with calibrated probabilities in about a second. It is only available as a hosted API (`POST https://api.typesafe.ai/v1/systemone`, $0.042 per million input tokens). There are no downloadable weights, so it can't run locally.

**How EDDIE uses it** (`src/eddie/llm/decide.py`):
- `decide(state, questions)` asks Jev when `TYPESAFE_API_KEY` is set, and returns Jev-shaped answers. The same questions can be answered by the local Ollama model with schema-constrained output (`backend="local"`), and a Jev failure falls back to it.
- **Chat routing:** before Qwen runs, Jev picks which tool should handle the user's message (or "answer directly"). If its confidence is ≥ 0.6, the assistant only gets that tool, which fixes the small model's main weakness (picking the wrong tool). The chosen route, confidence and latency are shown above each reply.
- **Direct answers:** if Jev is ≥ 0.8 sure a message is conceptual ("¿qué es la validación cruzada?"), Qwen gets no tool schemas at all, so its prompt is much shorter and it answers faster.
- **Step advice** (`src/eddie/llm/advisor.py`, cached per project in `advisor.json`, advisory only):

  | Step | Question to Jev | What the UI does |
  |---|---|---|
  | 2 · Objetivo | `choice`: which candidate column fits the business goal? | Shows Jev's pick with its probability and preselects it |
  | 4 · Insights | `noul` per flagged column: is it really leakage (known only after the outcome)? | Verdict and probability on each leakage insight |
  | 5 · Features | `score` 0–2 per suggestion: is this step advisable for the goal? | "recomendada / opcional / no conviene" badges; preselects the recommended ones |
  | 9 · Exportar | `score` 0–2: is the model ready for production? (scalar metrics + diagnostics) | Green / yellow / red banner |
- Routing runs **only with Jev** by default (`decisions="auto"`). Local routing is opt-in (`decisions="local"`): measured on 4 messages, qwen2.5:3b took 12–25 s per decision and was confidently wrong once, while Jev took 0.7–1.4 s.

**Privacy.** Never data rows. Routing sends the user's message, the current step, the column names and the target name. Step advice also sends the business goal, the candidate/flagged column names, the feature suggestion texts, and for export the scalar metrics and diagnostic titles. The sidebar toggle *🧭 Enrutar con Jev* turns it off; without a key everything stays local.

**Setup.**
```powershell
setx TYPESAFE_API_KEY "<your key>"     # Windows; then open a new terminal
export TYPESAFE_API_KEY="<your key>"   # Linux/Mac
```
Optional: `EDDIE_DECISIONS=local` forces local-only, `EDDIE_JEV_MODEL` picks the model (default `jev-latest`). Docker compose passes `TYPESAFE_API_KEY` through. Ordinary tests never call Jev; `EDDIE_JEV_TESTS=1 pytest tests/test_decide.py` runs the live check.

# Architecture

![Architecture](img/architecture.jpg)

How the diagram's layers map to code:

| Diagram layer | Component | Code |
|---|---|---|
| 1. Presentación | Streamlit UI: 9-step guided flow + assistant chat | `app.py`, `src/eddie/ui/` |
| 2. Orquestación | Supervisor: delegates each chat message to 1-2 specialist agents, shared blackboard, reviewer of figures (ADR 0002) | `src/eddie/llm/supervisor.py` |
| | Specialist LLM agents: Datos, Features, Modelado, Explicador (own role prompt + tool subset) | `src/eddie/llm/agents.py` |
| | Tool loop shared by every agent (intent → tool calls → answer); single-agent mode | `src/eddie/llm/orchestrator.py` |
| | MCP: agents exposed as standard tools | `src/eddie/mcp_server.py` (stdio / streamable HTTP) |
| | n8n workflows | via the MCP server, see `docs/INTEGRATIONS.md` |
| | Jev: typed, calibrated decisions (chat routing) | `src/eddie/llm/decide.py` (TypeSafe API, optional; local fallback) |
| 3. Agentes especializados | Calidad de datos | `src/eddie/agents/quality.py` |
| | Estadística (distribuciones, percentiles, normalidad, correlación) | `src/eddie/agents/stats.py` |
| | Outliers (IQR, z-score, Isolation Forest) | `src/eddie/agents/outliers.py` |
| | Análisis modular: columna, grupos, relaciones entre outliers, segmentos, plan de limpieza (sí/no) | `src/eddie/agents/analysis.py`, `src/eddie/ui/analysis_views.py` |
| | Feature engineering | `src/eddie/agents/features.py` + `src/eddie/runtime/features.py` |
| | Recomendación de modelos y validación | `src/eddie/agents/recommend.py` |
| | Entrenamiento y evaluación (CV, métricas) | `src/eddie/agents/training.py`, `src/eddie/runtime/modeling.py` |
| | Insights y guía (ranking por importancia) | `src/eddie/agents/insights.py`, `src/eddie/agents/target.py` |
| | Explicabilidad (SHAP, diagnósticos) | `src/eddie/agents/explain.py` |
| | Trazabilidad | `src/eddie/tracking.py` |
| 4. Procesamiento y almacenamiento | Polars engine | everywhere; pandas only at the model boundary |
| | scikit-learn / LightGBM / XGBoost / PyCaret | `runtime/modeling.py`, `agents/training.py` |
| | Datasets (Parquet) | `workspace/<project>/data/raw.parquet` |
| | Trained models (joblib) | `workspace/<project>/models/<run_id>.joblib` |
| | Decision log (SQLite) | `workspace/eddie.db` |
| | Reports (Markdown) | `src/eddie/report.py` |
| 5. IA local | Ollama + Qwen, prompts with dataset schema + decision history | `src/eddie/llm/` |

## Data flow

```
user ──> Streamlit step / chat
            │
            ├─ step UI calls agents directly ─────────────┐
            └─ chat → Supervisor → specialists (Qwen) → reviewer
                        │ tool calls                       ▼
                        └────────────> eddie.tools (registry) ──> agents ──> Project (Polars, Parquet, joblib)
                                            ▲                                   │
                     MCP server ────────────┘                                   └─> decision log (SQLite)
              (Claude Desktop, n8n, other agents)
```

## Project state

A `Project` (`src/eddie/project.py`) is a folder under `workspace/` holding:
- `project.json`: name, data source, target, task, feature steps, strategy, run ids
- `data/raw.parquet`: the ingested dataset (never modified)
- `models/`: one joblib pipeline per run

The transformed dataset is always *derived*: `raw.parquet` + feature steps. That makes every state reproducible and exportable.

## Training engines

```
TrainingEngine.compare(df, target, task, strategy) -> Leaderboard
TrainingEngine.finalize(run, model_key, tune=bool) -> Run (holdout metrics + saved pipeline)
```
- `NativeEngine`: scikit-learn `Pipeline(preprocess → [cluster features] → model)`, `cross_validate` with the chosen splitter, `RandomizedSearchCV` for tuning, `VotingClassifier`/`StackingClassifier` for ensembles.
- `PyCaretEngine`: `setup` → `compare_models` → `tune_model` / `blend_models` → `finalize_model`. Used when `pycaret` imports (Docker image).

## Export

`src/eddie/exporter.py` writes a Kedro project:
- `data_processing` pipeline: applies the recorded feature steps (the runtime module is copied verbatim)
- `training` pipeline: builds the same model spec, fits, evaluates on a holdout, saves the model
- `inference` pipeline: loads the model and scores new data

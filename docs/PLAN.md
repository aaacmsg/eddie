# EDDIE: Implementation plan

Goal: an MVP that takes a user from a raw dataset (file or database table) to an explained, exportable, production-ready model, through a guided visual UI boosted by a local LLM (Ollama + Qwen), with every decision logged.

Each milestone is one feature branch and one pull request into `main`. Status is updated in place.

| # | Milestone | Branch | Status |
|---|-----------|--------|--------|
| M0 | Scaffold, context docs, public repo | `main` (initial commit) | done |
| M1 | Core agents: ingestion (CSV/Parquet/Excel/SQL), project state, data quality, statistics, outliers, ranked insights, target suggestion, decision log | `feat/core-agents` | done (PR #1) |
| M2 | Modeling: model + validation recommendation, declarative feature engineering, training engines (native scikit-learn + PyCaret adapter), ensembles, cluster features, SHAP + diagnostics | `feat/modeling` | done (PR #2) |
| M3 | Intelligence: tool registry, Ollama/Qwen tool-calling orchestrator, MCP server | `feat/llm-mcp` | done (PR #3) |
| M4 | Streamlit guided UI (9 steps) + AI assistant chat that can run tools and draw charts | `feat/streamlit-ui` | done (PR #4) |
| M5 | Export to a production-ready Kedro project (train + inference pipelines), verified with `kedro run` | `feat/kedro-export` | done (PR #5) |
| M6 | Docker image (Python 3.11) with PyCaret engine; compose file talking to host Ollama | `feat/docker-pycaret` | done (PR #6) |
| M7 | Handoff, demo dataset, report export, polish | `docs/handoff` | done (PR #7) |

## User journey (the steps in the UI)

1. **Proyecto / Ingesta**: upload CSV / Parquet / Excel, or connect to a database (SQLAlchemy URL), browse tables, pick a table or write a query. Bundled demo datasets.
2. **Objetivo**: describe the business goal in natural language; EDDIE ranks candidate target columns and infers the task (classification / regression / clustering) and explains why.
3. **EDA**: quality (nulls, types, duplicates, constants, ID-like), distributions, percentiles, normality, outliers (IQR, z-score, Isolation Forest), correlations, target relationships. Interactive charts.
4. **Insights**: findings ranked by importance score (leakage > imbalance > missingness > ...), each with a suggested action that can be applied in one click.
5. **Feature engineering**: suggested features (date parts, log transforms, missing indicators, ratios, drops), manual builder, SQL-expression features. Declarative and replayable.
6. **Estrategia**: recommended algorithms (with reasons), validation scheme (stratified K-fold, time-series split, repeated CV...), primary metric, preprocessing, imbalance handling, ensembles, cluster-derived features, engine (native / PyCaret).
7. **Entrenamiento**: cross-validated leaderboard, tuning, blend/stack, holdout evaluation, run history comparison.
8. **Explicabilidad**: SHAP global importance and dependence, confusion matrix / ROC / residuals, diagnostics (overfitting, leakage, useless features) with "apply and retrain" actions.
9. **Exportar**: Kedro project (zip), trained model, Markdown report with insights, decisions and metrics.

The assistant chat is available on every step. It can answer questions, query the data, draw charts, and run any step's tools. Every action it takes is logged as a decision with `actor=llm`.

## Out of scope for the MVP (backlog)
- n8n workflow automation (the MCP server is the integration point; see `docs/INTEGRATIONS.md`)
- "Jev" component from the architecture diagram (meaning unclear, see the open question in `docs/HANDOFF.md`)
- Deep learning / time-series forecasting models
- Multi-user auth

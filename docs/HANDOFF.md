# Handoff

**Last session:** 2026-12-10 → 2026-12-11 (overnight, autonomous) · **State of `main`:** MVP complete, M0–M6 merged, M7 (this doc) in progress.

## What exists now

| Milestone | PR | Summary |
|---|---|---|
| M0 Scaffold | (initial commit) | Repo, plan, architecture, agreements, ADR |
| M1 Core agents | #1 | Ingestion (files + SQL), quality, stats, outliers, ranked insights (leakage first), target suggestion, project state, decision log |
| M2 Modeling | #2 | Recommendations with reasons, feature suggestions, native + PyCaret engines, ensembles, cluster features, SHAP, diagnostics |
| M3 LLM + MCP | #3 | 21-tool registry, Qwen/Ollama orchestrator, MCP server (stdio + HTTP) |
| M4 UI | #4 | Streamlit 9-step guided flow + decision log + assistant chat panel + "explain with AI" |
| M5 Kedro export | #5 | Standalone Kedro project (processing / training / inference), verified with `kedro run` |
| M6 Docker + PyCaret | #6 | Python 3.11 image with PyCaret 3.3.2; PyCaret engine tests pass in the container |
| UI polish | #8 | Fixes found by headless-browser QA, walkthrough script, screenshots |
| Threshold + chat | #9 | Decision-threshold tuning (UI, tool, prediction, export); persistent chat history |
| Jev decision layer | #10 | TypeSafe Jev routes the assistant's tool choice (optional, key-gated, local fallback); see `docs/INTEGRATIONS.md` |
| Jev step advice | #11 | Jev second opinions on Objetivo, Insights, Features and Exportar; direct answers skip tools |
| Speed | #12 | Streaming replies, model kept loaded (`EDDIE_KEEP_ALIVE`), warm-up on start, one `num_ctx` everywhere; conceptual questions: first text 33 s → 5 s with Jev |
| Time series + calibration | #13 | lag / rolling / diff features per series (past rows only), store-sales demo (RMSE 197 → 128 with lags); probability calibration with reliability curve, Brier, ECE and a diagnostic |
| Modular EDA | #15 | Analysis board per step (pin from tabs, ➕ form or the assistant), column / grouped / outlier-relations / segments analyses, cleaning plan with logged yes/no decisions; leakage-via-nulls detection |
| Woody theme | #16 | Oak sidebar, grass strip, parchment, serif headings; earthy CVD-validated chart palette in `.streamlit/config.toml` |
| Dark walnut theme + responsiveness | #17 | Dark brown/green/white theme, modern sans, CSS animations; EDA sections lazy in an `st.fragment` (warm rerun 2.3 s → 0.07 s), chat panel is a fragment, cached Ollama client/model list/feature suggestions |
| Landing site + docs | #18 | `site/` (hero, guías, documentación) published to GitHub Pages by `.github/workflows/pages.yml`; `eddie` launcher serves it on :8500 next to the app on :8501; app sidebar links back (`EDDIE_SITE_URL`) |
| Multi-agent assistant | feat/multiagent | Supervisor (rules → Jev → step owner) delegates to specialists Datos / Features / Modelado / Explicador (own prompt + tools) with a shared blackboard; reviewer checks every figure against tool results; actor `llm:<agent>`; sidebar toggle `🤝 Modo multiagente` / `EDDIE_MULTIAGENT`; MCP `ask_agent`; ADR 0002 |

Tests: `python -m pytest` → 27 passed locally (2 skipped: PyCaret needs Python ≤ 3.11; live LLM needs `EDDIE_LLM_TESTS=1`). In Docker: full suite 26 passed + `tests/test_pycaret.py` 2 passed (about 10 min).

## How to try it (5 minutes)

```bash
cd eddie
.venv/Scripts/python.exe -m streamlit run app.py     # http://localhost:8501
```
1. **Ingesta → Ejemplos → "Abandono de clientes".**
2. **Objetivo:** `churned` is suggested first → Confirmar.
3. **Insights:** the #1 finding is the planted leakage column `cancellation_reason` → "Eliminar columna". Also drop `customer_id` and `country`.
4. **Features:** apply the suggestions (date parts, ratio total/tenure, ...).
5. **Estrategia** → Guardar. **Entrenamiento** → Comparar → Entrenar y evaluar.
6. **Explicabilidad:** SHAP + diagnostics. **Exportar:** Kedro zip + report.
7. Try the right-hand chat: *"¿cuál es la tasa de abandono por tipo de contrato?"*, *"grafica monthly_charges por churned"*.

PyCaret version: `docker compose -f docker/compose.yml up --build` (Ollama must be running on the host).

## Decisions I made without you (please review)
1. **PyCaret is optional, not the core.** Your machine's Windows Smart App Control blocks every Python except the system 3.14, and PyCaret needs ≤ 3.11. So the default engine is native scikit-learn/LightGBM/XGBoost, and PyCaret runs in Docker behind the same interface (ADR 0001 §1).
2. **Kedro for the "production-ready code".** The export reuses the exact runtime modules. The holdout metric of the Kedro run equals EDDIE's.
3. **Default LLM `qwen2.5:3b`.** I compared it with `qwen3:4b` on 3 tasks. qwen3 picked the right tool 3/3 times, but each answer took about 7 min on this CPU and its "thinking" leaked into replies. qwen2.5 took about 45–130 s per answer and got 2/3 right. I added a nudge-retry and a deterministic fast path for "fija X como objetivo"; with those, the live test passes. You can switch models in the sidebar.
4. **UI in Spanish, code and docs in English.**
5. **PRs merged by me** with merge commits, so the branch history is visible. Each PR body lists how it was verified.
6. **Pinned `scikit-learn==1.7.2` locally** (newer builds have a DLL blocked by Smart App Control).

## Open questions for you
- **n8n:** documented how to connect it to the MCP server (`docs/INTEGRATIONS.md`), but not tested (n8n isn't installed). Do you want a working n8n workflow in the repo (I can run n8n in Docker)?
- Should the **UI be bilingual** (ES/EN toggle)?
- Is **CPU-only inference** the target? Replies now stream (first words in about 5–12 s once the model is warm), but a full answer still takes 20–60 s on this CPU. A GPU, or a hosted model only for non-sensitive data, would change the default.

## Not verified / known gaps
- **Visual check done with headless Chromium, not by a human.** The Chrome extension wasn't connected, so `scripts/qa_walkthrough.py` (Playwright in Docker) clicked through the whole flow, including a live chat question. I fixed what looked wrong: a clipped assistant header, numeric confusion-matrix axes, and truncated reasons on the strategy step (PR #8). Screenshots are in `docs/img/screens/`. **Please still open it yourself and tell me what feels off.**
- PyCaret engine: tested for classification and regression compare/tune/blend/finalize plus SHAP. Not tested: time-series folds and stacking with PyCaret.
- Large datasets (> 1M rows): statistics sample 20k rows, but training uses everything; there's no progress estimate.
- SHAP for SVM/KNN/ensembles uses a bounded permutation explainer (60 rows), so it's approximate.

## Suggested next steps (M8+)
1. Human UX pass in the browser; fix whatever feels clunky.
2. ~~Persist chat history~~ (done, PR #9); ~~stream LLM tokens~~ (done, PR #12).
3. ~~Decision-threshold tuning~~ (done, PR #9); ~~probability calibration~~ (done, PR #13); cost-based thresholds.
4. ~~Time-series features~~ (done, PR #13). Next: multi-step forecasting horizons and a forecast page.
5. Working n8n workflow.
6. ~~More Jev decisions~~ (done, PR #11: target pick, leakage verdict, feature advice, export readiness).
7. Optional: MLflow tracking backend in addition to SQLite.

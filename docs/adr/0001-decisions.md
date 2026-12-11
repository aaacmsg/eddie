# ADR 0001: Foundational technical decisions

Date: 2026-12-10 · Status: accepted (open to review by the project owner)

## 1. PyCaret as an optional engine, with a native scikit-learn engine as the default
**Context.** The owner asked to build on PyCaret if possible. PyCaret 3.3 supports Python <= 3.11 and pins old versions of pandas, numpy and scikit-learn. The dev machine only allows the system Python 3.14 (Windows Smart App Control blocks other interpreters).
**Decision.** A `TrainingEngine` interface with two implementations. `native` covers the same flow (compare → tune → ensemble → finalize) with scikit-learn, LightGBM and XGBoost and runs everywhere. `pycaret` is used when importable; the Docker image (Python 3.11) ships it.
**Consequence.** The app works on any Python >= 3.10. Code paths that touch pandas stay compatible with pandas 2.1 (PyCaret's pin).

## 2. Deterministic agents, LLM as interpreter
**Context.** Local models (qwen2.5:3b, qwen3:4b) are small; they hallucinate numbers and are slow on CPU.
**Decision.** All numbers come from deterministic agents. The LLM receives compact JSON tool results and explains them, chooses tools from user intent, and proposes feature expressions (validated as Polars SQL expressions, never `eval`).
**Consequence.** Reproducible, testable results; the app degrades gracefully when Ollama is down.

## 3. Kedro for the production export
**Context.** The user wants "production-ready code behind the UI".
**Decision.** Export a Kedro project with data-processing, training and inference pipelines, reusing the same runtime modules the app uses.
**Consequence.** The exported project depends only on polars, scikit-learn, lightgbm, xgboost and kedro. It does not depend on EDDIE.

## 4. Default LLM: `qwen2.5:3b`
Supports Ollama tool calling and answers fast without "thinking" output. Configurable with `EDDIE_LLM_MODEL` (for example `qwen3:4b`, or a larger Qwen if the hardware allows).

## 5. Decision log in SQLite
One `workspace/eddie.db` with `decisions` and `runs` tables. Simple, local, queryable, exportable to the report.

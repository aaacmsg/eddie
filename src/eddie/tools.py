"""Tool registry: the agents exposed as tools.

One registry, two front doors:
- the in-app assistant (Ollama/Qwen tool calling, eddie.llm.orchestrator)
- the MCP server (eddie.mcp_server) for Claude Desktop, n8n and other agents

Every tool takes the active Project as its first argument and returns a compact,
JSON-serializable dict (LLM context is small). Tools that change state log a decision
with the given actor.
"""

from __future__ import annotations

import inspect
import json
import typing
from dataclasses import dataclass
from typing import Any, Callable, Literal

import polars as pl

from eddie.agents import (analysis, explain, features, insights, outliers, quality, recommend, stats, target,
                          training)
from eddie.project import Project
from eddie.runtime.features import OPS, describe_step


@dataclass
class Tool:
    name: str
    fn: Callable
    description: str
    mutates: bool
    slow: bool = False


REGISTRY: dict[str, Tool] = {}


def tool(mutates: bool = False, slow: bool = False):
    def deco(fn):
        doc = inspect.getdoc(fn) or fn.__name__
        REGISTRY[fn.__name__] = Tool(fn.__name__, fn, doc, mutates, slow)
        return fn
    return deco


def _round(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


# =========================================================== understanding the data
@tool()
def dataset_overview(project: Project) -> dict:
    """Summary of the current modeling dataset: size, quality score, duplicates and every column with its kind and % nulls."""
    df = project.data()
    q = quality.dataset_quality(df)
    return {
        "project": project.name, "rows": q["rows"], "columns": q["columns"], "quality_score": q["quality_score"],
        "duplicate_rows": q["duplicate_rows"], "missing_pct": q["missing_pct"],
        "target": project.target, "task": project.task, "feature_steps": len(project.feature_steps),
        "column_list": [{"name": c["column"], "kind": c["kind"], "dtype": c["dtype"], "null_pct": c["null_pct"],
                         "unique": c["unique"]} for c in q["column_profile"]],
    }


@tool()
def column_details(project: Project, column: str) -> dict:
    """Statistics of one column: percentiles, skew, normality test, top categories and outliers."""
    df = project.data()
    if column not in df.columns:
        return {"error": f"Column '{column}' not found", "columns": df.columns}
    kind = quality.column_kind(df[column])
    out: dict = {"column": column, "kind": kind}
    if kind == "numeric":
        out["summary"] = stats.numeric_summary(df[column])
        o = [x for x in outliers.univariate(df.select(column)) if x["column"] == column]
        out["outliers"] = o[0] if o else None
    else:
        out["summary"] = stats.categorical_summary(df[column])
    return _round(out)


@tool()
def list_insights(project: Project, top_n: int = 8) -> dict:
    """EDA findings ranked by importance (leakage, imbalance, nulls, outliers...), each with a suggested action."""
    ins = insights.generate(project.data(), project.target, project.task)
    return {"total": len(ins), "insights": [
        {"id": i["id"], "score": i["score"], "severity": i["severity"], "title": i["title"], "detail": i["detail"],
         "action": i["action"]["label"] if i["action"] else None} for i in ins[:top_n]]}


@tool()
def correlations(project: Project, method: Literal["pearson", "spearman"] = "pearson", top_n: int = 10) -> dict:
    """Strongest correlations between numeric columns."""
    c = stats.correlations(project.data(), method=method)
    return {"method": method, "top_pairs": c["top_pairs"][:top_n]}


@tool()
def outlier_report(project: Project) -> dict:
    """Univariate outliers (IQR, z-score) per numeric column and multivariate anomalies (Isolation Forest)."""
    df = project.data()
    iso = outliers.isolation_forest(df, exclude=[project.target] if project.target else None)
    return _round({"univariate": outliers.univariate(df)[:10],
                   "isolation_forest": {k: iso.get(k) for k in ("columns", "n_scored", "n_anomalies", "pct")}})


@tool()
def query_data(project: Project, sql: str) -> dict:
    """Run a read-only SQL query (Polars SQL). Tables: `data` (modeling dataset) and `raw` (original). Returns up to 50 rows."""
    q = sql.strip().rstrip(";")
    if not q.lower().startswith(("select", "with")):
        return {"error": "Only SELECT / WITH queries are allowed"}
    try:
        ctx = pl.SQLContext(data=project.data(), raw=project.raw(), eager=True)
        res = ctx.execute(q)
    except Exception as exc:
        return {"error": f"SQL error: {exc}"[:500]}
    return {"rows": res.height, "columns": res.columns, "data": _round(res.head(50).to_dicts())}


@tool()
def make_chart(project: Project, kind: Literal["histogram", "box", "scatter", "bar", "line", "violin", "heatmap"],
               x: str = "", y: str = "", color: str = "") -> dict:
    """Draw a chart in the user's screen. histogram/box/violin need x (y optional); scatter/line need x and y; bar counts x; heatmap = correlation matrix. color groups by a column (e.g. the target)."""
    df = project.data()
    for c in (x, y, color):
        if c and c not in df.columns:
            return {"error": f"Column '{c}' not found", "columns": df.columns}
    if kind in ("scatter", "line") and not (x and y):
        return {"error": f"{kind} needs x and y"}
    if kind != "heatmap" and not x:
        return {"error": f"{kind} needs x"}
    kinds = quality.kinds_map(df.select([c for c in {x, y} if c])) if (x or y) else {}
    if kind in ("histogram", "box", "violin") and x and y and kinds.get(x) in ("categorical", "boolean") \
            and kinds.get(y) == "numeric":
        # small models often swap axes: histogram of a numeric variable grouped by a categorical one
        x, y, color = (y, "", color or x) if kind == "histogram" else (x, y, color)
    if color == "" and project.target and kind in ("histogram", "box", "violin") and project.task == "classification":
        color = project.target
    return {"chart": {"kind": kind, "x": x or None, "y": y or None, "color": color or None},
            "note": "Chart displayed to the user."}


# =========================================================== objective
@tool()
def suggest_target(project: Project, goal: str = "") -> dict:
    """Rank columns as candidate target variable and infer the task. Pass the user's business goal if known."""
    return {"candidates": target.suggest_targets(project.raw(), goal or project.goal)}


@tool(mutates=True)
def set_target(project: Project, column: str, task: Literal["classification", "regression", "clustering"],
               reason: str = "", actor: str = "llm") -> dict:
    """Set the target column and the ML task. For clustering use column=''."""
    try:
        project.set_target(column or None, task, reason, actor=actor)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"ok": True, "target": project.target, "task": project.task}


@tool()
def target_analysis(project: Project) -> dict:
    """Distribution of the target and the features most associated with it (mutual information + statistical tests)."""
    if not project.target:
        return {"error": "No target set yet"}
    df = project.data()
    return _round({"target": stats.target_summary(df, project.target, project.task),
                   "associations": stats.target_association(df, project.target, project.task)[:10]})


# =========================================================== feature engineering
@tool()
def suggest_features(project: Project) -> dict:
    """Suggested feature-engineering steps with reasons, plus the steps already applied."""
    sug = features.suggest(project.data(), project.target, project.task, project.feature_steps,
                           time_column=project.time_column)
    return {"applied": [describe_step(s) for s in project.feature_steps],
            "suggestions": [{"index": i, "description": s["description"], "reason": s["reason"], "step": s["step"]}
                            for i, s in enumerate(sug[:10])]}


@tool(mutates=True)
def add_feature(project: Project, op: str, column: str = "", columns: list[str] | None = None, a: str = "",
                b: str = "", name: str = "", expression: str = "", parts: list[str] | None = None,
                reason: str = "", actor: str = "llm") -> dict:
    """Add a feature-engineering step. op is one of: drop (columns), log1p/sqrt/square/missing_indicator/text_length/cast_categorical/datetime_parts (column), ratio/product/difference/sum (a, b), sql_expr (expression + name, e.g. expression='total_charges / tenure_months')."""
    if op not in OPS:
        return {"error": f"Unknown op. Valid: {sorted(OPS)}"}
    step: dict[str, Any] = {"op": op}
    for k, v in (("column", column), ("columns", columns), ("a", a), ("b", b), ("name", name),
                 ("expression", expression), ("parts", parts)):
        if v:
            step[k] = v
    try:
        out = project.add_feature_step(step, reason, actor=actor)
    except Exception as exc:
        return {"error": str(exc)[:400]}
    return {"ok": True, "step": describe_step(step), "columns_now": out.width}


@tool(mutates=True)
def remove_feature(project: Project, index: int, actor: str = "llm") -> dict:
    """Remove the feature step at position index (0-based)."""
    try:
        project.remove_feature_step(index, actor=actor)
    except (ValueError, IndexError) as exc:
        return {"error": str(exc)}
    return {"ok": True, "steps": [describe_step(s) for s in project.feature_steps]}


# =========================================================== strategy
@tool()
def recommend_strategy(project: Project) -> dict:
    """Recommended algorithms, validation scheme, metric, imbalance handling, cluster features and ensemble advice, with reasons."""
    if not project.task:
        return {"error": "Set the target/task first"}
    rec = recommend.recommend(project.data(), project.target, project.task, project.time_column)
    out = {k: rec[k] for k in ("task", "rows", "features", "engine", "validation", "metric") if k in rec}
    out["models"] = [{"key": m["key"], "name": m["name"], "recommended": m["recommended"], "reason": m["reason"]}
                     for m in rec["models"]]
    if "preprocessing" in rec:
        out["preprocessing"] = {k: v for k, v in rec["preprocessing"].items() if k != "segment_scan"}
    if "ensemble" in rec:
        out["ensemble"] = rec["ensemble"]["advice"]
    out["current_strategy"] = project.strategy or None
    return out


@tool(mutates=True)
def update_strategy(project: Project, models: list[str] | None = None, metric: str = "", cv_scheme: str = "",
                    folds: int = 0, fix_imbalance: bool | None = None, cluster_features: int = -1,
                    engine: str = "", calibration: str = "", reason: str = "", actor: str = "llm") -> dict:
    """Create or change the training strategy. Unset arguments keep the recommended/current value.
    calibration: 'sigmoid' or 'isotonic' to calibrate classifier probabilities, 'none' to remove it."""
    if not project.task:
        return {"error": "Set the target/task first"}
    st = dict(project.strategy) or recommend.default_strategy(
        recommend.recommend(project.data(), project.target, project.task, project.time_column))
    if models:
        st["models"] = models
    if metric:
        st["metric"] = metric
    if cv_scheme:
        st["cv_scheme"] = cv_scheme
    if folds:
        st["folds"] = folds
    if fix_imbalance is not None:
        st["fix_imbalance"] = fix_imbalance
    if cluster_features >= 0:
        st["cluster_features"] = cluster_features
    if engine:
        st["engine"] = engine
    if calibration:
        st["calibration"] = None if calibration == "none" else calibration
    project.set_strategy(st, reason, actor=actor)
    return {"ok": True, "strategy": st}


# =========================================================== training + explanation
@tool(mutates=True, slow=True)
def train_models(project: Project, actor: str = "llm") -> dict:
    """Compare the strategy's models with cross-validation and return the leaderboard (may take minutes)."""
    if not project.strategy:
        update_strategy(project, actor=actor)
    try:
        board = training.compare(project, actor=actor)
    except Exception as exc:
        return {"error": str(exc)[:400]}
    adv = recommend.compare_advice(board, project.strategy["metric"]) if project.task != "clustering" else None
    return {"metric": project.strategy["metric"], "leaderboard": [
        {k: r.get(k) for k in ("model_key", "model_name", "cv_score", "cv_std", "train_score", "k", "error")}
        for r in board], "ensemble_advice": adv}


@tool(mutates=True, slow=True)
def finalize_model(project: Project, model_key: str, tune: bool = False, ensemble_members: list[str] | None = None,
                   k: int = 0) -> dict:
    """Train the chosen model (optionally tuned) and evaluate it on the holdout. Use model_key='ensemble' with ensemble_members to blend; k for clustering."""
    try:
        run = training.finalize(project, model_key, tune=tune, members=ensemble_members, k=k or None)
    except Exception as exc:
        return {"error": str(exc)[:400]}
    return _round({"run_id": run["run_id"], "model": run["model_name"], "metric": run["primary_metric"],
                   "cv_score": run["cv_score"], "holdout_score": run["holdout_score"],
                   "holdout_metrics": run["metrics"]["holdout"]})


@tool(slow=True)
def explain_model(project: Project, run_id: str = "") -> dict:
    """SHAP feature importance and diagnostics (overfitting, leakage, weak features) for a run (default: best run)."""
    rid = run_id or project.best_run_id
    if not rid:
        return {"error": "No trained model yet"}
    try:
        sh = explain.shap_values(rid)
    except Exception as exc:
        sh = None
        err = str(exc)
    diags = explain.diagnostics(rid, sh)
    return _round({"run_id": rid, "top_columns": sh["by_column"][:10] if sh else None,
                   "shap_error": None if sh else err,
                   "diagnostics": [{k: d[k] for k in ("severity", "title", "detail")} for d in diags]})


@tool(mutates=True)
def set_threshold(project: Project, threshold: float, run_id: str = "", actor: str = "llm") -> dict:
    """Set the decision threshold of a binary classifier (default: best run). Lower = more recall, higher = more precision."""
    rid = run_id or project.best_run_id
    if not rid:
        return {"error": "No trained model yet"}
    try:
        return training.set_threshold(project, rid, threshold, actor=actor)
    except ValueError as exc:
        return {"error": str(exc)}


@tool()
def list_runs(project: Project) -> dict:
    """All trained runs of this project with their scores (for comparing attempts)."""
    from eddie import tracking

    return {"best_run_id": project.best_run_id, "runs": [
        {k: r[k] for k in ("run_id", "ts", "engine", "model_name", "primary_metric", "cv_score", "holdout_score")}
        for r in tracking.list_runs(project.id)]}


@tool()
def decision_log(project: Project, limit: int = 15) -> dict:
    """Recent decisions taken in this project (who, what, why)."""
    from eddie import tracking

    return {"decisions": [{k: d[k] for k in ("ts", "step", "action", "actor", "rationale")}
                          for d in tracking.list_decisions(project.id, limit)]}


# =========================================================== schema + dispatch
_PY2JSON = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object"}


def _json_type(ann) -> dict:
    origin = typing.get_origin(ann)
    args = typing.get_args(ann)
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin in (list, typing.List):
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        non_null = [a for a in args if a is not type(None)]
        return _json_type(non_null[0]) if non_null else {"type": "string"}
    return {"type": _PY2JSON.get(ann, "string")}


def schema(t: Tool, hidden: tuple[str, ...] = ("project", "actor")) -> dict:
    """OpenAI/Ollama-style function schema built from the signature."""
    hints = typing.get_type_hints(t.fn)
    props, required = {}, []
    for name, p in inspect.signature(t.fn).parameters.items():
        if name in hidden:
            continue
        props[name] = _json_type(hints.get(name, str))
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {"name": t.name, "description": t.description,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


# Tools offered per UI step (small local models choose better from fewer tools)
# =========================================================== modular analysis (EDA board + cleaning)
ANALYSIS_KINDS = ("column", "grouped", "outliers", "segments", "cleaning", "chart", "query", "dataset",
                  "correlations")


def _check_cols(df, *cols):
    missing = [c for c in cols if c and c not in df.columns]
    return {"error": f"Columns not found: {missing}", "columns": df.columns} if missing else None


@tool()
def column_analysis(project: Project, column: str) -> dict:
    """Deep dive of ONE column: distribution, nulls, outliers, relation to the target (by category or
    quintile) and its cleaning recommendations. Shown to the user as a panel."""
    df = project.data()
    if err := _check_cols(df, column):
        return err
    r = analysis.column_report(df, column, project.target, project.task)
    r["recommendations"] = [{k: x[k] for k in ("id", "title", "action_label", "reason")} for x in r["recommendations"]]
    return {"analysis": {"kind": "column", "params": {"column": column}}, "result": r}


@tool()
def grouped_analysis(project: Project, by: str, columns: list[str] | None = None) -> dict:
    """Grouped analysis: size, means of numeric columns and target rate/mean per group of `by`
    (a categorical column), plus which variables differ significantly between groups (Kruskal-Wallis)."""
    df = project.data()
    if err := _check_cols(df, by, *(columns or [])):
        return err
    r = analysis.grouped(df, by, project.target, project.task, columns)
    return {"analysis": {"kind": "grouped", "params": {"by": by, "columns": columns or []}},
            "result": {"n_groups": r["n_groups"], "table": r["table"][:15], "differences": r["differences"][:8]}}


@tool()
def outlier_analysis(project: Project) -> dict:
    """Percentage of outliers (IQR) per numeric column, which columns have outliers in the same rows
    (co-occurrence, lift) and whether outliers relate to the target."""
    r = analysis.outlier_relations(project.data(), project.target, project.task)
    return {"analysis": {"kind": "outliers", "params": {}},
            "result": {k: r[k] for k in ("columns", "related_pairs", "rows_with_any_pct", "rows_with_2plus_pct")}}


@tool(slow=True)
def segment_analysis(project: Project, k: int = 0) -> dict:
    """Recommended cluster groups (KMeans on numeric columns): best number of segments by silhouette,
    what distinguishes each segment and the target per segment. k=0 picks k automatically."""
    r = analysis.segments(project.data(), project.target, project.task, k or None)
    if "error" in r:
        return r
    return {"analysis": {"kind": "segments", "params": {"k": k or None}},
            "result": {"k": r["k"], "silhouette": r["silhouette"], "verdict": r["verdict"],
                       "segments": [{x: pr.get(x) for x in ("segment", "n", "pct", "traits", "target")}
                                    for pr in r["profiles"]]}}


@tool()
def cleaning_plan(project: Project) -> dict:
    """Pending data-cleaning recommendations (impute mean/median/mode, drop columns or rows, cap
    outliers, deduplicate) with reasons and alternatives. Present them and ASK the user yes/no;
    then call decide_cleaning with their answer."""
    recs = [r for r in analysis.cleaning_plan(project.data(), project.target, project.task)
            if r["id"] not in project.cleaning]
    return {"analysis": {"kind": "cleaning", "params": {}},
            "pending": [{"id": r["id"], "severity": r["severity"], "title": r["title"],
                         "recommended": r["action_label"], "reason": r["reason"],
                         "alternatives": [a["label"] for a in r["alternatives"]]} for r in recs],
            "already_decided": len(project.cleaning)}


@tool(mutates=True)
def decide_cleaning(project: Project, recommendation_id: str, accept: bool, option: int = 0, reason: str = "",
                    actor: str = "llm") -> dict:
    """Record the USER's yes/no answer to a cleaning recommendation (only after they answered).
    accept=true applies it. option 0 = recommended action, 1.. = alternative number. Logged."""
    recs = {r["id"]: r for r in analysis.cleaning_plan(project.data(), project.target, project.task)}
    rec = recs.get(recommendation_id)
    if rec is None:
        return {"error": f"Recommendation '{recommendation_id}' not pending", "pending": list(recs)}
    if option < 0 or option > len(rec["alternatives"]):
        return {"error": f"option must be 0..{len(rec['alternatives'])}"}
    project.decide_cleaning(rec, accept, reason, option, actor=actor)
    return {"ok": True, "recommendation": rec["title"], "accepted": accept,
            "applied_steps": len(rec["steps"] if option == 0 else rec["alternatives"][option - 1]["steps"]) if accept else 0}


@tool(mutates=True)
def add_analysis(project: Project, kind: Literal["column", "grouped", "outliers", "segments", "cleaning", "chart",
                                                 "query", "dataset", "correlations"],
                 title: str = "", note: str = "", column: str = "", by: str = "", columns: list[str] | None = None,
                 k: int = 0, chart_kind: str = "", x: str = "", y: str = "", color: str = "", sql: str = "",
                 actor: str = "llm") -> dict:
    """PIN an analysis panel to the current step's board so it stays visible (use when the user asks to
    add/keep/show more analysis). column: column deep dive; grouped: by (+columns); outliers; segments (k);
    cleaning; chart (chart_kind, x, y, color); query (sql over table `data`); dataset; correlations."""
    df = project.data()
    params: dict = {}
    # small models often put the column in `columns`: accept it
    if kind == "grouped" and not by and columns:
        by, columns = columns[0], columns[1:]
    if kind == "column" and not column and (columns or by):
        column = (columns or [by])[0]
    if kind == "column":
        if err := _check_cols(df, column) or (None if column else {"error": "column required"}):
            return err
        params = {"column": column}
    elif kind == "grouped":
        if err := _check_cols(df, by, *(columns or [])) or (None if by else {"error": "by required"}):
            return err
        params = {"by": by, "columns": columns or []}
    elif kind == "segments":
        params = {"k": k or None}
    elif kind == "chart":
        res = make_chart(project, chart_kind or "histogram", x, y, color)
        if "error" in res:
            return res
        params = {"chart": res["chart"]}
    elif kind == "query":
        res = query_data(project, sql)
        if "error" in res:
            return res
        params = {"sql": sql}
    elif kind == "correlations":
        params = {"method": "spearman"}
    default_titles = {"column": f"Columna: {column}", "grouped": f"Por grupos: {by}", "outliers": "Outliers y sus relaciones",
                      "segments": "Segmentos recomendados", "cleaning": "Plan de limpieza", "chart": f"Gráfico {x} {y}".strip(),
                      "query": "Consulta", "dataset": "Resumen del dataset", "correlations": "Correlaciones"}
    mod = project.add_analysis({"kind": kind, "params": params, "title": title or default_titles[kind], "note": note},
                               actor=actor)
    return {"ok": True, "pinned": mod["title"], "id": mod["id"], "step": mod["step"],
            "note": "Panel added to the board of this step."}


@tool(mutates=True)
def remove_analysis(project: Project, analysis_id: str, actor: str = "llm") -> dict:
    """Remove a pinned analysis panel by id (see list in the project context)."""
    try:
        project.remove_analysis(analysis_id, actor=actor)
    except ValueError as exc:
        return {"error": str(exc), "pinned": [{"id": m["id"], "title": m["title"]} for m in project.analyses]}
    return {"ok": True}


_COMMON = ["dataset_overview", "query_data", "make_chart", "column_analysis", "add_analysis", "decision_log"]
STEP_TOOLS: dict[str, list[str]] = {
    "ingesta": _COMMON + ["list_insights", "suggest_target"],
    "objetivo": _COMMON + ["suggest_target", "set_target", "target_analysis"],
    "eda": _COMMON + ["grouped_analysis", "outlier_analysis", "segment_analysis", "cleaning_plan",
                      "decide_cleaning", "correlations", "target_analysis", "remove_analysis"],
    "insights": _COMMON + ["list_insights", "add_feature", "target_analysis", "cleaning_plan", "decide_cleaning"],
    "features": _COMMON + ["suggest_features", "add_feature", "remove_feature", "list_insights"],
    "estrategia": _COMMON + ["recommend_strategy", "update_strategy", "train_models"],
    "entrenamiento": _COMMON + ["train_models", "finalize_model", "list_runs", "update_strategy"],
    "explicabilidad": _COMMON + ["explain_model", "list_runs", "add_feature", "finalize_model", "set_threshold"],
    "exportar": _COMMON + ["list_runs", "explain_model"],
}


def all_schemas(step: str | None = None) -> list[dict]:
    names = STEP_TOOLS.get(step or "", list(REGISTRY))
    return [schema(REGISTRY[n]) for n in names if n in REGISTRY]


def call(name: str, project: Project, args: dict | None = None, actor: str = "llm") -> dict:
    if name not in REGISTRY:
        return {"error": f"Unknown tool '{name}'. Available: {sorted(REGISTRY)}"}
    t = REGISTRY[name]
    sig = inspect.signature(t.fn).parameters
    clean = {k: v for k, v in (args or {}).items() if k in sig and k not in ("project", "actor")}
    if "actor" in sig:
        clean["actor"] = actor
    try:
        return t.fn(project, **clean)
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # tools must never crash the chat
        return {"error": f"{type(exc).__name__}: {exc}"[:500]}


def to_json(result: dict, limit: int = 6000) -> str:
    s = json.dumps(result, default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + '..."(truncated)"'

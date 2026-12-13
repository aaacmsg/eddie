"""Explainability agent: SHAP values, grouped importances and model diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eddie import tracking
from eddie.config import RANDOM_STATE
from eddie.runtime.modeling import LOWER_IS_BETTER, MODELS

TREE_KEYS = {"dt", "rf", "et", "lightgbm", "xgboost", "hgb"}
LINEAR_KEYS = {"logreg", "linear", "ridge", "lasso", "elasticnet", "huber"}


def _original_column(feature: str, spec: dict) -> str:
    """Map a transformed feature name (e.g. 'cat__contract_mensual') back to its source column."""
    name = feature.split("__", 1)[-1]
    if name.startswith("cluster_"):
        return "cluster"
    cols = spec.get("numeric", []) + spec.get("categorical", []) + spec.get("high_cardinality", [])
    for c in sorted(cols, key=len, reverse=True):
        if name == c or name.startswith(c + "_"):
            return c
    return name


def _to_dense(Xt):
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt, dtype=float)


def shap_values(run_id: str, max_rows: int = 300) -> dict:
    import shap

    from eddie.agents.training import load_bundle

    run = tracking.get_run(run_id)
    if run is None:
        raise ValueError(f"Run '{run_id}' not found")
    if run["task"] == "clustering":
        raise ValueError("SHAP aplica a modelos supervisados")
    b = load_bundle(run)
    spec = b["spec"]
    key = spec["model_key"]
    if b.get("engine") == "pycaret":
        model = b["eval_model"]
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        Xt = b["X_eval_transformed"].iloc[:max_rows]
        names = list(Xt.columns)
        Xd = Xt.to_numpy(dtype=float)
    else:
        pipe = b["eval_pipeline"]
        X = b["X_eval"].iloc[:max_rows]
        pre = pipe[:-1]
        est = pipe.named_steps["model"]
        Xd = _to_dense(pre.transform(X))
        try:
            names = list(pre.get_feature_names_out())
        except Exception:
            names = [f"f{i}" for i in range(Xd.shape[1])]
    classes = b.get("classes")
    method = "tree"
    try:
        if key in TREE_KEYS:
            explainer = shap.TreeExplainer(est)
            sv = explainer.shap_values(Xd)
        elif key in LINEAR_KEYS:
            method = "linear"
            explainer = shap.LinearExplainer(est, Xd)
            sv = explainer.shap_values(Xd)
        else:
            raise TypeError("model-agnostic")
    except Exception:
        method = "permutation"
        # model-agnostic: keep it bounded (small background, minimal evaluations, few rows)
        bg = Xd[np.random.default_rng(RANDOM_STATE).choice(len(Xd), min(20, len(Xd)), replace=False)]
        f = (lambda d: est.predict_proba(d)[:, -1]) if hasattr(est, "predict_proba") and run["task"] == "classification" \
            else est.predict
        explainer = shap.explainers.Permutation(f, bg)
        rows = Xd[: min(60, len(Xd))]
        sv = explainer(rows, max_evals=2 * Xd.shape[1] + 1, silent=True).values
        Xd = rows
    arr = np.array(sv) if not isinstance(sv, list) else np.stack(sv, axis=-1)
    if arr.ndim == 3:
        if arr.shape[0] != Xd.shape[0]:  # (classes, n, f) layout
            arr = np.moveaxis(arr, 0, -1)
        arr = arr[:, :, -1] if arr.shape[2] == 2 else np.abs(arr).mean(axis=2)
    mean_abs = np.abs(arr).mean(axis=0)
    order = np.argsort(-mean_abs)
    features = [{"feature": names[i], "column": _original_column(names[i], spec),
                 "mean_abs_shap": round(float(mean_abs[i]), 6)} for i in order]
    grouped: dict[str, float] = {}
    for f in features:
        grouped[f["column"]] = grouped.get(f["column"], 0.0) + f["mean_abs_shap"]
    total = sum(grouped.values()) or 1.0
    by_column = sorted(({"column": c, "importance": round(v, 6), "share": round(v / total, 4)}
                        for c, v in grouped.items()), key=lambda d: -d["importance"])
    top = order[:15]
    return {
        "run_id": run_id, "method": method, "n_rows": int(arr.shape[0]),
        "explained_class": (classes[-1] if classes and len(classes) == 2 else None),
        "features": features, "by_column": by_column,
        "beeswarm": {"features": [names[i] for i in top],
                     "shap": arr[:, top].round(5).tolist(), "values": Xd[:, top].round(5).tolist()},
    }


def diagnostics(run_id: str, shap_result: dict | None = None) -> list[dict]:
    """Findings about a trained model, each with an optional 'apply and retrain' action."""
    run = tracking.get_run(run_id)
    if run is None:
        raise ValueError(f"Run '{run_id}' not found")
    out: list[dict] = []
    metric = run["primary_metric"]
    m = run["metrics"]
    hold = m.get("holdout", {})
    train = m.get("train", {})
    lower = metric in LOWER_IS_BETTER
    if run["task"] == "clustering":
        return out

    # overfitting: train vs holdout gap
    if metric in train and metric in hold:
        tr, ho = train[metric], hold[metric]
        gap = (ho - tr) / max(1e-9, abs(tr)) if lower else (tr - ho) / max(1e-9, abs(tr))
        if gap > 0.10:
            out.append({"id": "overfit", "severity": "alto",
                        "title": f"Posible sobreajuste: {metric} train={tr:.4g} vs holdout={ho:.4g}",
                        "detail": "El modelo memoriza el entrenamiento. Prueba tuning con más regularización, "
                                  "menos profundidad, o eliminar variables poco importantes.",
                        "action": {"type": "retrain", "tune": True, "label": "Re-entrenar con tuning"}})
    # suspiciously perfect
    if not lower and hold.get(metric, 0) >= 0.995 and metric in ("roc_auc", "accuracy", "f1", "pr_auc", "r2"):
        out.append({"id": "too_good", "severity": "crítico",
                    "title": f"{metric} en holdout ≈ 1.0: revisa fuga de datos",
                    "detail": "Un resultado casi perfecto suele indicar que alguna variable contiene la respuesta.",
                    "action": None})
    # cv vs holdout consistency
    if run.get("cv_score") is not None and run.get("holdout_score") is not None:
        cv, ho = run["cv_score"], run["holdout_score"]
        if abs(cv - ho) / max(1e-9, abs(cv)) > 0.1:
            out.append({"id": "unstable", "severity": "medio",
                        "title": f"CV ({cv:.4g}) y holdout ({ho:.4g}) difieren >10%",
                        "detail": "La estimación es inestable: más folds, validación repetida o más datos.",
                        "action": None})
    # baseline comparison
    others = [r for r in tracking.list_runs(run["project_id"]) if r["model_key"] == "dummy"
              and r["primary_metric"] == metric and r.get("holdout_score") is not None]
    if others and run["model_key"] != "dummy" and run.get("holdout_score") is not None:
        base = others[0]["holdout_score"]
        imp = (base - run["holdout_score"]) / max(1e-9, abs(base)) if lower else \
            (run["holdout_score"] - base) / max(1e-9, abs(base))
        if imp < 0.05:
            out.append({"id": "weak_vs_baseline", "severity": "alto",
                        "title": f"Apenas supera la línea base ({imp:.1%})",
                        "detail": "Las variables actuales explican poco del objetivo. Vuelve a feature engineering.",
                        "action": None})
    if shap_result:
        cols = shap_result["by_column"]
        if cols and cols[0]["share"] > 0.6 and len(cols) > 3:
            out.append({"id": "dominant", "severity": "alto",
                        "title": f"'{cols[0]['column']}' concentra {cols[0]['share']:.0%} de la importancia",
                        "detail": "Una sola variable domina el modelo: confirma que esté disponible al predecir "
                                  "(posible fuga) y que el modelo no sea frágil.",
                        "action": {"type": "feature_step", "label": f"Eliminar '{cols[0]['column']}' y re-entrenar",
                                   "step": {"op": "drop", "columns": [cols[0]["column"]]}}})
        weak = [c["column"] for c in cols if c["share"] < 0.005 and c["column"] != "cluster"]
        if weak and len(weak) < len(cols):
            out.append({"id": "useless", "severity": "bajo",
                        "title": f"{len(weak)} variables casi no aportan (SHAP < 0.5%)",
                        "detail": "Eliminarlas simplifica el modelo y el pipeline de producción: " + ", ".join(weak[:12]),
                        "action": {"type": "feature_step", "label": "Eliminar variables sin aporte y re-entrenar",
                                   "step": {"op": "drop", "columns": weak}}})
    cal = m.get("calibration") or {}
    if run["task"] == "classification" and cal.get("ece") is not None and run.get("engine") != "pycaret":
        method = ((run.get("spec") or {}).get("model") or {}).get("calibration")
        if cal["ece"] > 0.05 and not method:
            out.append({"id": "uncalibrated", "severity": "medio",
                        "title": f"Probabilidades poco calibradas (ECE={cal['ece']:.3f}, Brier={cal['brier']:.3f})",
                        "detail": "Las probabilidades no coinciden con la frecuencia real: un 0.8 no significa 80%. "
                                  "Importa si usarás la probabilidad para decidir (umbral, costos, priorizar). "
                                  "La calibración sigmoide corrige esto sin cambiar el ranking.",
                        "action": {"type": "strategy", "strategy": {"calibration": "sigmoid"},
                                   "label": "Calibrar y re-entrenar"}})
    if not out:
        out.append({"id": "healthy", "severity": "bajo", "title": "Sin problemas evidentes",
                    "detail": "Métricas consistentes entre CV y holdout, sin sobreajuste marcado.", "action": None})
    return out


def compare_runs(project_id: str) -> pd.DataFrame:
    rows = []
    for r in tracking.list_runs(project_id):
        rows.append({"run_id": r["run_id"], "fecha": r["ts"], "motor": r["engine"], "modelo": r["model_name"],
                     "métrica": r["primary_metric"], "cv": r["cv_score"], "holdout": r["holdout_score"],
                     "features": len(r["spec"].get("feature_steps", [])),
                     **{f"h_{k}": v for k, v in r["metrics"].get("holdout", {}).items()}})
    return pd.DataFrame(rows)


def model_family(key: str) -> str:
    return MODELS.get(key, {}).get("family", "ensemble")

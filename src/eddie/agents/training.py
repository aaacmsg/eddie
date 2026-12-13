"""Training agent: compare models with CV, tune, ensemble, evaluate on holdout, register runs.

Two engines behind one interface:
- NativeEngine: scikit-learn / LightGBM / XGBoost via eddie.runtime.modeling
- PyCaretEngine: PyCaret experiments (when pycaret is importable, e.g. the Docker image)
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import polars as pl

from eddie import tracking
from eddie.agents.quality import kinds_map
from eddie.config import RANDOM_STATE
from eddie.project import Project
from eddie.runtime import modeling as M

Progress = Callable[[int, int, str], None] | None

warnings.filterwarnings("ignore", message=".*(Precision|Recall|F-score) is ill-defined.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
EVAL_ROWS = 2000


# ------------------------------------------------------------------ data preparation
def base_spec(project: Project, df: pl.DataFrame | None = None) -> dict:
    """Column roles for the model: numeric / categorical / high-cardinality, plus exclusions."""
    df = project.data() if df is None else df
    kinds = kinds_map(df)
    ignore = set(project.strategy.get("ignore_features", []))
    spec = {"task": project.task, "target": project.target, "numeric": [], "categorical": [],
            "high_cardinality": [], "excluded": {}}
    for c, k in kinds.items():
        if c == project.target:
            continue
        if c in ignore:
            spec["excluded"][c] = "ignorada por el usuario"
        elif k == "numeric" or (k == "boolean" and df[c].dtype.is_numeric()):
            spec["numeric"].append(c)
        elif k in ("categorical", "boolean"):
            (spec["high_cardinality"] if df[c].n_unique() > 50 else spec["categorical"]).append(c)
        else:
            spec["excluded"][c] = {"id": "identificador", "text": "texto libre (usa text_length)",
                                   "datetime": "fecha (usa datetime_parts)", "constant": "constante"}.get(k, k)
    return spec


def model_spec(base: dict, model_key: str, strategy: dict, params: dict | None = None,
               members: list[str] | None = None, classes: list | None = None, y=None) -> dict:
    spec = {k: v for k, v in base.items() if k != "excluded"}
    spec["model_key"] = model_key
    spec["params"] = params or {}
    keys = members if model_key == "ensemble" else [model_key]
    spec["scale"] = any(M.MODELS[k]["scale"] for k in keys)
    if spec["task"] == "classification" and strategy.get("fix_imbalance"):
        spec["class_weight"] = "balanced"
        if classes is not None and len(classes) == 2 and y is not None:
            pos = float(np.mean(y == 1))
            spec["pos_weight"] = round((1 - pos) / max(pos, 1e-6), 4)
    if spec["task"] == "classification" and strategy.get("calibration") in M.CALIBRATION_METHODS:
        spec["calibration"] = strategy["calibration"]
    if spec["task"] != "clustering" and strategy.get("cluster_features"):
        spec["cluster_features"] = int(strategy["cluster_features"])
    if model_key == "ensemble":
        spec["ensemble"] = {"type": strategy.get("ensemble_type", "voting"), "members": members}
    return spec


def training_frame(project: Project):
    """Return (X, y, classes, base_spec, pandas df) for supervised tasks."""
    df = project.data("train")
    if project.task != "clustering":
        df = df.filter(pl.col(project.target).is_not_null())
    tcol = project.time_column
    if tcol and tcol in df.columns:
        df = df.sort(tcol)
    base = base_spec(project, df)
    cols = base["numeric"] + base["categorical"] + base["high_cardinality"]
    if not cols:
        raise ValueError("No hay variables utilizables para entrenar (revisa features excluidas).")
    keep = cols + ([project.target] if project.target else [])
    pdf = df.select(keep).to_pandas()
    X, y = M.prepare_xy(pdf, base, project.target)
    classes = None
    if project.task == "classification":
        y_str = y.astype(str)
        classes = sorted(y_str.unique().tolist())
        if project.positive_class is not None and str(project.positive_class) in classes and len(classes) == 2:
            neg = [c for c in classes if c != str(project.positive_class)][0]
            classes = [neg, str(project.positive_class)]
        y = y_str.map({c: i for i, c in enumerate(classes)}).astype(int)
    elif project.task == "regression":
        y = pd.to_numeric(y, errors="coerce").astype(float)
    return X, y, classes, base, pdf


def split(X, y, project: Project, holdout: float):
    from sklearn.model_selection import train_test_split

    if project.strategy.get("cv_scheme") == "timeseries":
        cut = int(len(X) * (1 - holdout))
        return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    strat = y if project.task == "classification" and y.value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=holdout, random_state=RANDOM_STATE, stratify=strat)


def _better(metric: str, a: float | None, b: float | None) -> bool:
    if a is None:
        return False
    if b is None:
        return True
    return a < b if metric in M.LOWER_IS_BETTER else a > b


def _sort_board(rows: list[dict], metric: str) -> list[dict]:
    lower = metric in M.LOWER_IS_BETTER
    ok = [r for r in rows if r.get("cv_score") is not None]
    bad = [r for r in rows if r.get("cv_score") is None]
    ok.sort(key=lambda r: r["cv_score"] if lower else -r["cv_score"])
    return ok + bad


# ------------------------------------------------------------------ native engine
class NativeEngine:
    name = "native"

    def compare(self, project: Project, progress: Progress = None) -> list[dict]:
        from sklearn.model_selection import cross_validate

        st = project.strategy
        X, y, classes, base, _ = training_frame(project)
        Xtr, _, ytr, _ = split(X, y, project, st.get("holdout", 0.2))
        metric = st["metric"]
        sc = M.scorers(project.task, len(classes or []))
        cv = M.make_cv(st.get("cv_scheme", "auto"), int(st.get("folds", 5)), project.task)
        rows = []
        models = [m for m in st.get("models", []) if m in M.available_models(project.task)]
        for i, key in enumerate(models):
            if progress:
                progress(i, len(models), key)
            spec = model_spec(base, key, st, classes=classes, y=ytr)
            spec.pop("calibration", None)  # ranking does not need it; applied when finalizing
            t0 = time.time()
            try:
                res = cross_validate(M.build_pipeline(spec), Xtr, ytr, cv=cv, scoring=sc, n_jobs=-1,
                                     return_train_score=True, error_score="raise")
                means = {m: round(float(M.metric_value(m, np.mean(res[f"test_{m}"]))), 5) for m in sc}
                row = {
                    "model_key": key, "model_name": M.MODELS[key]["name"], "family": M.MODELS[key]["family"],
                    "cv_score": means.get(metric), "cv_std": round(float(np.std(res[f"test_{metric}"])), 5),
                    "train_score": round(float(M.metric_value(metric, np.mean(res[f"train_{metric}"]))), 5),
                    "fit_seconds": round(time.time() - t0, 2), "metrics": means, "error": None,
                }
            except Exception as exc:  # keep comparing the other models
                row = {"model_key": key, "model_name": M.MODELS[key]["name"], "family": M.MODELS[key]["family"],
                       "cv_score": None, "cv_std": None, "train_score": None, "fit_seconds": round(time.time() - t0, 2),
                       "metrics": {}, "error": f"{type(exc).__name__}: {exc}"[:300]}
            rows.append(row)
        if progress:
            progress(len(models), len(models), "done")
        return _sort_board(rows, metric)

    def finalize(self, project: Project, model_key: str, tune: bool = False,
                 members: list[str] | None = None, progress: Progress = None) -> dict:
        from sklearn.model_selection import RandomizedSearchCV, cross_val_score

        st = project.strategy
        metric = st["metric"]
        X, y, classes, base, _ = training_frame(project)
        Xtr, Xte, ytr, yte = split(X, y, project, st.get("holdout", 0.2))
        sc = M.scorers(project.task, len(classes or []))
        cv = M.make_cv(st.get("cv_scheme", "auto"), int(st.get("folds", 5)), project.task)
        spec = model_spec(base, model_key, st, members=members, classes=classes, y=ytr)
        pipe = M.build_pipeline(spec)
        tuned_params = {}
        if progress:
            progress(0, 3, "cv / tuning")
        space = M.param_distributions(model_key) if (tune and model_key != "ensemble") else {}
        if space:
            # tune the bare model (parameter names are model__*); calibration wraps it afterwards
            bare = M.build_pipeline({k: v for k, v in spec.items() if k != "calibration"})
            search = RandomizedSearchCV(bare, space, n_iter=int(st.get("tune_iter", 20)), cv=cv,
                                        scoring=sc[metric], n_jobs=-1, random_state=RANDOM_STATE,
                                        error_score=np.nan)
            search.fit(Xtr, ytr)
            tuned_params = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                            for k, v in search.best_params_.items()}
            spec["params"] = {**spec["params"], **tuned_params}
            pipe = M.build_pipeline(spec)
            cv_score = M.metric_value(metric, float(search.best_score_))
        else:
            cv_score = M.metric_value(metric, float(np.mean(cross_val_score(pipe, Xtr, ytr, cv=cv,
                                                                            scoring=sc[metric], n_jobs=-1))))
        if progress:
            progress(1, 3, "holdout")
        pipe.fit(Xtr, ytr)
        hold = self._evaluate(pipe, Xte, yte, project.task, classes)
        train_m = self._evaluate(pipe, Xtr, ytr, project.task, classes)["metrics"]
        if progress:
            progress(2, 3, "refit on all data")
        final = M.build_pipeline(spec).fit(X, y)
        n_eval = min(EVAL_ROWS, len(Xte))
        bundle = M.make_bundle(final, spec, classes, hold["metrics"])
        bundle.update({"engine": self.name, "eval_pipeline": pipe,
                       "X_eval": Xte.iloc[:n_eval], "y_eval": yte.iloc[:n_eval]})
        return _register(project, self.name, model_key, spec, bundle, cv_score, hold, train_m, tuned_params,
                         members)

    @staticmethod
    def _evaluate(pipe, X, y, task: str, classes) -> dict:
        from sklearn.metrics import confusion_matrix, roc_curve

        pred = pipe.predict(X)
        out: dict = {}
        if task == "classification":
            proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
            out["metrics"] = M.compute_metrics(task, y, pred, proba, classes)
            out["confusion_matrix"] = confusion_matrix(y, pred, labels=list(range(len(classes)))).tolist()
            if proba is not None and len(classes) == 2:
                fpr, tpr, thr = roc_curve(y, proba[:, 1])
                idx = np.linspace(0, len(fpr) - 1, min(100, len(fpr))).astype(int)
                out["roc_curve"] = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}
                curve = M.threshold_curve(y, proba[:, 1])
                out["threshold_curve"] = curve
                out["best_f1_threshold"] = max(curve, key=lambda r: r["f1"])["threshold"]
                out["calibration"] = M.calibration_summary(y, proba[:, 1])
        else:
            out["metrics"] = M.compute_metrics(task, y, pred)
            n = min(500, len(y))
            out["residuals"] = {"y_true": np.asarray(y)[:n].round(4).tolist(),
                                "y_pred": np.asarray(pred, dtype=float)[:n].round(4).tolist()}
        return out

    # -------------------------------------------------------------- clustering
    def cluster(self, project: Project, progress: Progress = None) -> list[dict]:
        from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

        st = project.strategy
        df = project.data()
        base = base_spec(project, df)
        base["task"] = "clustering"
        pdf = df.to_pandas()
        X, _ = M.prepare_xy(pdf, base, None)
        if len(X) > 5000:
            X = X.sample(5000, random_state=RANDOM_STATE)
        k_lo, k_hi = st.get("k_range", [2, 8])
        rows = []
        keys = [m for m in st.get("models", ["kmeans"]) if m in M.available_models("clustering")]
        total = len(keys) * (k_hi - k_lo + 1)
        i = 0
        for key in keys:
            for k in range(k_lo, k_hi + 1):
                if progress:
                    progress(i, total, f"{key} k={k}")
                i += 1
                kparam = "n_components" if key == "gmm" else "n_clusters"
                spec = {**base, "model_key": key, "params": {kparam: k}, "scale": True}
                pipe = M.build_pipeline(spec)
                Xt = pipe[:-1].fit_transform(X)
                model = pipe.named_steps["model"]
                labels = model.fit_predict(Xt)
                if len(set(labels)) < 2:
                    continue
                rows.append({"model_key": key, "model_name": f"{M.MODELS[key]['name']} (k={k})", "k": k,
                             "family": "clustering",
                             "cv_score": round(float(silhouette_score(Xt, labels, sample_size=min(3000, len(Xt)),
                                                                      random_state=RANDOM_STATE)), 4),
                             "metrics": {"silhouette": None,
                                         "davies_bouldin": round(float(davies_bouldin_score(Xt, labels)), 4),
                                         "calinski_harabasz": round(float(calinski_harabasz_score(Xt, labels)), 1)},
                             "cv_std": None, "train_score": None, "fit_seconds": None, "error": None})
                rows[-1]["metrics"]["silhouette"] = rows[-1]["cv_score"]
        rows.sort(key=lambda r: -r["cv_score"])
        return rows

    def finalize_cluster(self, project: Project, model_key: str, k: int) -> dict:
        df = project.data()
        base = base_spec(project, df)
        base["task"] = "clustering"
        pdf = df.to_pandas()
        X, _ = M.prepare_xy(pdf, base, None)
        kparam = "n_components" if model_key == "gmm" else "n_clusters"
        spec = {**base, "model_key": model_key, "params": {kparam: k}, "scale": True}
        pipe = M.build_pipeline(spec)
        Xt = pipe[:-1].fit_transform(X)
        labels = pipe.named_steps["model"].fit_predict(Xt)
        from sklearn.metrics import silhouette_score

        sil = float(silhouette_score(Xt, labels, sample_size=min(3000, len(Xt)), random_state=RANDOM_STATE))
        prof = pdf.assign(cluster=labels)
        num = base["numeric"]
        profile = {
            "sizes": prof["cluster"].value_counts().sort_index().to_dict(),
            "numeric_means": prof.groupby("cluster")[num].mean().round(3).to_dict(orient="index") if num else {},
        }
        for c in base["categorical"][:6]:
            profile.setdefault("top_category", {})[c] = (
                prof.groupby("cluster")[c].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None).to_dict())
        bundle = M.make_bundle(pipe, spec, None, {"silhouette": round(sil, 4)})
        bundle.update({"engine": self.name, "labels": labels.tolist(), "profile": profile})
        hold = {"metrics": {"silhouette": round(sil, 4)}, "cluster_profile": profile}
        return _register(project, self.name, model_key, spec, bundle, sil, hold, {}, {"k": k}, None)


# ------------------------------------------------------------------ pycaret engine
_PC_IDS = {
    "classification": {"dummy": "dummy", "logreg": "lr", "nb": "nb", "knn": "knn", "svm": "rbfsvm", "dt": "dt",
                       "rf": "rf", "et": "et", "hgb": "gbc", "lightgbm": "lightgbm", "xgboost": "xgboost"},
    "regression": {"dummy": "dummy", "linear": "lr", "ridge": "ridge", "lasso": "lasso", "elasticnet": "en",
                   "huber": "huber", "knn": "knn", "svm": "svm", "dt": "dt", "rf": "rf", "et": "et",
                   "hgb": "gbr", "lightgbm": "lightgbm", "xgboost": "xgboost"},
}
_PC_METRIC = {"accuracy": "Accuracy", "roc_auc": "AUC", "f1": "F1", "precision": "Prec.", "recall": "Recall",
              "balanced_accuracy": "BalAcc", "pr_auc": "PR-AUC", "rmse": "RMSE", "mae": "MAE", "r2": "R2",
              "mape": "MAPE"}
_experiments: dict[str, object] = {}


class PyCaretEngine:
    name = "pycaret"

    def _setup(self, project: Project):
        st = project.strategy
        X, y, classes, base, _ = training_frame(project)
        data = X.copy()
        data[project.target] = y.values
        if project.task == "classification":
            from pycaret.classification import ClassificationExperiment as Exp
        else:
            from pycaret.regression import RegressionExperiment as Exp
        exp = Exp()
        fold_strategy = {"timeseries": "timeseries", "repeated": "stratifiedkfold"}.get(
            st.get("cv_scheme"), "stratifiedkfold" if project.task == "classification" else "kfold")
        kwargs = dict(data=data, target=project.target, train_size=1 - st.get("holdout", 0.2),
                      session_id=RANDOM_STATE, fold=int(st.get("folds", 5)), fold_strategy=fold_strategy,
                      numeric_features=base["numeric"], categorical_features=base["categorical"] + base["high_cardinality"],
                      normalize=True, html=False, verbose=False, n_jobs=-1)
        if fold_strategy == "timeseries":
            kwargs["data_split_shuffle"] = False
            kwargs["fold_shuffle"] = False
        if project.task == "classification":
            kwargs["fix_imbalance"] = bool(st.get("fix_imbalance"))
        exp.setup(**kwargs)
        if project.task == "classification":
            from sklearn.metrics import average_precision_score, balanced_accuracy_score

            exp.add_metric("BalAcc", "BalAcc", balanced_accuracy_score)
            if classes and len(classes) == 2:
                exp.add_metric("PR-AUC", "PR-AUC", average_precision_score, target="pred_proba")
        _experiments[project.id] = (exp, classes, base)
        return exp, classes, base

    def compare(self, project: Project, progress: Progress = None) -> list[dict]:
        st = project.strategy
        exp, classes, base = self._setup(project)
        ids = _PC_IDS[project.task]
        include = [ids[k] for k in st.get("models", []) if k in ids]
        rev = {v: k for k, v in ids.items()}
        if progress:
            progress(0, 1, "pycaret compare_models")
        sort = _PC_METRIC.get(st["metric"], "Accuracy")
        exp.compare_models(include=include, sort=sort, n_select=len(include), turbo=False, verbose=False)
        lb = exp.pull()
        rows = []
        inv = {v: k for k, v in _PC_METRIC.items()}
        for pc_id, r in lb.iterrows():
            key = rev.get(pc_id, pc_id)
            metrics = {inv[c]: round(float(r[c]), 5) for c in lb.columns if c in inv}
            rows.append({"model_key": key, "model_name": str(r.get("Model", key)),
                         "family": M.MODELS.get(key, {}).get("family", "?"),
                         "cv_score": metrics.get(st["metric"]), "cv_std": None, "train_score": None,
                         "fit_seconds": float(r.get("TT (Sec)", 0) or 0), "metrics": metrics, "error": None})
        if progress:
            progress(1, 1, "done")
        return _sort_board(rows, st["metric"])

    def finalize(self, project: Project, model_key: str, tune: bool = False,
                 members: list[str] | None = None, progress: Progress = None) -> dict:
        st = project.strategy
        exp, classes, base = _experiments.get(project.id) or self._setup(project)
        ids = _PC_IDS[project.task]
        sort = _PC_METRIC.get(st["metric"], "Accuracy")
        if model_key == "ensemble":
            models = [exp.create_model(ids[m], verbose=False) for m in members]
            model = exp.blend_models(models, verbose=False) if st.get("ensemble_type", "voting") == "voting" \
                else exp.stack_models(models, verbose=False)
        else:
            model = exp.create_model(ids[model_key], verbose=False)
            if tune:
                model = exp.tune_model(model, n_iter=int(st.get("tune_iter", 20)), optimize=sort, verbose=False)
        cv_res = exp.pull()
        inv = {v: k for k, v in _PC_METRIC.items()}
        cv_score = float(cv_res.loc["Mean", sort]) if "Mean" in cv_res.index and sort in cv_res.columns else None
        pred = exp.predict_model(model, verbose=False)
        hold_df = exp.pull()
        hold_metrics = {inv[c]: round(float(hold_df.iloc[0][c]), 5) for c in hold_df.columns if c in inv}
        X_test, y_test = exp.X_test_transformed, exp.y_test_transformed
        final = exp.finalize_model(model)
        hold = {"metrics": hold_metrics}
        if project.task == "classification":
            from sklearn.metrics import confusion_matrix

            yp = pred["prediction_label"]
            yt = pred[project.target]
            hold["confusion_matrix"] = confusion_matrix(yt, yp, labels=list(range(len(classes)))).tolist()
        else:
            n = min(500, len(pred))
            hold["residuals"] = {"y_true": pred[project.target].iloc[:n].round(4).tolist(),
                                 "y_pred": pred["prediction_label"].iloc[:n].round(4).tolist()}
        spec = model_spec(base, model_key, st, members=members)
        spec["pycaret_id"] = ids.get(model_key, "blend")
        bundle = M.make_bundle(final, spec, classes, hold_metrics)
        bundle.update({"engine": self.name, "eval_model": model, "X_eval_transformed": X_test.iloc[:EVAL_ROWS],
                       "y_eval": y_test.iloc[:EVAL_ROWS]})
        try:
            tuned = {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool))}
        except Exception:
            tuned = {}
        return _register(project, self.name, model_key, spec, bundle, cv_score, hold, {}, tuned, members)


# ------------------------------------------------------------------ registry helpers
def _register(project: Project, engine: str, model_key: str, spec: dict, bundle: dict, cv_score,
              hold: dict, train_metrics: dict, params: dict, members) -> dict:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{project.id}-{ts}-{model_key}"
    path = project.models_dir / f"{run_id}.joblib"
    bundle["feature_steps"] = list(project.feature_steps)
    bundle["target"] = project.target
    joblib.dump(bundle, path)
    metric = project.strategy.get("metric", "silhouette")
    hm = hold["metrics"].get(metric)
    name = ("Ensemble: " + " + ".join(M.MODELS[m]["name"] for m in members)) if model_key == "ensemble" \
        else M.MODELS.get(model_key, {}).get("name", model_key)
    rec = {
        "run_id": run_id, "project_id": project.id, "engine": engine, "task": project.task,
        "model_key": model_key, "model_name": name, "primary_metric": metric,
        "cv_score": None if cv_score is None else round(float(cv_score), 5),
        "holdout_score": None if hm is None else round(float(hm), 5),
        "metrics": {"holdout": hold["metrics"], "train": train_metrics,
                    **{k: v for k, v in hold.items() if k != "metrics"}},
        "spec": {"model": spec, "params": params, "members": members, "strategy": project.strategy,
                 "feature_steps": project.feature_steps},
        "artifact": str(path),
    }
    tracking.save_run(rec)
    project.run_ids.append(run_id)
    best = tracking.get_run(project.best_run_id) if project.best_run_id else None
    if best is None or _better(metric, rec["holdout_score"], best.get("holdout_score")):
        project.best_run_id = run_id
    project.save()
    project.log("entrenamiento", "train_model",
                f"{name}: {metric} CV={rec['cv_score']} holdout={rec['holdout_score']}",
                {"run_id": run_id, "engine": engine, "params": params}, actor="eddie")
    return rec


def get_engine(name: str | None = None):
    from eddie.agents.recommend import pycaret_available

    if (name or "native") == "pycaret" and pycaret_available():
        return PyCaretEngine()
    return NativeEngine()


def compare(project: Project, progress: Progress = None, actor: str = "user") -> list[dict]:
    if not project.strategy:
        raise ValueError("Define la estrategia antes de entrenar.")
    eng = get_engine(project.strategy.get("engine"))
    board = eng.cluster(project, progress) if project.task == "clustering" else eng.compare(project, progress)
    (project.dir / "leaderboard.json").write_text(json.dumps(board, default=str, ensure_ascii=False), encoding="utf-8")
    top = board[0] if board else {}
    project.log("entrenamiento", "compare_models",
                f"{len(board)} modelos comparados con {eng.name}; mejor: {top.get('model_name')} "
                f"({project.strategy.get('metric')}={top.get('cv_score')})",
                {"engine": eng.name, "leaderboard": [{k: r[k] for k in ("model_key", "cv_score")} for r in board]},
                actor=actor)
    return board


def last_leaderboard(project: Project) -> list[dict]:
    f = project.dir / "leaderboard.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def finalize(project: Project, model_key: str, tune: bool = False, members: list[str] | None = None,
             k: int | None = None, progress: Progress = None) -> dict:
    eng = get_engine(project.strategy.get("engine"))
    if project.task == "clustering":
        return NativeEngine().finalize_cluster(project, model_key, int(k or project.strategy.get("k", 4)))
    return eng.finalize(project, model_key, tune=tune, members=members, progress=progress)


def set_threshold(project: Project, run_id: str, threshold: float, actor: str = "user") -> dict:
    """Store a custom decision threshold (binary classification) in the run's bundle and spec."""
    run = tracking.get_run(run_id)
    if run is None or run["task"] != "classification":
        raise ValueError("El umbral solo aplica a clasificación binaria")
    bundle = joblib.load(run["artifact"])
    if not bundle.get("classes") or len(bundle["classes"]) != 2:
        raise ValueError("El umbral solo aplica a clasificación binaria")
    thr = round(float(threshold), 3)
    bundle["spec"]["threshold"] = thr
    joblib.dump(bundle, run["artifact"])
    run["spec"]["model"]["threshold"] = thr
    tracking.save_run(run)
    curve = {r["threshold"]: r for r in run["metrics"].get("threshold_curve", [])}
    at = curve.get(min(curve, key=lambda t: abs(t - thr))) if curve else {}
    project.log("explicabilidad", "set_threshold",
                f"Umbral de decisión = {thr} (precision={at.get('precision')}, recall={at.get('recall')})",
                {"run_id": run_id, "threshold": thr}, actor=actor)
    return {"run_id": run_id, "threshold": thr, **({k: at[k] for k in ("precision", "recall", "f1")} if at else {})}


def load_bundle(run: dict) -> dict:
    return joblib.load(run["artifact"])

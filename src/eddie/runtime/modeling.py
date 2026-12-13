"""Model-building runtime: model registry, preprocessing pipeline, CV splitters, metrics.

STANDALONE MODULE: depends only on numpy, pandas, scipy, scikit-learn and (optionally)
lightgbm / xgboost. It is copied verbatim into exported Kedro projects.

A *model spec* is a JSON-serializable dict that fully describes a pipeline:
    {
      "task": "classification" | "regression" | "clustering",
      "model_key": "lightgbm",              # or "ensemble"
      "params": {...},                       # estimator params
      "numeric": [...], "categorical": [...], "high_cardinality": [...],
      "scale": bool, "class_weight": "balanced" | None,
      "cluster_features": 0 | k,            # add KMeans cluster id/distances as features
      "ensemble": {"type": "voting" | "stacking", "members": ["lightgbm", "logreg", ...]},
    }
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42

# key: name, family, needs_scaling, classification cls, regression cls, default params, tuning space
# tuning space values: ("int", lo, hi) | ("float", lo, hi) | ("log", lo, hi) | [choices]
MODELS: dict[str, dict[str, Any]] = {
    "dummy": {"name": "Baseline (Dummy)", "family": "baseline", "scale": False,
              "clf": "sklearn.dummy.DummyClassifier", "reg": "sklearn.dummy.DummyRegressor",
              "params": {}, "space": {}},
    "logreg": {"name": "Logistic Regression", "family": "linear", "scale": True,
               "clf": "sklearn.linear_model.LogisticRegression", "reg": None,
               "params": {"max_iter": 2000}, "space": {"C": ("log", 1e-3, 1e2)}},
    "linear": {"name": "Linear Regression", "family": "linear", "scale": True, "clf": None,
               "reg": "sklearn.linear_model.LinearRegression", "params": {}, "space": {}},
    "ridge": {"name": "Ridge", "family": "linear", "scale": True, "clf": None,
              "reg": "sklearn.linear_model.Ridge", "params": {}, "space": {"alpha": ("log", 1e-3, 1e3)}},
    "lasso": {"name": "Lasso", "family": "linear", "scale": True, "clf": None,
              "reg": "sklearn.linear_model.Lasso", "params": {"max_iter": 5000},
              "space": {"alpha": ("log", 1e-4, 1e2)}},
    "elasticnet": {"name": "Elastic Net", "family": "linear", "scale": True, "clf": None,
                   "reg": "sklearn.linear_model.ElasticNet", "params": {"max_iter": 5000},
                   "space": {"alpha": ("log", 1e-4, 1e2), "l1_ratio": ("float", 0.05, 0.95)}},
    "huber": {"name": "Huber Regressor", "family": "linear", "scale": True, "clf": None,
              "reg": "sklearn.linear_model.HuberRegressor", "params": {"max_iter": 1000},
              "space": {"epsilon": ("float", 1.1, 2.0), "alpha": ("log", 1e-5, 1e-1)}},
    "nb": {"name": "Naive Bayes", "family": "probabilistic", "scale": False,
           "clf": "sklearn.naive_bayes.GaussianNB", "reg": None, "params": {}, "space": {}},
    "knn": {"name": "K-Nearest Neighbors", "family": "instance", "scale": True,
            "clf": "sklearn.neighbors.KNeighborsClassifier", "reg": "sklearn.neighbors.KNeighborsRegressor",
            "params": {}, "space": {"n_neighbors": ("int", 3, 50), "weights": ["uniform", "distance"]}},
    "svm": {"name": "Support Vector Machine (RBF)", "family": "kernel", "scale": True,
            "clf": "sklearn.svm.SVC", "reg": "sklearn.svm.SVR",
            "params": {"clf": {"probability": True}}, "space": {"C": ("log", 1e-2, 1e2), "gamma": ["scale", "auto"]}},
    "dt": {"name": "Decision Tree", "family": "tree", "scale": False,
           "clf": "sklearn.tree.DecisionTreeClassifier", "reg": "sklearn.tree.DecisionTreeRegressor",
           "params": {"random_state": RANDOM_STATE},
           "space": {"max_depth": ("int", 2, 20), "min_samples_leaf": ("int", 1, 50)}},
    "rf": {"name": "Random Forest", "family": "bagging", "scale": False,
           "clf": "sklearn.ensemble.RandomForestClassifier", "reg": "sklearn.ensemble.RandomForestRegressor",
           "params": {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": 1},
           "space": {"max_depth": [None, 6, 10, 16, 24], "min_samples_leaf": ("int", 1, 20),
                     "max_features": ["sqrt", 0.5, 0.8, 1.0]}},
    "et": {"name": "Extra Trees", "family": "bagging", "scale": False,
           "clf": "sklearn.ensemble.ExtraTreesClassifier", "reg": "sklearn.ensemble.ExtraTreesRegressor",
           "params": {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": 1},
           "space": {"max_depth": [None, 6, 10, 16, 24], "min_samples_leaf": ("int", 1, 20),
                     "max_features": ["sqrt", 0.5, 0.8, 1.0]}},
    "hgb": {"name": "Hist Gradient Boosting", "family": "boosting", "scale": False,
            "clf": "sklearn.ensemble.HistGradientBoostingClassifier",
            "reg": "sklearn.ensemble.HistGradientBoostingRegressor",
            "params": {"random_state": RANDOM_STATE},
            "space": {"learning_rate": ("log", 0.01, 0.3), "max_leaf_nodes": ("int", 8, 64),
                      "l2_regularization": ("log", 1e-4, 10.0)}},
    "lightgbm": {"name": "LightGBM", "family": "boosting", "scale": False,
                 "clf": "lightgbm.LGBMClassifier", "reg": "lightgbm.LGBMRegressor",
                 "params": {"n_estimators": 300, "learning_rate": 0.05, "random_state": RANDOM_STATE,
                            "verbose": -1, "n_jobs": 1},
                 "space": {"num_leaves": ("int", 8, 128), "learning_rate": ("log", 0.01, 0.3),
                           "min_child_samples": ("int", 5, 100), "subsample": ("float", 0.5, 1.0),
                           "subsample_freq": [1], "colsample_bytree": ("float", 0.5, 1.0),
                           "reg_lambda": ("log", 1e-3, 10.0)}},
    "xgboost": {"name": "XGBoost", "family": "boosting", "scale": False,
                "clf": "xgboost.XGBClassifier", "reg": "xgboost.XGBRegressor",
                "params": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6,
                           "random_state": RANDOM_STATE, "n_jobs": 1, "verbosity": 0},
                "space": {"max_depth": ("int", 2, 10), "learning_rate": ("log", 0.01, 0.3),
                          "subsample": ("float", 0.5, 1.0), "colsample_bytree": ("float", 0.5, 1.0),
                          "min_child_weight": ("int", 1, 20), "reg_lambda": ("log", 1e-3, 10.0)}},
    # clustering
    "kmeans": {"name": "K-Means", "family": "clustering", "scale": True, "clu": "sklearn.cluster.KMeans",
               "params": {"n_clusters": 4, "n_init": 10, "random_state": RANDOM_STATE}, "space": {}},
    "gmm": {"name": "Gaussian Mixture", "family": "clustering", "scale": True,
            "clu": "sklearn.mixture.GaussianMixture",
            "params": {"n_components": 4, "random_state": RANDOM_STATE}, "space": {}},
    "agglomerative": {"name": "Agglomerative (Ward)", "family": "clustering", "scale": True,
                      "clu": "sklearn.cluster.AgglomerativeClustering", "params": {"n_clusters": 4}, "space": {}},
}

SUPPORTS_CLASS_WEIGHT = {"logreg", "svm", "dt", "rf", "et", "hgb", "lightgbm"}

CLASSIFICATION_METRICS = ("accuracy", "balanced_accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc")
REGRESSION_METRICS = ("rmse", "mae", "r2", "mape")
LOWER_IS_BETTER = {"rmse", "mae", "mape", "log_loss"}


def available_models(task: str) -> list[str]:
    col = {"classification": "clf", "regression": "reg", "clustering": "clu"}[task]
    out = []
    for k, m in MODELS.items():
        if not m.get(col):
            continue
        mod = m[col].split(".")[0]
        if mod in ("lightgbm", "xgboost") and importlib.util.find_spec(mod) is None:
            continue
        out.append(k)
    return out


def _import(path: str):
    mod, cls = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)


def make_estimator(key: str, task: str, params: dict | None = None, class_weight: str | None = None,
                   pos_weight: float | None = None):
    m = MODELS[key]
    col = {"classification": "clf", "regression": "reg", "clustering": "clu"}[task]
    if not m.get(col):
        raise ValueError(f"Model '{key}' does not support {task}")
    defaults = {k: v for k, v in m["params"].items() if k not in ("clf", "reg")}
    defaults.update(m["params"].get(col, {}))
    defaults.update(params or {})
    if task == "classification" and class_weight and key in SUPPORTS_CLASS_WEIGHT:
        defaults.setdefault("class_weight", class_weight)
    if task == "classification" and key == "xgboost" and pos_weight:
        defaults.setdefault("scale_pos_weight", pos_weight)
    return _import(m[col])(**defaults)


def param_distributions(key: str, prefix: str = "model__") -> dict:
    out = {}
    for name, spec in MODELS[key]["space"].items():
        if isinstance(spec, list):
            out[prefix + name] = spec
        elif spec[0] == "int":
            out[prefix + name] = sps.randint(spec[1], spec[2] + 1)
        elif spec[0] == "float":
            out[prefix + name] = sps.uniform(spec[1], spec[2] - spec[1])
        elif spec[0] == "log":
            out[prefix + name] = sps.loguniform(spec[1], spec[2])
    return out


# ------------------------------------------------------------------ transformers
class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Append KMeans cluster one-hot + distances to the (preprocessed) feature matrix.

    Lets a supervised model use unsupervised segments ("cluster then boost").
    Fitted inside the pipeline, so it is refit per CV fold (no leakage).
    """

    def __init__(self, n_clusters: int = 4, random_state: int = RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import KMeans

        X = np.asarray(X, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(self.scaler_.transform(X))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Z = self.scaler_.transform(X)
        dist = self.kmeans_.transform(Z)
        onehot = np.eye(self.n_clusters)[dist.argmin(axis=1)]
        return np.hstack([X, onehot, dist])

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]
        return np.array(base + [f"cluster_{i}" for i in range(self.n_clusters)]
                        + [f"cluster_dist_{i}" for i in range(self.n_clusters)], dtype=object)

    @property
    def n_features_in_(self):
        return self.scaler_.n_features_in_


def build_preprocessor(spec: dict) -> ColumnTransformer:
    num, cat, hi = spec.get("numeric", []), spec.get("categorical", []), spec.get("high_cardinality", [])
    num_steps = [("impute", SimpleImputer(strategy=spec.get("impute_numeric", "median")))]
    if spec.get("scale"):
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), num))
    if cat:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)),
        ]), cat))
    if hi:
        hi_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                               encoded_missing_value=-1))]
        if spec.get("scale"):
            hi_steps.append(("scale", StandardScaler()))
        transformers.append(("hicard", Pipeline(hi_steps), hi))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_pipeline(spec: dict) -> Pipeline:
    task = spec["task"]
    steps: list = [("prep", build_preprocessor(spec))]
    if spec.get("cluster_features"):
        steps.append(("clusters", ClusterFeatures(int(spec["cluster_features"]))))
    cw, pw = spec.get("class_weight"), spec.get("pos_weight")
    if spec["model_key"] == "ensemble":
        ens = spec["ensemble"]
        members = [(k, make_estimator(k, task, (spec.get("member_params") or {}).get(k), cw, pw))
                   for k in ens["members"]]
        if task == "classification":
            from sklearn.ensemble import StackingClassifier, VotingClassifier

            model = (VotingClassifier(members, voting="soft") if ens.get("type", "voting") == "voting"
                     else StackingClassifier(members, cv=3))
        else:
            from sklearn.ensemble import StackingRegressor, VotingRegressor

            model = (VotingRegressor(members) if ens.get("type", "voting") == "voting"
                     else StackingRegressor(members, cv=3))
    else:
        model = make_estimator(spec["model_key"], task, spec.get("params"), cw, pw)
    if task == "classification" and spec.get("calibration") in CALIBRATION_METHODS:
        from sklearn.calibration import CalibratedClassifierCV

        # probabilities that match observed frequencies (cross-fitted, so no extra data is needed)
        model = CalibratedClassifierCV(model, method=spec["calibration"], cv=3)
    steps.append(("model", model))
    return Pipeline(steps)


CALIBRATION_METHODS = ("sigmoid", "isotonic")


def calibration_summary(y_true, proba_pos, bins: int = 10) -> dict:
    """Reliability curve (quantile bins), Brier score and expected calibration error for a binary model."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba_pos, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    pred, true, counts = [], [], []
    for b in range(max(len(edges) - 1, 1)):
        m = idx == b
        if m.any():
            pred.append(round(float(p[m].mean()), 4))
            true.append(round(float(y[m].mean()), 4))
            counts.append(int(m.sum()))
    n = max(len(p), 1)
    ece = sum(c * abs(a - b) for a, b, c in zip(pred, true, counts)) / n
    return {"prob_pred": pred, "prob_true": true, "counts": counts,
            "brier": round(float(np.mean((p - y) ** 2)), 5), "ece": round(float(ece), 5)}


# ------------------------------------------------------------------ data + CV
def prepare_xy(df: pd.DataFrame, spec: dict, target: str | None):
    cols = spec.get("numeric", []) + spec.get("categorical", []) + spec.get("high_cardinality", [])
    X = df[cols].copy()
    for c in spec.get("numeric", []):
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in spec.get("categorical", []) + spec.get("high_cardinality", []):
        X[c] = X[c].astype(str).where(X[c].notna(), np.nan).astype(object)
    y = df[target] if target else None
    return X, y


def make_cv(scheme: str, folds: int, task: str, repeats: int = 3):
    from sklearn.model_selection import (KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold,
                                         TimeSeriesSplit)

    if scheme == "timeseries":
        return TimeSeriesSplit(n_splits=folds)
    if scheme == "repeated":
        if task == "classification":
            return RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
        return RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
    if task == "classification" and scheme in ("stratified", "kfold_stratified", "auto"):
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    return KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)


def scorers(task: str, n_classes: int = 2) -> dict:
    """Name -> sklearn scoring string. Error metrics are negated by sklearn."""
    if task == "classification":
        binary = n_classes == 2
        return {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1": "f1" if binary else "f1_macro",
            "precision": "precision" if binary else "precision_macro",
            "recall": "recall" if binary else "recall_macro",
            "roc_auc": "roc_auc" if binary else "roc_auc_ovr",
            **({"pr_auc": "average_precision"} if binary else {}),
        }
    return {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2",
            "mape": "neg_mean_absolute_percentage_error"}


def metric_value(name: str, sk_value: float) -> float:
    """Convert sklearn score back to the natural metric value."""
    return -sk_value if name in LOWER_IS_BETTER else sk_value


def compute_metrics(task: str, y_true, y_pred, y_proba=None, classes=None) -> dict:
    from sklearn import metrics as M

    if task == "classification":
        binary = len(classes) == 2 if classes is not None else len(np.unique(y_true)) == 2
        avg = "binary" if binary else "macro"
        out = {
            "accuracy": M.accuracy_score(y_true, y_pred),
            "balanced_accuracy": M.balanced_accuracy_score(y_true, y_pred),
            "f1": M.f1_score(y_true, y_pred, average=avg, zero_division=0),
            "precision": M.precision_score(y_true, y_pred, average=avg, zero_division=0),
            "recall": M.recall_score(y_true, y_pred, average=avg, zero_division=0),
        }
        if y_proba is not None:
            try:
                if binary:
                    out["roc_auc"] = M.roc_auc_score(y_true, y_proba[:, 1])
                    out["pr_auc"] = M.average_precision_score(y_true, y_proba[:, 1])
                else:
                    out["roc_auc"] = M.roc_auc_score(y_true, y_proba, multi_class="ovr",
                                                     labels=list(range(y_proba.shape[1])))
                out["log_loss"] = M.log_loss(y_true, y_proba, labels=list(range(y_proba.shape[1])))
            except ValueError:
                pass
        return {k: round(float(v), 5) for k, v in out.items()}
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {
        "rmse": math.sqrt(M.mean_squared_error(y_true, y_pred)),
        "mae": M.mean_absolute_error(y_true, y_pred),
        "r2": M.r2_score(y_true, y_pred),
        "mape": M.mean_absolute_percentage_error(y_true, y_pred) if np.all(y_true != 0) else float("nan"),
    }
    return {k: round(float(v), 5) for k, v in out.items() if not math.isnan(v)}


def threshold_curve(y_true, proba_pos, steps: int = 19) -> list[dict]:
    """Precision / recall / F1 / share of positives predicted for a grid of decision thresholds."""
    from sklearn import metrics as Mt

    y_true = np.asarray(y_true)
    out = []
    for t in np.linspace(0.05, 0.95, steps):
        pred = (np.asarray(proba_pos) >= t).astype(int)
        out.append({"threshold": round(float(t), 3),
                    "precision": round(float(Mt.precision_score(y_true, pred, zero_division=0)), 4),
                    "recall": round(float(Mt.recall_score(y_true, pred, zero_division=0)), 4),
                    "f1": round(float(Mt.f1_score(y_true, pred, zero_division=0)), 4),
                    "positive_rate": round(float(pred.mean()), 4)})
    return out


# ------------------------------------------------------------------ bundle (what gets saved)
def make_bundle(pipeline, spec: dict, classes: list | None, metrics: dict | None = None) -> dict:
    return {"pipeline": pipeline, "spec": spec, "classes": classes, "metrics": metrics or {}}


def predict(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Score new data with a saved bundle. Returns prediction (+ probabilities for classification)."""
    spec, pipe = bundle["spec"], bundle["pipeline"]
    X, _ = prepare_xy(df, spec, None)
    out = pd.DataFrame(index=df.index)
    if spec["task"] == "classification":
        classes = bundle["classes"]
        proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
        thr = spec.get("threshold")
        if proba is not None and thr is not None and len(classes) == 2:
            pred = (proba[:, 1] >= float(thr)).astype(int)  # custom decision threshold
        else:
            pred = pipe.predict(X)
        out["prediction"] = [classes[int(i)] for i in pred]
        if proba is not None:
            for i, c in enumerate(classes):
                out[f"proba_{c}"] = proba[:, i]
    elif spec["task"] == "regression":
        out["prediction"] = pipe.predict(X)
    else:
        model = pipe.named_steps["model"]
        Xt = pipe[:-1].transform(X)
        out["cluster"] = model.predict(Xt) if hasattr(model, "predict") else model.fit_predict(Xt)
    return out

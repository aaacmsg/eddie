"""Recommendation agent: algorithms, validation scheme, metric, preprocessing, ensembles.

Rules are explicit and each recommendation carries a reason, so the user (and the LLM)
can understand *why* a path was chosen.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import polars as pl

from eddie.agents import stats
from eddie.agents.quality import kinds_map
from eddie.config import RANDOM_STATE
from eddie.runtime.modeling import MODELS, available_models


def pycaret_available() -> bool:
    return importlib.util.find_spec("pycaret") is not None


def _segment_structure(df: pl.DataFrame, cols: list[str]) -> dict | None:
    """Quick KMeans silhouette scan to detect natural segments."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    if len(cols) < 2 or df.height < 200:
        return None
    d = df.select(cols).with_columns(pl.all().cast(pl.Float64, strict=False))
    d = d.with_columns([pl.col(c).fill_nan(None).fill_null(pl.col(c).median()) for c in cols]).fill_null(0)
    if d.height > 3000:
        d = d.sample(3000, seed=RANDOM_STATE)
    X = StandardScaler().fit_transform(d.to_numpy())
    best = None
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE).fit_predict(X)
        s = float(silhouette_score(X, labels, sample_size=min(2000, len(X)), random_state=RANDOM_STATE))
        if best is None or s > best["silhouette"]:
            best = {"k": k, "silhouette": round(s, 3)}
    return best


def recommend(df: pl.DataFrame, target: str | None, task: str, time_column: str | None = None) -> dict:
    kinds = kinds_map(df)
    feats = {c: k for c, k in kinds.items() if c != target and k in ("numeric", "categorical", "boolean")}
    n, p = df.height, len(feats)
    numeric = [c for c, k in feats.items() if k == "numeric"]
    avail = set(available_models(task))
    rec: dict = {"task": task, "rows": n, "features": p, "engine": {
        "default": "pycaret" if pycaret_available() else "native",
        "available": ["native"] + (["pycaret"] if pycaret_available() else []),
        "reason": ("PyCaret está instalado: se usará su flujo compare/tune/blend." if pycaret_available() else
                   "Motor nativo scikit-learn/LightGBM/XGBoost (PyCaret disponible en la imagen Docker, Python 3.11)."),
    }}

    # ------------------------------------------------ clustering
    if task == "clustering":
        seg = _segment_structure(df, numeric)
        models = [
            {"key": "kmeans", "recommended": True,
             "reason": "Rápido y estándar; se elige k por silhouette."},
            {"key": "gmm", "recommended": True,
             "reason": "Clusters elípticos y asignación probabilística."},
            {"key": "agglomerative", "recommended": n <= 10000,
             "reason": "Jerárquico; útil para entender la estructura (costoso con muchas filas)."},
        ]
        rec.update({
            "models": [{**m, "name": MODELS[m["key"]]["name"], "family": "clustering"} for m in models],
            "k_range": [2, 8],
            "suggested_k": seg["k"] if seg else 4,
            "segment_scan": seg,
            "metric": {"primary": "silhouette", "others": ["davies_bouldin", "calinski_harabasz"],
                       "reason": "Silhouette mide cohesión y separación sin necesitar etiquetas."},
            "validation": {"scheme": "none", "folds": 0, "holdout": 0.0,
                           "reason": "En clustering no hay objetivo; se evalúa con métricas internas y estabilidad."},
            "preprocessing": {"scale": True, "reason": "Las distancias requieren variables escaladas."},
        })
        return rec

    # ------------------------------------------------ target facts
    ts = stats.target_summary(df.filter(pl.col(target).is_not_null()), target, task)
    minority = ts.get("minority_pct", 50.0) if task == "classification" else None
    n_classes = ts.get("n_classes", 0)
    heavy_tail = task == "regression" and abs(ts.get("skew") or 0) > 2

    # ------------------------------------------------ models
    models: list[dict] = []

    def add(key: str, recommended: bool, reason: str):
        if key in avail:
            models.append({"key": key, "name": MODELS[key]["name"], "family": MODELS[key]["family"],
                           "recommended": recommended, "reason": reason})

    add("dummy", True, "Línea base: cualquier modelo útil debe superarla claramente.")
    if task == "classification":
        add("logreg", True, "Lineal, rápida e interpretable; referencia fuerte con buen preprocesamiento.")
        add("nb", n < 2000, "Muy rápido; razonable con pocos datos.")
    else:
        add("ridge", True, "Regresión lineal regularizada: base interpretable y estable.")
        add("lasso", p > 20, "Selección automática de variables (L1) cuando hay muchas columnas.")
        add("elasticnet", False, "Mezcla L1/L2; útil con variables correlacionadas.")
        add("huber", heavy_tail, "Robusta a valores extremos del objetivo.")
        add("linear", False, "Mínimos cuadrados sin regularización (referencia).")
    add("dt", False, "Un solo árbol: muy interpretable pero inestable.")
    add("rf", True, "Bagging de árboles: robusto, poca necesidad de tuning, maneja no linealidades.")
    add("et", n < 100000, "Similar a Random Forest, más aleatorio y rápido; buena diversidad para ensambles.")
    add("lightgbm", True, "Gradient boosting: suele ser el mejor en datos tabulares; rápido con muchas filas.")
    add("xgboost", n < 200000, "Gradient boosting robusto y muy probado; buen contraste con LightGBM.")
    add("hgb", n >= 10000, "Boosting de scikit-learn optimizado para datasets grandes.")
    add("knn", n < 20000 and p < 30, "Basado en vecinos; captura estructura local con pocas variables.")
    add("svm", n < 5000, "Kernel RBF: potente con pocos datos (costoso con muchos).")

    # ------------------------------------------------ validation
    if time_column:
        val = {"scheme": "timeseries", "folds": 5, "holdout": 0.2,
               "reason": f"Los datos tienen orden temporal ('{time_column}'): se valida siempre con el pasado "
                         "prediciendo el futuro (TimeSeriesSplit) y el holdout es el periodo más reciente."}
    elif n < 500:
        val = {"scheme": "repeated", "folds": 5, "repeats": 3, "holdout": 0.2,
               "reason": "Pocos datos: K-fold repetido (5×3) reduce la varianza de la estimación."}
    elif n < 2000:
        val = {"scheme": "stratified" if task == "classification" else "kfold", "folds": 10, "holdout": 0.2,
               "reason": "Dataset mediano: 10 folds aprovechan mejor los datos."}
    elif n > 200000:
        val = {"scheme": "stratified" if task == "classification" else "kfold", "folds": 3, "holdout": 0.2,
               "reason": "Dataset grande: 3 folds bastan y ahorran tiempo."}
    else:
        val = {"scheme": "stratified" if task == "classification" else "kfold", "folds": 5, "holdout": 0.2,
               "reason": "5 folds: buen equilibrio entre sesgo, varianza y tiempo."}
    if task == "classification" and val["scheme"] != "timeseries":
        val["reason"] += " Estratificado para conservar la proporción de clases en cada fold."
    val["reason"] += " Además se reserva un 20% como holdout final que no se toca hasta el final."

    # ------------------------------------------------ metric
    if task == "classification":
        if n_classes == 2:
            if minority is not None and minority < 20:
                metric = {"primary": "pr_auc", "reason": f"Clase minoritaria = {minority}%: PR-AUC se enfoca en la clase "
                                                         "positiva y no se infla con los negativos (ROC-AUC sí)."}
            else:
                metric = {"primary": "roc_auc", "reason": "Clases razonablemente balanceadas: ROC-AUC mide la "
                                                          "capacidad de ordenar independientemente del umbral."}
        else:
            metric = ({"primary": "f1", "reason": "Multiclase desbalanceado: F1 macro pesa igual todas las clases."}
                      if minority is not None and minority < 10 else
                      {"primary": "balanced_accuracy", "reason": "Multiclase: balanced accuracy evita favorecer la clase mayoritaria."})
        metric["others"] = [m for m in ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "accuracy", "precision", "recall")
                            if m != metric["primary"] and not (m == "pr_auc" and n_classes != 2)]
    else:
        metric = ({"primary": "mae", "reason": "El objetivo tiene cola pesada: MAE es menos sensible a extremos que RMSE."}
                  if heavy_tail else
                  {"primary": "rmse", "reason": "RMSE penaliza más los errores grandes y está en las unidades del objetivo."})
        metric["others"] = [m for m in ("rmse", "mae", "r2", "mape") if m != metric["primary"]]

    # ------------------------------------------------ preprocessing / imbalance / segments
    imbalance = task == "classification" and minority is not None and minority < 20
    seg = _segment_structure(df, numeric) if n >= 500 and len(numeric) >= 3 else None
    use_clusters = bool(seg and seg["silhouette"] >= 0.35)
    prep = {
        "scale": "auto",
        "scale_reason": "Se escalan las variables solo para modelos sensibles a la escala (lineales, KNN, SVM).",
        "fix_imbalance": imbalance,
        "imbalance_reason": (f"Clase minoritaria = {minority}%: se usan pesos de clase (class_weight='balanced')."
                             if imbalance else "Clases suficientemente balanceadas."),
        "cluster_features": seg["k"] if use_clusters else 0,
        "cluster_reason": (f"Se detectaron {seg['k']} segmentos naturales (silhouette={seg['silhouette']}): agregar el "
                           "segmento como feature puede ayudar al modelo supervisado (clustering + boosting)."
                           if use_clusters else "No hay segmentos claros en las variables numéricas."),
        "segment_scan": seg,
    }
    ensemble = {
        "advice": "Después de comparar, si los 2-3 mejores modelos están a menos de ~2% entre sí y son de familias "
                  "distintas (p.ej. boosting + lineal), un ensamble (voting/stacking) suele ganar estabilidad.",
        "type": "voting",
    }
    rec.update({"models": models, "validation": val, "metric": metric, "preprocessing": prep,
                "ensemble": ensemble, "target_summary": ts})
    return rec


def default_strategy(rec: dict) -> dict:
    """Turn a recommendation into an editable strategy dict."""
    if rec["task"] == "clustering":
        return {"engine": rec["engine"]["default"], "models": [m["key"] for m in rec["models"] if m["recommended"]],
                "k_range": rec["k_range"], "metric": "silhouette", "ignore_features": []}
    return {
        "engine": rec["engine"]["default"],
        "models": [m["key"] for m in rec["models"] if m["recommended"]],
        "metric": rec["metric"]["primary"],
        "cv_scheme": rec["validation"]["scheme"],
        "folds": rec["validation"]["folds"],
        "holdout": rec["validation"]["holdout"],
        "fix_imbalance": rec["preprocessing"]["fix_imbalance"],
        "cluster_features": rec["preprocessing"]["cluster_features"],
        "ignore_features": [],
        "tune_iter": 20,
    }


def compare_advice(leaderboard: list[dict], metric: str) -> dict:
    """After training: should the user ensemble the top models?"""
    from eddie.runtime.modeling import LOWER_IS_BETTER

    real = [r for r in leaderboard if r["model_key"] not in ("dummy",) and r.get("cv_score") is not None]
    if len(real) < 2:
        return {"ensemble": False, "members": [], "reason": "No hay suficientes modelos para ensamblar."}
    top = real[:3]
    best = top[0]["cv_score"]
    rel = [abs(r["cv_score"] - best) / max(1e-9, abs(best)) for r in top]
    close = [r for r, d in zip(top, rel) if d <= 0.02]
    families = {MODELS[r["model_key"]]["family"] for r in close if r["model_key"] in MODELS}
    if len(close) >= 2 and len(families) >= 2:
        return {"ensemble": True, "members": [r["model_key"] for r in close],
                "reason": f"Los mejores modelos están a menos de 2% en {metric} y son de familias distintas "
                          f"({', '.join(sorted(families))}): un ensamble puede ser más estable."}
    if len(close) >= 2:
        return {"ensemble": False, "members": [r["model_key"] for r in close],
                "reason": "Los mejores modelos son muy parecidos y de la misma familia: ensamblarlos aporta poco; "
                          "prefiere el más simple o ajusta hiperparámetros."}
    gap = np.round(100 * rel[1], 1) if len(rel) > 1 else None
    return {"ensemble": False, "members": [top[0]["model_key"]],
            "reason": f"'{top[0]['model_name']}' gana con claridad ({gap}% sobre el segundo): ajusta sus hiperparámetros."}

"""Statistics agent: distributions, percentiles, normality, correlations, target association."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats as sps

from eddie.agents.quality import kinds_map
from eddie.config import RANDOM_STATE, SAMPLE_ROWS

PCTS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def _f(x) -> float | None:
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, 6)


def _sample(s: pl.Series | pl.DataFrame, n: int = SAMPLE_ROWS):
    return s.sample(n, seed=RANDOM_STATE) if len(s) > n else s


def numeric_summary(s: pl.Series) -> dict:
    x = s.cast(pl.Float64, strict=False).drop_nulls().drop_nans()
    if x.len() == 0:
        return {"column": s.name, "count": 0}
    arr = _sample(x).to_numpy()
    out = {
        "column": s.name,
        "count": x.len(),
        "mean": _f(x.mean()), "std": _f(x.std()),
        "min": _f(x.min()), "max": _f(x.max()),
        **{f"p{int(q * 100)}": _f(x.quantile(q, "linear")) for q in PCTS},
        "skew": _f(sps.skew(arr)) if arr.size > 2 else None,
        "kurtosis": _f(sps.kurtosis(arr)) if arr.size > 3 else None,
        "zeros_pct": _f(100 * (x == 0).mean()),
        "negatives": bool((x < 0).any()),
    }
    out["iqr"] = _f((out["p75"] or 0) - (out["p25"] or 0))
    out["normality"] = normality_test(arr)
    out["suggested_transform"] = suggest_transform(out)
    return out


def normality_test(arr: np.ndarray) -> dict:
    """D'Agostino-Pearson for n>=20 (Shapiro for small samples)."""
    arr = arr[np.isfinite(arr)]
    if arr.size < 8 or np.std(arr) == 0:
        return {"test": None, "p_value": None, "normal": None}
    if arr.size < 50:
        stat, p = sps.shapiro(arr)
        test = "shapiro"
    else:
        stat, p = sps.normaltest(arr)
        test = "dagostino"
    return {"test": test, "p_value": _f(p), "normal": bool(p > 0.05)}


def suggest_transform(summary: dict) -> str | None:
    skew = summary.get("skew")
    if skew is None or abs(skew) < 1:
        return None
    if skew > 1 and not summary.get("negatives"):
        return "log1p"
    return "yeo-johnson"


def categorical_summary(s: pl.Series, top: int = 15) -> dict:
    x = s.drop_nulls().cast(pl.String)
    n = x.len()
    if n == 0:
        return {"column": s.name, "count": 0}
    vc = x.value_counts(sort=True)
    counts = vc["count"].to_numpy()
    p = counts / counts.sum()
    entropy = float(-(p * np.log2(p)).sum())
    rare = int((p < 0.01).sum())
    return {
        "column": s.name,
        "count": n,
        "unique": int(vc.height),
        "top": [{"value": r[0], "count": int(r[1]), "pct": round(100 * r[1] / n, 2)}
                for r in vc.head(top).iter_rows()],
        "entropy": round(entropy, 4),
        "normalized_entropy": round(entropy / math.log2(vc.height), 4) if vc.height > 1 else 0.0,
        "rare_categories": rare,
        "dominant_pct": round(100 * float(p[0]), 2),
    }


def describe(df: pl.DataFrame) -> dict:
    kinds = kinds_map(df)
    num = [numeric_summary(df[c]) for c, k in kinds.items() if k == "numeric"]
    cat = [categorical_summary(df[c]) for c, k in kinds.items() if k in ("categorical", "boolean")]
    return {"numeric": num, "categorical": cat, "kinds": kinds}


def correlations(df: pl.DataFrame, method: str = "pearson", max_cols: int = 40) -> dict:
    """Correlation matrix of numeric columns (pearson or spearman)."""
    kinds = kinds_map(df)
    cols = [c for c, k in kinds.items() if k in ("numeric", "boolean") and df[c].dtype.is_numeric()][:max_cols]
    if len(cols) < 2:
        return {"columns": cols, "matrix": [], "top_pairs": []}
    sub = _sample(df.select(cols)).with_columns(pl.all().cast(pl.Float64))
    pdf = sub.to_pandas()
    mat = pdf.corr(method=method).fillna(0.0)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"a": a, "b": b, "r": round(float(mat.loc[a, b]), 4)})
    pairs.sort(key=lambda d: -abs(d["r"]))
    return {"columns": cols, "matrix": mat.round(4).values.tolist(), "top_pairs": pairs[:20]}


def cramers_v(x: pl.Series, y: pl.Series) -> float | None:
    import pandas as pd

    tab = pd.crosstab(x.to_pandas(), y.to_pandas())
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return None
    chi2 = sps.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    return float(math.sqrt((chi2 / n) / max(1, min(r - 1, k - 1))))


def target_association(df: pl.DataFrame, target: str, task: str) -> list[dict]:
    """Rank features by association with the target.

    Uses mutual information (comparable across types) plus a classic test per pair:
    ANOVA F / chi-square for classification, Pearson / Spearman / ANOVA for regression.
    """
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    kinds = kinds_map(df)
    feats = [c for c, k in kinds.items() if c != target and k in ("numeric", "categorical", "boolean")]
    if not feats:
        return []
    d = _sample(df.select(feats + [target]).filter(pl.col(target).is_not_null()))
    y = d[target]
    X_parts, discrete = [], []
    for c in feats:
        s = d[c]
        if kinds[c] == "numeric":
            v = s.cast(pl.Float64, strict=False)
            med = v.median()
            X_parts.append(v.fill_null(med if med is not None else 0).fill_nan(med or 0).to_numpy())
            discrete.append(False)
        else:
            codes = s.cast(pl.String).fill_null("__nan__").cast(pl.Categorical).to_physical()
            X_parts.append(codes.to_numpy().astype(float))
            discrete.append(True)
    X = np.column_stack(X_parts)
    if task == "classification":
        yv = y.cast(pl.String).cast(pl.Categorical).to_physical().to_numpy()
        mi = mutual_info_classif(X, yv, discrete_features=discrete, random_state=RANDOM_STATE)
    else:
        yv = y.cast(pl.Float64, strict=False).to_numpy()
        mi = mutual_info_regression(X, yv, discrete_features=discrete, random_state=RANDOM_STATE)

    out = []
    for i, c in enumerate(feats):
        rec = {"feature": c, "kind": kinds[c], "mutual_info": round(float(mi[i]), 5)}
        try:
            if task == "classification":
                if kinds[c] == "numeric":
                    groups = [X[yv == g, i] for g in np.unique(yv)]
                    groups = [g for g in groups if g.size > 1]
                    f, p = sps.f_oneway(*groups) if len(groups) > 1 else (np.nan, np.nan)
                    rec.update(test="anova_f", stat=_f(f), p_value=_f(p))
                else:
                    v = cramers_v(d[c].cast(pl.String).fill_null("__nan__"), y.cast(pl.String))
                    rec.update(test="cramers_v", stat=_f(v), p_value=None)
            else:
                if kinds[c] == "numeric":
                    r, p = sps.spearmanr(X[:, i], yv, nan_policy="omit")
                    rec.update(test="spearman", stat=_f(r), p_value=_f(p))
                else:
                    groups = [yv[X[:, i] == g] for g in np.unique(X[:, i])]
                    groups = [g[np.isfinite(g)] for g in groups if g.size > 1]
                    f, p = sps.f_oneway(*groups) if len(groups) > 1 else (np.nan, np.nan)
                    rec.update(test="anova_f", stat=_f(f), p_value=_f(p))
        except Exception:
            rec.update(test=None, stat=None, p_value=None)
        out.append(rec)
    out.sort(key=lambda r: -r["mutual_info"])
    return out


def target_summary(df: pl.DataFrame, target: str, task: str) -> dict:
    y = df[target]
    if task == "classification":
        vc = y.cast(pl.String).value_counts(sort=True)
        n = int(vc["count"].sum())
        classes = [{"class": r[0], "count": int(r[1]), "pct": round(100 * r[1] / n, 2)} for r in vc.iter_rows()]
        minority = min(c["pct"] for c in classes) if classes else 0
        return {"task": task, "n_classes": len(classes), "classes": classes,
                "minority_pct": minority, "imbalance_ratio": round(classes[0]["count"] / max(1, classes[-1]["count"]), 2),
                "nulls": int(y.null_count())}
    return {"task": task, **numeric_summary(y), "nulls": int(y.null_count())}

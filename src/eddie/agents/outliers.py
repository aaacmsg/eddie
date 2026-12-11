"""Outlier agent: univariate IQR and z-score, multivariate Isolation Forest."""

from __future__ import annotations

import numpy as np
import polars as pl

from eddie.agents.quality import kinds_map
from eddie.config import RANDOM_STATE, SAMPLE_ROWS


def univariate(df: pl.DataFrame, k: float = 1.5, z: float = 3.0) -> list[dict]:
    kinds = kinds_map(df)
    out = []
    for c, kind in kinds.items():
        if kind != "numeric":
            continue
        x = df[c].cast(pl.Float64, strict=False).drop_nulls().drop_nans()
        n = x.len()
        if n < 5:
            continue
        q1, q3 = x.quantile(0.25, "linear"), x.quantile(0.75, "linear")
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        iqr_n = int(((x < lo) | (x > hi)).sum()) if iqr > 0 else 0
        std = x.std() or 0.0
        z_n = int((((x - x.mean()) / std).abs() > z).sum()) if std > 0 else 0
        out.append({
            "column": c,
            "iqr_lower": round(lo, 6), "iqr_upper": round(hi, 6),
            "iqr_outliers": iqr_n, "iqr_pct": round(100 * iqr_n / n, 2),
            "z_outliers": z_n, "z_pct": round(100 * z_n / n, 2),
            "min": round(float(x.min()), 6), "max": round(float(x.max()), 6),
        })
    out.sort(key=lambda r: -r["iqr_pct"])
    return out


def isolation_forest(df: pl.DataFrame, contamination: float | str = "auto",
                     exclude: list[str] | None = None) -> dict:
    """Multivariate anomaly scores over numeric columns (median-imputed)."""
    from sklearn.ensemble import IsolationForest

    kinds = kinds_map(df)
    cols = [c for c, k in kinds.items() if k == "numeric" and c not in (exclude or [])]
    if len(cols) < 2 or df.height < 20:
        return {"columns": cols, "n_anomalies": 0, "pct": 0.0, "row_index": [], "scores": []}
    d = df.select(cols).with_row_index("__row")
    if d.height > SAMPLE_ROWS:
        d = d.sample(SAMPLE_ROWS, seed=RANDOM_STATE)
    X = d.select(cols).with_columns(pl.all().cast(pl.Float64, strict=False))
    X = X.with_columns([pl.col(c).fill_nan(None).fill_null(pl.col(c).median()) for c in cols]).fill_null(0)
    model = IsolationForest(contamination=contamination, random_state=RANDOM_STATE, n_estimators=200)
    labels = model.fit_predict(X.to_numpy())
    scores = -model.score_samples(X.to_numpy())
    idx = d["__row"].to_numpy()
    anomalous = idx[labels == -1]
    order = np.argsort(-scores)[:50]
    return {
        "columns": cols,
        "n_scored": int(d.height),
        "n_anomalies": int((labels == -1).sum()),
        "pct": round(100 * float((labels == -1).mean()), 2),
        "top_rows": [{"row": int(idx[i]), "score": round(float(scores[i]), 4)} for i in order],
        "row_index": anomalous.tolist()[:5000],
    }

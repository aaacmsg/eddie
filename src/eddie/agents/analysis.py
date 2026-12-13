"""Analysis agent: on-demand EDA modules (column deep dive, grouped analysis, outlier relations,
segments) and a cleaning plan whose recommendations the user accepts or rejects one by one.

All functions are deterministic and return JSON-friendly dicts, so the same result feeds the UI,
the assistant (tools) and the MCP server.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from eddie.agents import stats
from eddie.agents.quality import kinds_map
from eddie.config import RANDOM_STATE, SAMPLE_ROWS


def _r(x, nd=4):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def numeric_columns(df: pl.DataFrame, target: str | None = None) -> list[str]:
    return [c for c, k in kinds_map(df).items() if k == "numeric" and c != target]


def _num(df: pl.DataFrame, c: str) -> pl.Series:
    return df[c].cast(pl.Float64, strict=False).fill_nan(None)


def _positive(df: pl.DataFrame, target: str) -> tuple[str, pl.Expr]:
    """(positive class label, expression that is 1.0 for the positive class)."""
    classes = sorted(df[target].drop_nulls().cast(pl.String).unique().to_list())
    pos = classes[-1] if classes else ""
    return pos, (pl.col(target).cast(pl.String) == pos).cast(pl.Float64)


def iqr_bounds(s: pl.Series, k: float = 1.5) -> tuple[float, float] | None:
    x = s.drop_nulls()
    if x.len() < 5:
        return None
    q1, q3 = x.quantile(0.25, "linear"), x.quantile(0.75, "linear")
    iqr = q3 - q1
    if iqr is None or iqr <= 0:
        return None
    return float(q1 - k * iqr), float(q3 + k * iqr)


def _outlier_mask(df: pl.DataFrame, c: str) -> tuple[np.ndarray, tuple[float, float] | None]:
    s = _num(df, c)
    b = iqr_bounds(s)
    if b is None:
        return np.zeros(df.height, dtype=bool), None
    v = s.to_numpy()
    with np.errstate(invalid="ignore"):
        m = (v < b[0]) | (v > b[1])
    return np.nan_to_num(m, nan=False).astype(bool), b


# ------------------------------------------------------------------ dataset
def dataset_summary(df: pl.DataFrame, target: str | None = None) -> dict:
    kinds = kinds_map(df)
    nulls = {c: df[c].null_count() for c in df.columns}
    rows_with_null = int(df.select(pl.any_horizontal(pl.all().is_null())).to_series().sum()) if df.width else 0
    return {
        "rows": df.height, "columns": df.width,
        "kinds": {k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))},
        "cells_missing_pct": _r(100 * sum(nulls.values()) / max(1, df.height * df.width), 2),
        "rows_with_missing_pct": _r(100 * rows_with_null / max(1, df.height), 2),
        "duplicate_rows": int(df.is_duplicated().sum()),
        "memory_mb": _r(df.estimated_size("mb"), 2),
        "target": target,
    }


# ------------------------------------------------------------------ column deep dive
def column_report(df: pl.DataFrame, column: str, target: str | None = None, task: str | None = None) -> dict:
    if column not in df.columns:
        raise ValueError(f"Columna '{column}' no existe")
    kind = kinds_map(df.select(column))[column]
    s = df[column]
    out: dict = {"column": column, "kind": kind, "dtype": str(s.dtype), "rows": df.height,
                 "nulls": s.null_count(), "null_pct": _r(100 * s.null_count() / max(1, df.height), 2),
                 "unique": s.n_unique()}
    if kind == "numeric":
        out["summary"] = stats.numeric_summary(s)
        mask, b = _outlier_mask(df, column)
        out["outliers"] = {"n": int(mask.sum()), "pct": _r(100 * mask.mean(), 2),
                           "lower": _r(b[0]) if b else None, "upper": _r(b[1]) if b else None}
    else:
        out["summary"] = stats.categorical_summary(s)
    if target and column != target and target in df.columns and task in ("classification", "regression"):
        out["target_relation"] = _target_relation(df, column, kind, target, task)
    if out["nulls"] and target and column != target and task in ("classification", "regression"):
        out["null_vs_target"] = _null_vs_target(df, column, target, task)
    out["recommendations"] = [r for r in cleaning_plan(df, target, task) if r["column"] == column]
    return out


def _target_relation(df, column, kind, target, task) -> dict:
    d = df.filter(pl.col(target).is_not_null())
    if kind == "numeric":
        x = _num(d, column)
        bins = d.with_columns(x.alias("__x")).filter(pl.col("__x").is_not_null())
        if bins.height < 10:
            return {}
        qs = sorted(set(bins["__x"].quantile(q, "linear") for q in (0.2, 0.4, 0.6, 0.8)))
        bins = bins.with_columns(pl.col("__x").cut(qs).cast(pl.String).alias("__bin"))
        grp = "__bin"
    else:
        bins = d.with_columns(pl.col(column).cast(pl.String).fill_null("(nulo)").alias("__bin"))
        grp = "__bin"
    if task == "classification":
        pos, y = _positive(d, target)
        t = (bins.with_columns(y.alias("__y")).group_by(grp)
             .agg(pl.len().alias("n"), pl.col("__y").mean().alias("rate")).sort("n", descending=True).head(25))
        rows = [{"group": r[grp], "n": r["n"], "target_rate": _r(r["rate"])} for r in t.iter_rows(named=True)]
        overall = float(d.select(y.mean()).item())
        spread = max((r["target_rate"] or 0) for r in rows) - min((r["target_rate"] or 0) for r in rows) if rows else 0
        res = {"positive_class": pos, "overall_rate": _r(overall), "by_group": rows, "spread": _r(spread)}
    else:
        yv = pl.col(target).cast(pl.Float64, strict=False)
        t = (bins.group_by(grp).agg(pl.len().alias("n"), yv.mean().alias("mean")).sort("n", descending=True).head(25))
        rows = [{"group": r[grp], "n": r["n"], "target_mean": _r(r["mean"])} for r in t.iter_rows(named=True)]
        res = {"overall_mean": _r(d[target].cast(pl.Float64, strict=False).mean()), "by_group": rows}
    if kind == "numeric":
        a = d.select(pl.corr(pl.col(column).cast(pl.Float64, strict=False),
                             pl.col(target).cast(pl.Float64, strict=False) if task == "regression"
                             else _positive(d, target)[1], method="spearman")).item()
        res["spearman"] = _r(a)
    return res


def _null_vs_target(df, column, target, task) -> dict:
    d = df.filter(pl.col(target).is_not_null())
    isnull = pl.col(column).is_null()
    if task == "classification":
        _, y = _positive(d, target)
        r = d.select(y.filter(isnull).mean().alias("a"), y.filter(~isnull).mean().alias("b")).row(0)
        return {"rate_when_null": _r(r[0]), "rate_when_present": _r(r[1]),
                "informative": r[0] is not None and r[1] is not None and abs(r[0] - r[1]) > 0.05}
    yv = pl.col(target).cast(pl.Float64, strict=False)
    r = d.select(yv.filter(isnull).mean(), yv.filter(~isnull).mean(), yv.std()).row(0)
    return {"mean_when_null": _r(r[0]), "mean_when_present": _r(r[1]),
            "informative": None not in r and r[2] and abs(r[0] - r[1]) / r[2] > 0.2}


# ------------------------------------------------------------------ grouped analysis
def grouped(df: pl.DataFrame, by: str | list[str], target: str | None = None, task: str | None = None,
            columns: list[str] | None = None, max_groups: int = 30) -> dict:
    """Per-group size, means and target, plus the variables that differ most between groups."""
    from scipy.stats import kruskal

    by = [by] if isinstance(by, str) else list(by)
    for b in by:
        if b not in df.columns:
            raise ValueError(f"Columna '{b}' no existe")
    num = [c for c in (columns or numeric_columns(df, target)) if c in df.columns and c not in by][:12]
    d = df.with_columns([pl.col(b).cast(pl.String).fill_null("(nulo)") for b in by])
    aggs = [pl.len().alias("n")] + [pl.col(c).cast(pl.Float64, strict=False).mean().alias(c) for c in num]
    if target and task == "classification":
        pos, y = _positive(d, target)
        aggs.append(y.mean().alias(f"tasa_{target}={pos}"))
    elif target and task == "regression":
        aggs.append(pl.col(target).cast(pl.Float64, strict=False).mean().alias(f"media_{target}"))
    t = d.group_by(by).agg(aggs).sort("n", descending=True)
    n_groups = t.height
    t = t.head(max_groups).with_columns((100 * pl.col("n") / df.height).round(2).alias("pct"))
    table = [{k: _r(v) if isinstance(v, float) else v for k, v in r.items()} for r in t.iter_rows(named=True)]
    diffs = []
    s = d if d.height <= SAMPLE_ROWS else d.sample(SAMPLE_ROWS, seed=RANDOM_STATE)
    keys = s.select(pl.concat_str([pl.col(b) for b in by], separator=" | ")).to_series()
    top = set(t.select(pl.concat_str([pl.col(b) for b in by], separator=" | ")).to_series().to_list()[:max_groups])
    for c in num + ([target] if target and task == "regression" else []):
        v = s[c].cast(pl.Float64, strict=False).to_numpy()
        samples = [v[(keys == g).to_numpy() & ~np.isnan(v)] for g in top]
        samples = [x for x in samples if len(x) >= 5]
        if len(samples) < 2:
            continue
        try:
            h, pval = kruskal(*samples)
        except ValueError:
            continue
        n = sum(len(x) for x in samples)
        eta2 = max(0.0, (h - len(samples) + 1) / max(1, n - len(samples)))
        diffs.append({"column": c, "p_value": _r(pval, 6), "effect_eta2": _r(eta2),
                      "differs": bool(pval < 0.01 and eta2 >= 0.01)})
    diffs.sort(key=lambda r: -(r["effect_eta2"] or 0))
    return {"by": by, "n_groups": n_groups, "table": table, "differences": diffs, "columns": num}


# ------------------------------------------------------------------ outliers and their relations
def outlier_relations(df: pl.DataFrame, target: str | None = None, task: str | None = None) -> dict:
    """IQR outlier % per numeric column, how outliers co-occur across columns and whether they
    relate to the target."""
    cols = [c for c in numeric_columns(df, target) if df[c].n_unique() > 2]
    masks, per = {}, []
    y = None
    if target and task == "classification":
        _, ye = _positive(df, target)
        y = df.select(ye).to_series().to_numpy()
    elif target and task == "regression":
        y = df[target].cast(pl.Float64, strict=False).to_numpy()
    for c in cols:
        m, b = _outlier_mask(df, c)
        if b is None:
            continue
        masks[c] = m
        row = {"column": c, "n": int(m.sum()), "pct": _r(100 * m.mean(), 2), "lower": _r(b[0]), "upper": _r(b[1])}
        if y is not None and m.sum() >= 10:
            yo, yr = y[m], y[~m]
            yo, yr = yo[~np.isnan(yo)], yr[~np.isnan(yr)]
            if len(yo) and len(yr):
                if task == "classification":
                    row.update({"target_rate_outliers": _r(yo.mean()), "target_rate_rest": _r(yr.mean())})
                    row["informative"] = bool(abs(yo.mean() - yr.mean()) > max(0.05, 0.25 * yr.mean()))
                else:
                    sd = np.nanstd(y) or 1.0
                    row.update({"target_mean_outliers": _r(yo.mean()), "target_mean_rest": _r(yr.mean())})
                    row["informative"] = bool(abs(yo.mean() - yr.mean()) / sd > 0.3)
        per.append(row)
    per.sort(key=lambda r: -(r["pct"] or 0))
    flagged = [c for c in masks if masks[c].any()]
    pairs, matrix = [], []
    for i, a in enumerate(flagged):
        row = []
        for j, b in enumerate(flagged):
            inter = int((masks[a] & masks[b]).sum())
            union = int((masks[a] | masks[b]).sum())
            jac = inter / union if union else 0.0
            row.append(_r(jac, 3))
            if j > i and inter:
                expected = masks[a].mean() * masks[b].mean() * df.height
                pairs.append({"a": a, "b": b, "both": inter, "jaccard": _r(jac, 3),
                              "lift": _r(inter / expected if expected else None, 2)})
        matrix.append(row)
    pairs.sort(key=lambda r: -(r["jaccard"] or 0))
    count = np.sum([masks[c] for c in masks], axis=0) if masks else np.zeros(df.height)
    return {"columns": per, "co_occurrence": {"columns": flagged, "jaccard": matrix},
            "related_pairs": [p for p in pairs if (p["lift"] or 0) >= 2 and p["both"] >= 5][:15],
            "rows_with_any_pct": _r(100 * float((count >= 1).mean()), 2) if df.height else 0,
            "rows_with_2plus_pct": _r(100 * float((count >= 2).mean()), 2) if df.height else 0}


# ------------------------------------------------------------------ segments (clusters)
def segments(df: pl.DataFrame, target: str | None = None, task: str | None = None, k: int | None = None,
             columns: list[str] | None = None) -> dict:
    """KMeans segments on standardized numeric columns: best k by silhouette, profile per segment
    (what distinguishes it), target per segment and a 2-D PCA projection for plotting."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    cols = [c for c in (columns or numeric_columns(df, target)) if c in df.columns and c != target][:15]
    cols = [c for c in cols if df[c].n_unique() > 1]
    if len(cols) < 2 or df.height < 50:
        return {"error": "Se necesitan al menos 2 columnas numéricas y 50 filas"}
    X = df.select([pl.col(c).cast(pl.Float64, strict=False).fill_nan(None) for c in cols])
    X = X.with_columns([pl.col(c).fill_null(pl.col(c).median()) for c in cols]).fill_null(0).to_numpy()
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    rng = np.random.default_rng(RANDOM_STATE)
    fit_idx = rng.choice(len(Z), min(len(Z), 5000), replace=False)
    scan = []
    ks = [k] if k else list(range(2, 7))
    best = None
    for kk in ks:
        km = KMeans(n_clusters=kk, n_init=5, random_state=RANDOM_STATE).fit(Z[fit_idx])
        sil = float(silhouette_score(Z[fit_idx], km.labels_, sample_size=min(2000, len(fit_idx)),
                                     random_state=RANDOM_STATE))
        scan.append({"k": kk, "silhouette": _r(sil, 3)})
        if best is None or sil > best[1]:
            best = (km, sil, kk)
    km, sil, kk = best
    labels = km.predict(Z)
    profiles = []
    yv = None
    if target and task == "classification":
        _, ye = _positive(df, target)
        yv = df.select(ye).to_series().to_numpy()
    elif target and task == "regression":
        yv = df[target].cast(pl.Float64, strict=False).to_numpy()
    for s_id in range(kk):
        m = labels == s_id
        zc = Z[m].mean(0)
        order = np.argsort(-np.abs(zc))[:3]
        traits = [f"{'↑' if zc[i] > 0 else '↓'} {cols[i]}" for i in order if abs(zc[i]) >= 0.3]
        prof = {"segment": s_id, "n": int(m.sum()), "pct": _r(100 * m.mean(), 2),
                "traits": traits or ["cerca del promedio"],
                "means": {c: _r(X[m, j].mean()) for j, c in enumerate(cols)},
                "z": {c: _r(zc[j], 3) for j, c in enumerate(cols)}}
        if yv is not None:
            t = yv[m]
            t = t[~np.isnan(t)]
            prof["target"] = _r(t.mean()) if len(t) else None
        profiles.append(prof)
    pts_idx = rng.choice(len(Z), min(len(Z), 2000), replace=False)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z[fit_idx])
    P = pca.transform(Z[pts_idx])
    verdict = ("Segmentos claros: vale la pena usarlos como feature (clusters + modelo supervisado)."
               if sil >= 0.25 else "Estructura de segmentos moderada: pruébalos como feature y compara."
               if sil >= 0.15 else "No hay segmentos naturales marcados; usarlos como feature probablemente no ayude.")
    return {"k": kk, "silhouette": _r(sil, 3), "scan": scan, "columns": cols, "profiles": profiles,
            "target_kind": task if yv is not None else None, "verdict": verdict,
            "explained_variance": [_r(v, 3) for v in pca.explained_variance_ratio_],
            "points": {"x": [_r(v, 3) for v in P[:, 0]], "y": [_r(v, 3) for v in P[:, 1]],
                       "segment": labels[pts_idx].astype(int).tolist()}}


# ------------------------------------------------------------------ cleaning plan
def _rec(rid, column, severity, title, reason, steps, label, alternatives=None, evidence=None) -> dict:
    return {"id": rid, "column": column, "severity": severity, "title": title, "reason": reason,
            "steps": steps, "action_label": label, "alternatives": alternatives or [], "evidence": evidence or {}}


def cleaning_plan(df: pl.DataFrame, target: str | None = None, task: str | None = None) -> list[dict]:
    """Recommendations (impute, drop, cap, deduplicate) with reasons and alternatives.
    Each has stable `id` and `steps` (feature steps applied if the user accepts)."""
    kinds = kinds_map(df)
    recs: list[dict] = []
    dups = int(df.is_duplicated().sum())
    if dups:
        recs.append(_rec("dedupe", None, "alto" if dups / df.height > 0.01 else "medio",
                         f"{dups} filas duplicadas ({100 * dups / df.height:.2f}%)",
                         "Las filas repetidas sobre-ponderan algunos casos y pueden filtrarse entre entrenamiento "
                         "y validación, inflando las métricas.", [{"op": "drop_duplicates"}],
                         "Eliminar duplicados (solo entrenamiento)", evidence={"duplicates": dups}))
    supervised = target and task in ("classification", "regression") and target in df.columns
    for c, kind in kinds.items():
        if c == target:
            continue
        s = df[c]
        null_pct = 100 * s.null_count() / max(1, df.height)
        if kind in ("id", "constant"):
            recs.append(_rec(f"drop:{c}", c, "alto", f"'{c}' es {'un identificador' if kind == 'id' else 'constante'}",
                             "No generaliza a datos nuevos y solo añade ruido.",
                             [{"op": "drop", "columns": [c]}], "Eliminar columna"))
            continue
        if null_pct > 0:
            info = _null_vs_target(df, c, target, task) if supervised else {}
            informative = bool(info.get("informative"))
            ev = {"null_pct": round(null_pct, 2), **info}
            indicator = {"op": "missing_indicator", "column": c}
            a, b = info.get("rate_when_null"), info.get("rate_when_present")
            if a is not None and b is not None and abs(a - b) >= 0.5:
                # whether it is filled almost decides the target: the column is recorded *because of* the
                # outcome (e.g. a cancellation reason). An indicator would carry the leak into the model.
                recs.append(_rec(f"nulls:{c}", c, "alto", f"'{c}': posible fuga de datos vía nulos",
                                 f"Cuando falta, la tasa del objetivo es {a:.0%}; cuando está presente, {b:.0%}. "
                                 "Probablemente se registra después del resultado: no estará al predecir. "
                                 "Elimínala y no crees un indicador de nulo.",
                                 [{"op": "drop", "columns": [c]}], "Eliminar columna", evidence=ev))
                continue
            if null_pct >= 60:
                recs.append(_rec(f"nulls:{c}", c, "alto", f"'{c}' tiene {null_pct:.1f}% de nulos",
                                 "Con tantos faltantes, imputar inventa la mayoría de los valores."
                                 + (" Que falte sí se relaciona con el objetivo: conserva un indicador."
                                    if informative else ""),
                                 ([indicator] if informative else []) + [{"op": "drop", "columns": [c]}],
                                 "Indicador de nulo + eliminar" if informative else "Eliminar columna",
                                 alternatives=[{"label": "Solo indicador de nulo (el modelo imputa)",
                                                "steps": [indicator]}], evidence=ev))
                continue
            alts = []
            if kind == "numeric":
                x = _num(df, c).drop_nulls()
                skew = float(stats.numeric_summary(df[c]).get("skew") or 0)
                med, mean = _r(x.median()), _r(x.mean())
                use_median = abs(skew) > 1
                val, how = (med, "mediana") if use_median else (mean, "media")
                other = (mean, "media") if use_median else (med, "mediana")
                why = (f"Asimetría={skew:.2f}: la mediana no se deja arrastrar por los extremos."
                       if use_median else f"Distribución bastante simétrica (asimetría={skew:.2f}): la media es adecuada.")
                main = [{"op": "fill_null", "column": c, "value": val}]
                alts.append({"label": f"Imputar con {other[1]} ({other[0]})",
                             "steps": [{"op": "fill_null", "column": c, "value": other[0]}]})
                label = f"Imputar con {how} ({val})"
            else:
                mode = df[c].drop_nulls().mode()
                mode_val = str(mode[0]) if len(mode) else "desconocido"
                if null_pct >= 10:
                    main = [{"op": "fill_null", "column": c, "value": "desconocido"}]
                    label, why = "Imputar 'desconocido'", "Muchos faltantes: una categoría propia evita inventar la moda."
                    alts.append({"label": f"Imputar con la moda ('{mode_val}')",
                                 "steps": [{"op": "fill_null", "column": c, "value": mode_val}]})
                else:
                    main = [{"op": "fill_null", "column": c, "value": mode_val}]
                    label, why = f"Imputar con la moda ('{mode_val}')", "Pocos faltantes: la categoría más frecuente es razonable."
                    alts.append({"label": "Imputar 'desconocido'",
                                 "steps": [{"op": "fill_null", "column": c, "value": "desconocido"}]})
            if informative:
                main = [indicator] + main
                label = "Indicador de nulo + " + label[0].lower() + label[1:]
                why += " Que falte se relaciona con el objetivo, así que conviene un indicador antes de imputar."
            if null_pct < 5:
                alts.append({"label": "Eliminar filas con nulo (solo entrenamiento)",
                             "steps": [{"op": "filter_rows", "condition": f'"{c}" IS NOT NULL'}]})
            alts.append({"label": "Eliminar columna", "steps": [{"op": "drop", "columns": [c]}]})
            recs.append(_rec(f"nulls:{c}", c, "medio" if null_pct >= 5 else "bajo",
                             f"'{c}' tiene {null_pct:.1f}% de nulos", why, main, label, alts, ev))
        if kind == "numeric" and df[c].n_unique() > 10:
            m, b = _outlier_mask(df, c)
            pct = 100 * m.mean()
            if b is None or pct < 0.5:
                continue
            rel = None
            if supervised:
                rel = next((r for r in outlier_relations(df.select([c, target]), target, task)["columns"]
                            if r["column"] == c), None)
            ev = {"outlier_pct": round(pct, 2), "lower": _r(b[0]), "upper": _r(b[1]), **(rel or {})}
            cap = [{"op": "clip", "column": c, "lower": _r(b[0]), "upper": _r(b[1])}]
            if rel and rel.get("informative"):
                recs.append(_rec(f"outliers:{c}", c, "bajo", f"'{c}': {pct:.1f}% outliers relacionados con el objetivo",
                                 "Los valores extremos se comportan distinto respecto al objetivo: son señal, no "
                                 "ruido. Recomendación: mantenerlos (los modelos de árboles los manejan bien).",
                                 [], "Mantener outliers",
                                 alternatives=[{"label": f"Recortar a [{_r(b[0])}, {_r(b[1])}]", "steps": cap}],
                                 evidence=ev))
            elif pct <= 10:
                recs.append(_rec(f"outliers:{c}", c, "medio" if pct >= 2 else "bajo",
                                 f"'{c}': {pct:.1f}% outliers (IQR)",
                                 "No se relacionan con el objetivo: recortarlos a los límites IQR reduce su peso en "
                                 "modelos lineales/KNN sin perder filas.", cap,
                                 f"Recortar a [{_r(b[0])}, {_r(b[1])}]",
                                 alternatives=[{"label": "Mantener outliers", "steps": []},
                                               {"label": "Eliminar filas con outliers (solo entrenamiento)",
                                                "steps": [{"op": "filter_rows",
                                                           "condition": f'"{c}" IS NULL OR ("{c}" >= {_r(b[0])} '
                                                                        f'AND "{c}" <= {_r(b[1])})'}]}],
                                 evidence=ev))
    order = {"alto": 0, "medio": 1, "bajo": 2}
    recs.sort(key=lambda r: order[r["severity"]])
    return recs

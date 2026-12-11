"""Data-quality agent: types, semantic kinds, nulls, duplicates, constants, ID-like columns."""

from __future__ import annotations

import re

import polars as pl

KINDS = ("numeric", "categorical", "boolean", "datetime", "text", "id", "constant")
_ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|guid|^key$|codigo|^cod_|identifier|^index$|^unnamed)", re.I)


def is_numeric(dtype: pl.DataType) -> bool:
    return dtype.is_numeric()


def column_kind(s: pl.Series) -> str:
    """Semantic kind used by every other agent."""
    n = s.len()
    non_null = s.drop_nulls()
    nn = non_null.len()
    if nn == 0:
        return "constant"
    n_unique = non_null.n_unique()
    if n_unique == 1:
        return "constant"
    dt = s.dtype
    if dt == pl.Boolean or n_unique == 2 and not dt.is_float():
        return "boolean"
    if dt.is_temporal():
        return "datetime"
    uniq_ratio = n_unique / max(nn, 1)
    if dt.is_integer():
        if _ID_NAME.search(s.name) and uniq_ratio > 0.9:
            return "id"
        if uniq_ratio > 0.98 and n > 50:
            # strictly increasing / all-unique integer sequences are identifiers
            diffs = non_null.sort().diff().drop_nulls()
            if diffs.len() and (diffs == 1).mean() > 0.95:
                return "id"
        return "numeric"
    if dt.is_numeric():
        return "numeric"
    if dt in (pl.String, pl.Categorical, pl.Enum) or dt == pl.Utf8:
        st = non_null.cast(pl.String)
        avg_len = st.str.len_chars().mean() or 0
        if _ID_NAME.search(s.name) and uniq_ratio > 0.9:
            return "id"
        if uniq_ratio > 0.95 and n > 50:
            return "text" if avg_len > 25 else "id"
        if avg_len > 40 and uniq_ratio > 0.5:
            return "text"
        return "categorical"
    return "categorical"


def profile_columns(df: pl.DataFrame) -> list[dict]:
    out = []
    n = df.height
    for c in df.columns:
        s = df[c]
        nulls = s.null_count()
        if s.dtype.is_float():
            nulls += int(s.is_nan().sum() or 0)
        nn = s.drop_nulls()
        n_unique = nn.n_unique() if nn.len() else 0
        kind = column_kind(s)
        top = []
        if kind in ("categorical", "boolean", "id", "text") and nn.len():
            vc = nn.cast(pl.String).value_counts(sort=True).head(5)
            top = [{"value": r[0], "count": int(r[1])} for r in vc.iter_rows()]
        out.append({
            "column": c,
            "dtype": str(s.dtype),
            "kind": kind,
            "nulls": int(nulls),
            "null_pct": round(100 * nulls / n, 2) if n else 0.0,
            "unique": int(n_unique),
            "unique_pct": round(100 * n_unique / n, 2) if n else 0.0,
            "top_values": top,
        })
    return out


def dataset_quality(df: pl.DataFrame) -> dict:
    """Dataset-level quality summary plus per-column profile."""
    cols = profile_columns(df)
    dup = int(df.is_duplicated().sum()) if df.height else 0
    total_cells = df.height * df.width
    total_nulls = sum(c["nulls"] for c in cols)
    kinds: dict[str, int] = {}
    for c in cols:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    return {
        "rows": df.height,
        "columns": df.width,
        "memory_mb": round(df.estimated_size("mb"), 3),
        "duplicate_rows": dup,
        "duplicate_pct": round(100 * dup / df.height, 2) if df.height else 0.0,
        "missing_cells": int(total_nulls),
        "missing_pct": round(100 * total_nulls / total_cells, 2) if total_cells else 0.0,
        "kinds": kinds,
        "column_profile": cols,
        "quality_score": _quality_score(cols, dup, df.height),
    }


def _quality_score(cols: list[dict], dup: int, n: int) -> float:
    """0-100 heuristic score: penalizes missingness, constants, duplicates."""
    if not cols or not n:
        return 0.0
    miss = sum(c["null_pct"] for c in cols) / len(cols)
    const = sum(c["kind"] == "constant" for c in cols) / len(cols) * 100
    dup_pct = 100 * dup / n
    score = 100 - 0.6 * miss - 0.3 * const - 0.5 * dup_pct
    return round(max(0.0, min(100.0, score)), 1)


def kinds_map(df: pl.DataFrame) -> dict[str, str]:
    return {c: column_kind(df[c]) for c in df.columns}

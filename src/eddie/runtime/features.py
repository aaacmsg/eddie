"""Declarative feature-engineering runtime.

STANDALONE MODULE: depends only on polars. It is copied verbatim into exported
Kedro projects, so the exact same code runs in EDDIE and in production.

A feature step is a JSON-serializable dict with an ``op`` key. ``apply_steps``
replays a list of steps on a Polars DataFrame.
"""

from __future__ import annotations

from typing import Any

import polars as pl

DATETIME_PARTS = ("year", "month", "day", "dayofweek", "hour", "quarter", "is_weekend", "dayofyear")

# op -> (required keys, human description template)
OPS: dict[str, tuple[tuple[str, ...], str]] = {
    "drop": (("columns",), "Eliminar columnas {columns}"),
    "log1p": (("column",), "log(1 + {column})"),
    "sqrt": (("column",), "raíz cuadrada de {column}"),
    "square": (("column",), "{column}²"),
    "clip": (("column",), "Recortar {column} a [{lower}, {upper}]"),
    "datetime_parts": (("column",), "Extraer partes de fecha de {column}: {parts}"),
    "parse_datetime": (("column",), "Convertir {column} a fecha"),
    "ratio": (("a", "b"), "{a} / {b}"),
    "product": (("a", "b"), "{a} × {b}"),
    "difference": (("a", "b"), "{a} − {b}"),
    "sum": (("a", "b"), "{a} + {b}"),
    "missing_indicator": (("column",), "Indicador de nulo en {column}"),
    "fill_null": (("column", "value"), "Rellenar nulos de {column} con {value}"),
    "cast_categorical": (("column",), "Tratar {column} como categórica"),
    "cast_numeric": (("column",), "Convertir {column} a numérica"),
    "text_length": (("column",), "Longitud de texto de {column}"),
    "bin": (("column", "edges"), "Discretizar {column} en {edges}"),
    "sql_expr": (("expression", "name"), "{name} = {expression}"),
    "filter_rows": (("condition",), "Filtrar filas donde {condition} (solo entrenamiento)"),
    "drop_duplicates": ((), "Eliminar filas duplicadas (solo entrenamiento)"),
    # time series: rows are ordered by `order_by` (and grouped by `group_by`, e.g. store or customer).
    # They only look at previous rows, so they never use the current value of the column.
    "lag": (("column", "order_by"), "{column} de {periods} período(s) atrás (orden: {order_by}{by})"),
    "rolling": (("column", "order_by", "window"),
                "{stat_name} móvil de {column} en las {window} filas previas (orden: {order_by}{by})"),
    "diff": (("column", "order_by"), "Cambio de {column} vs {periods} período(s) atrás (orden: {order_by}{by})"),
}

ROLLING_STATS = ("mean", "std", "min", "max", "sum")
ROLLING_NAMES = {"mean": "Media", "std": "Desviación", "min": "Mínimo", "max": "Máximo", "sum": "Suma"}
TIME_OPS = ("lag", "rolling", "diff")


class FeatureStepError(ValueError):
    pass


def validate_step(step: dict) -> dict:
    if not isinstance(step, dict) or "op" not in step:
        raise FeatureStepError("A feature step must be a dict with an 'op' key")
    op = step["op"]
    if op not in OPS:
        raise FeatureStepError(f"Unknown op '{op}'. Valid ops: {sorted(OPS)}")
    missing = [k for k in OPS[op][0] if k not in step or step[k] in (None, "", [])]
    if missing:
        raise FeatureStepError(f"Op '{op}' requires {missing}")
    if op in TIME_OPS and op != "lag" and step.get("stat", "mean") not in ROLLING_STATS:
        raise FeatureStepError(f"Unknown rolling stat '{step.get('stat')}'; valid: {ROLLING_STATS}")
    if op == "datetime_parts":
        bad = [p for p in step.get("parts", []) if p not in DATETIME_PARTS]
        if bad:
            raise FeatureStepError(f"Unknown datetime parts {bad}; valid: {DATETIME_PARTS}")
    return step


def describe_step(step: dict) -> str:
    op = step.get("op", "?")
    tmpl = OPS.get(op, ((), op))[1]
    vals: dict[str, Any] = {"lower": None, "upper": None, "parts": list(DATETIME_PARTS[:5]), "periods": 1,
                            "stat": "mean"}
    vals.update(step)
    vals["stat_name"] = ROLLING_NAMES.get(vals["stat"], vals["stat"])
    g = step.get("group_by")
    vals["by"] = f", por {', '.join(g) if isinstance(g, list) else g}" if g else ""
    try:
        return tmpl.format(**vals)
    except (KeyError, IndexError):
        return f"{op} {step}"


def output_name(step: dict) -> str | None:
    """Name of the column a step creates (None for in-place/drop/filter)."""
    op = step["op"]
    if step.get("name"):
        return step["name"]
    c, a, b = step.get("column"), step.get("a"), step.get("b")
    return {
        "log1p": f"{c}_log1p", "sqrt": f"{c}_sqrt", "square": f"{c}_sq",
        "ratio": f"{a}_per_{b}", "product": f"{a}_x_{b}", "difference": f"{a}_minus_{b}",
        "sum": f"{a}_plus_{b}", "missing_indicator": f"{c}_is_missing",
        "text_length": f"{c}_len", "bin": f"{c}_bin",
        "lag": f"{c}_lag{step.get('periods', 1)}", "diff": f"{c}_diff{step.get('periods', 1)}",
        "rolling": f"{c}_roll{step.get('window')}_{step.get('stat', 'mean')}",
    }.get(op)


def _over_time(df: pl.DataFrame, step: dict, expr: pl.Expr, name: str) -> pl.DataFrame:
    """Evaluate `expr` with rows sorted by order_by (within group_by), then restore the original order."""
    order = step["order_by"]
    groups = step.get("group_by") or []
    groups = [groups] if isinstance(groups, str) else list(groups)
    for c in [order, *groups]:
        if c not in df.columns:
            raise FeatureStepError(f"Column '{c}' not found")
    idx = "__eddie_row__"
    out = df.with_row_index(idx).sort([*groups, order, idx])
    out = out.with_columns((expr.over(groups) if groups else expr).alias(name))
    return out.sort(idx).drop(idx)


def _to_datetime(s: pl.Series | pl.Expr, dtype: pl.DataType | None) -> pl.Expr:
    e = s if isinstance(s, pl.Expr) else pl.lit(s)
    if dtype is not None and (dtype == pl.Utf8 or dtype == pl.String):
        return e.str.to_datetime(strict=False)
    if dtype is not None and dtype == pl.Date:
        return e.cast(pl.Datetime)
    return e


def apply_step(df: pl.DataFrame, step: dict, mode: str = "train") -> pl.DataFrame:
    validate_step(step)
    op = step["op"]
    name = output_name(step)
    col = step.get("column")
    if col is not None and col not in df.columns:
        if op in TIME_OPS:
            raise FeatureStepError(f"Column '{col}' not found: '{op}' needs the recent history of '{col}' in "
                                   f"the batch (for forecasting, include past rows and leave it empty in new rows)")
        raise FeatureStepError(f"Column '{col}' not found")
    for k in ("a", "b"):
        if step.get(k) is not None and step[k] not in df.columns:
            raise FeatureStepError(f"Column '{step[k]}' not found")

    num = lambda c: pl.col(c).cast(pl.Float64, strict=False)  # noqa: E731

    if op == "drop":
        return df.drop([c for c in step["columns"] if c in df.columns])
    if op == "log1p":
        # clip at 0 so negative values do not produce NaN
        return df.with_columns(num(col).clip(lower_bound=0).log1p().alias(name))
    if op == "sqrt":
        return df.with_columns(num(col).clip(lower_bound=0).sqrt().alias(name))
    if op == "square":
        return df.with_columns((num(col) ** 2).alias(name))
    if op == "clip":
        return df.with_columns(
            num(col).clip(lower_bound=step.get("lower"), upper_bound=step.get("upper")).alias(name or col)
        )
    if op == "parse_datetime":
        fmt = step.get("format")
        e = pl.col(col).str.to_datetime(format=fmt, strict=False) if df.schema[col] == pl.String else pl.col(col).cast(pl.Datetime)
        return df.with_columns(e.alias(name or col))
    if op == "datetime_parts":
        parts = step.get("parts") or list(DATETIME_PARTS[:5])
        dt = _to_datetime(pl.col(col), df.schema[col])
        exprs = {
            "year": dt.dt.year(), "month": dt.dt.month(), "day": dt.dt.day(),
            "dayofweek": dt.dt.weekday(), "hour": dt.dt.hour(), "quarter": dt.dt.quarter(),
            "dayofyear": dt.dt.ordinal_day(), "is_weekend": (dt.dt.weekday() >= 6).cast(pl.Int8),
        }
        out = df.with_columns([exprs[p].cast(pl.Int32).alias(f"{col}_{p}") for p in parts])
        return out.drop(col) if step.get("drop_original", True) else out
    if op in ("ratio", "product", "difference", "sum"):
        a, b = num(step["a"]), num(step["b"])
        e = {
            "ratio": pl.when(b != 0).then(a / b).otherwise(None),
            "product": a * b, "difference": a - b, "sum": a + b,
        }[op]
        return df.with_columns(e.alias(name))
    if op == "missing_indicator":
        return df.with_columns(pl.col(col).is_null().cast(pl.Int8).alias(name))
    if op == "fill_null":
        return df.with_columns(pl.col(col).fill_null(step["value"]))
    if op == "cast_categorical":
        return df.with_columns(pl.col(col).cast(pl.String))
    if op == "cast_numeric":
        return df.with_columns(pl.col(col).cast(pl.Float64, strict=False))
    if op == "text_length":
        return df.with_columns(pl.col(col).cast(pl.String).str.len_chars().alias(name))
    if op == "bin":
        edges = sorted(float(x) for x in step["edges"])
        return df.with_columns(
            num(col).cut(edges).cast(pl.String).alias(name)
        )
    if op == "sql_expr":
        try:
            e = pl.sql_expr(step["expression"])
        except Exception as exc:  # polars raises several exception types
            raise FeatureStepError(f"Invalid SQL expression: {exc}") from exc
        return df.with_columns(e.alias(step["name"]))
    if op in TIME_OPS:
        n = int(step.get("periods", 1))
        x = num(col)
        if op == "lag":
            e = x.shift(n)
        elif op == "diff":
            e = x - x.shift(n)
        else:
            w = int(step["window"])
            prev = x.shift(1)  # previous rows only: the current value would leak
            e = {"mean": prev.rolling_mean(w), "std": prev.rolling_std(w), "min": prev.rolling_min(w),
                 "max": prev.rolling_max(w), "sum": prev.rolling_sum(w)}[step.get("stat", "mean")]
        return _over_time(df, step, e, name)
    if op == "drop_duplicates":
        return df.unique(maintain_order=True) if mode == "train" else df
    if op == "filter_rows":
        if mode != "train":
            return df
        return df.filter(pl.sql_expr(step["condition"]))
    raise FeatureStepError(f"Unhandled op {op}")


def apply_steps(df: pl.DataFrame, steps: list[dict], mode: str = "train") -> pl.DataFrame:
    """Replay feature steps in order. mode='inference' skips row filters."""
    for i, step in enumerate(steps):
        try:
            df = apply_step(df, step, mode=mode)
        except FeatureStepError as exc:
            raise FeatureStepError(f"Step {i + 1} ({step.get('op')}): {exc}") from exc
    return df

"""Feature-engineering agent: propose feature steps with reasons and priorities."""

from __future__ import annotations

import re

import polars as pl

from eddie.agents import stats
from eddie.agents.quality import profile_columns
from eddie.runtime.features import OPS, describe_step, output_name

_TOTAL = re.compile(r"(total|sum_|_sum|acumulad)", re.I)
_COUNT = re.compile(r"(tenure|months|count|qty|quantity|visits|orders|antig|meses)", re.I)


def entity_column(df: pl.DataFrame, time_column: str) -> str | None:
    """Column that identifies each series when the time column repeats (e.g. store, sensor, customer):
    the low-cardinality column whose (time, column) pairs are unique."""
    if time_column not in df.columns or df[time_column].n_unique() == df.height:
        return None
    best = None
    for c in df.columns:
        if c == time_column or df.schema[c] not in (pl.String, pl.Categorical, pl.Int64, pl.Int32):
            continue
        n = df[c].n_unique()
        if 1 < n <= max(50, df.height // 20) and df.select([time_column, c]).is_unique().all():
            if best is None or n < best[1]:
                best = (c, n)
    return best[0] if best else None


def suggest(df: pl.DataFrame, target: str | None = None, task: str | None = None,
            existing: list[dict] | None = None, time_column: str | None = None) -> list[dict]:
    """Return [{step, reason, priority, description}] sorted by priority (higher first)."""
    existing = existing or []
    already = {repr(sorted(s.items())) for s in existing}
    prof = {c["column"]: c for c in profile_columns(df)}
    out: list[dict] = []

    def add(step: dict, reason: str, priority: int):
        key = repr(sorted(step.items()))
        if key in already:
            return
        name = output_name(step)
        if name and name in df.columns:
            return
        out.append({"step": step, "reason": reason, "priority": priority, "description": describe_step(step)})

    to_drop = [c for c, p in prof.items() if c != target and p["kind"] in ("id", "constant")]
    if to_drop:
        add({"op": "drop", "columns": to_drop},
            "Identificadores y columnas constantes no generalizan.", 90)

    for c, p in prof.items():
        if c == target:
            continue
        if p["kind"] == "datetime":
            step = {"op": "datetime_parts", "column": c, "parts": ["year", "month", "dayofweek", "is_weekend"]}
            if c == time_column:
                step["drop_original"] = False  # keep it: validation orders rows by the time column
            add(step, "Los modelos no usan fechas crudas; sus componentes capturan estacionalidad.", 80)
        elif p["kind"] == "text":
            add({"op": "text_length", "column": c}, "Resume el texto libre en una señal numérica simple.", 40)
        if 5 <= p["null_pct"] < 60 and p["kind"] in ("numeric", "categorical", "boolean"):
            add({"op": "missing_indicator", "column": c},
                f"{p['null_pct']}% nulos: que falte el dato puede ser informativo.", 55)

    desc = stats.describe(df)
    for s in desc["numeric"]:
        c = s["column"]
        if c == target or not s.get("count"):
            continue
        if s.get("suggested_transform") == "log1p" and (s.get("skew") or 0) > 1.5:
            add({"op": "log1p", "column": c},
                f"Sesgo={s['skew']:.2f}: log1p estabiliza la varianza (ayuda a modelos lineales/KNN).", 45)

    numeric = [s["column"] for s in desc["numeric"] if s["column"] != target]
    totals = [c for c in numeric if _TOTAL.search(c)]
    counts = [c for c in numeric if _COUNT.search(c)]
    for a in totals:
        for b in counts:
            if a != b:
                add({"op": "ratio", "a": a, "b": b},
                    f"Ratio {a}/{b}: normaliza un total por su duración/cantidad (p.ej. gasto promedio).", 60)

    if target and task in ("classification", "regression"):
        assoc = stats.target_association(df, target, task)
        top_num = [a["feature"] for a in assoc if a["kind"] == "numeric"][:3]
        if len(top_num) >= 2:
            a, b = top_num[0], top_num[1]
            add({"op": "product", "a": a, "b": b},
                f"Interacción entre las 2 variables numéricas más asociadas al objetivo ({a}, {b}).", 35)

    if time_column and time_column in df.columns and target and task == "regression":
        ent = entity_column(df, time_column)
        by = {"group_by": ent} if ent else {}
        per = f" por cada {ent}" if ent else ""
        n_series = df[ent].n_unique() if ent else 1
        window = 7 if df.height / n_series >= 60 else 3
        # priorities above datetime_parts so they run while the time column is still present
        add({"op": "lag", "column": target, "order_by": time_column, "periods": 1, **by},
            f"Serie temporal: el valor anterior del objetivo{per} suele ser el mejor predictor.", 88)
        add({"op": "rolling", "column": target, "order_by": time_column, "window": window, "stat": "mean", **by},
            f"Nivel reciente: media de las {window} observaciones previas del objetivo{per} (sin usar la actual).", 86)
        add({"op": "lag", "column": target, "order_by": time_column, "periods": window, **by},
            f"Estacionalidad: valor de hace {window} períodos{per}.", 84)
    out.sort(key=lambda d: -d["priority"])
    return out


def ops_catalog() -> list[dict]:
    """Operations the user (or the LLM) can request, with required fields."""
    return [{"op": op, "requires": list(req), "description": tmpl} for op, (req, tmpl) in OPS.items()]

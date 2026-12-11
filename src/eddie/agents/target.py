"""Objective agent: rank candidate target columns and infer the ML task."""

from __future__ import annotations

import re

import polars as pl

from eddie.agents.quality import column_kind

_HINTS = re.compile(
    r"(target|label|^y$|class|outcome|churn|survived|default|fraud|price|sales|revenue|"
    r"income|salary|score|rating|status|result|diagnos|approved|converted|clicked|"
    r"objetivo|etiqueta|precio|ventas|venta|abandono|fuga|morosidad|resultado|cancel)", re.I)


def infer_task(s: pl.Series) -> str:
    kind = column_kind(s)
    if kind in ("boolean", "categorical"):
        return "classification"
    if kind == "numeric":
        nn = s.drop_nulls()
        if s.dtype.is_integer() and nn.n_unique() <= 20:
            return "classification"
        return "regression"
    return "classification"


def suggest_targets(df: pl.DataFrame, goal: str = "", top: int = 5) -> list[dict]:
    """Score every column as a target candidate, with human-readable reasons."""
    goal_words = {w for w in re.findall(r"[a-záéíóúñ]{4,}", goal.lower())} if goal else set()
    cands = []
    for i, c in enumerate(df.columns):
        s = df[c]
        kind = column_kind(s)
        if kind in ("id", "text", "constant", "datetime"):
            continue
        score, reasons = 0.0, []
        if _HINTS.search(c):
            score += 40
            reasons.append("el nombre sugiere una variable objetivo")
        if goal_words and any(w in c.lower() or c.lower() in w for w in goal_words):
            score += 45
            reasons.append("coincide con el objetivo descrito")
        if i == df.width - 1:
            score += 15
            reasons.append("es la última columna (convención habitual)")
        null_pct = s.null_count() / max(1, df.height)
        if null_pct > 0.2:
            score -= 30
            reasons.append(f"tiene {null_pct:.0%} de nulos")
        task = infer_task(s)
        nunique = s.drop_nulls().n_unique()
        if task == "classification":
            if 2 <= nunique <= 10:
                score += 20
                reasons.append(f"{nunique} clases: buena candidata para clasificación")
            elif nunique > 50:
                score -= 20
        else:
            score += 5
            reasons.append("numérica continua: candidata para regresión")
        cands.append({"column": c, "task": task, "score": round(score, 1), "n_unique": int(nunique),
                      "reasons": reasons})
    cands.sort(key=lambda d: -d["score"])
    return cands[:top]

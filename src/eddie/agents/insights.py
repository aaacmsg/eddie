"""Insights agent: turn quality/stats/outlier findings into ranked, actionable insights.

Each insight has an importance score (0-100). Scores encode how much the finding can
invalidate or improve a model: leakage and severe imbalance first, cosmetic last.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import polars as pl

from eddie.agents import outliers as outl
from eddie.agents import stats
from eddie.agents.quality import dataset_quality


@dataclass
class Insight:
    id: str
    category: str  # leakage | target | quality | distribution | outliers | correlation | opportunity | size
    title: str
    detail: str
    score: float
    columns: list[str] = field(default_factory=list)
    action: dict | None = None  # {"label": str, "type": "feature_step"|"strategy", "step"|"strategy": {...}}

    @property
    def severity(self) -> str:
        return "crítico" if self.score >= 80 else "alto" if self.score >= 60 else "medio" if self.score >= 40 else "bajo"


def _step_action(label: str, step: dict) -> dict:
    return {"label": label, "type": "feature_step", "step": step}


def generate(df: pl.DataFrame, target: str | None = None, task: str | None = None) -> list[dict]:
    ins: list[Insight] = []
    q = dataset_quality(df)
    prof = {c["column"]: c for c in q["column_profile"]}
    n = df.height

    # ---------------- size
    if n < 300:
        ins.append(Insight("size_small", "size", "Dataset pequeño",
                           f"Solo {n} filas. Usa validación cruzada repetida y modelos simples/regularizados; "
                           "las métricas tendrán alta varianza.", 55))
    if target and q["columns"] > 0 and n / max(1, q["columns"]) < 10:
        ins.append(Insight("size_wide", "size", "Muchas columnas para pocas filas",
                           f"Relación filas/columnas = {n / q['columns']:.1f}. Riesgo de sobreajuste: "
                           "considera selección de features o regularización.", 50))

    # ---------------- quality
    for c, p in prof.items():
        if c == target:
            continue
        if p["kind"] == "constant":
            ins.append(Insight(f"const_{c}", "quality", f"'{c}' es constante",
                               "No aporta información al modelo.", 62, [c],
                               _step_action("Eliminar columna", {"op": "drop", "columns": [c]})))
        elif p["kind"] == "id":
            ins.append(Insight(f"id_{c}", "quality", f"'{c}' parece un identificador",
                               f"{p['unique_pct']}% de valores únicos. Los IDs no generalizan y pueden filtrar el orden de los datos.",
                               65, [c], _step_action("Eliminar columna", {"op": "drop", "columns": [c]})))
        elif p["kind"] == "text":
            ins.append(Insight(f"text_{c}", "opportunity", f"'{c}' es texto libre",
                               "Los modelos tabulares no lo usan directamente. Se puede extraer su longitud o eliminarla.",
                               35, [c], _step_action("Crear longitud de texto", {"op": "text_length", "column": c})))
        if p["null_pct"] >= 40 and p["kind"] not in ("constant",):
            ins.append(Insight(f"nulls_hi_{c}", "quality", f"'{c}' tiene {p['null_pct']}% de nulos",
                               "Imputar tanto puede inventar señal. Considera eliminarla o usar un indicador de nulo.",
                               72, [c], _step_action("Eliminar columna", {"op": "drop", "columns": [c]})))
        elif p["null_pct"] >= 5:
            ins.append(Insight(f"nulls_{c}", "quality", f"'{c}' tiene {p['null_pct']}% de nulos",
                               "Se imputará dentro del pipeline. Que falte el dato puede ser informativo: agrega un indicador.",
                               42, [c], _step_action("Agregar indicador de nulo", {"op": "missing_indicator", "column": c})))
        if p["kind"] == "categorical" and p["unique"] > 50:
            ins.append(Insight(f"card_{c}", "quality", f"'{c}' tiene alta cardinalidad ({p['unique']} categorías)",
                               "One-hot creará muchas columnas. EDDIE usará codificación ordinal/frecuencia para esta columna.",
                               45, [c]))
        if p["kind"] == "datetime":
            ins.append(Insight(f"date_{c}", "opportunity", f"'{c}' es una fecha",
                               "Extraer año, mes, día de la semana y hora suele aportar señal. "
                               "Si los datos tienen orden temporal, valida con TimeSeriesSplit.",
                               48, [c], _step_action("Extraer partes de fecha",
                                                     {"op": "datetime_parts", "column": c,
                                                      "parts": ["year", "month", "dayofweek", "is_weekend"]})))

    if q["duplicate_rows"]:
        ins.append(Insight("dups", "quality", f"{q['duplicate_rows']} filas duplicadas ({q['duplicate_pct']}%)",
                           "Los duplicados pueden caer en train y test a la vez e inflar las métricas.",
                           58 if q["duplicate_pct"] > 1 else 38))

    # ---------------- distributions
    desc = stats.describe(df)
    for s in desc["numeric"]:
        c = s["column"]
        if c == target or not s.get("count"):
            continue
        if s.get("suggested_transform") and abs(s.get("skew") or 0) >= 2:
            tr = s["suggested_transform"]
            act = _step_action("Aplicar log1p", {"op": "log1p", "column": c}) if tr == "log1p" else None
            ins.append(Insight(f"skew_{c}", "distribution", f"'{c}' está muy sesgada (skew={s['skew']:.2f})",
                               f"Sugerencia: transformación {tr}. Ayuda a modelos lineales y KNN; los árboles no la necesitan.",
                               36, [c], act))

    # ---------------- outliers
    for o in outl.univariate(df):
        if o["column"] == target:
            continue
        if o["iqr_pct"] >= 5:
            ins.append(Insight(f"out_{o['column']}", "outliers",
                               f"'{o['column']}' tiene {o['iqr_pct']}% de outliers (IQR)",
                               f"Fuera de [{o['iqr_lower']:.4g}, {o['iqr_upper']:.4g}]. Revisa si son errores; "
                               "si son reales, prefiere modelos de árboles o recorta (winsorize).",
                               44, [o["column"]],
                               _step_action("Recortar a los límites IQR",
                                            {"op": "clip", "column": o["column"], "lower": o["iqr_lower"],
                                             "upper": o["iqr_upper"]})))

    # ---------------- correlation / multicollinearity
    corr = stats.correlations(df)
    for pair in corr["top_pairs"]:
        if target in (pair["a"], pair["b"]):
            continue
        if abs(pair["r"]) >= 0.95:
            ins.append(Insight(f"corr_{pair['a']}_{pair['b']}", "correlation",
                               f"'{pair['a']}' y '{pair['b']}' son casi redundantes (r={pair['r']:.2f})",
                               "Multicolinealidad: afecta la interpretación de modelos lineales. Considera eliminar una.",
                               47, [pair["a"], pair["b"]],
                               _step_action(f"Eliminar '{pair['b']}'", {"op": "drop", "columns": [pair["b"]]})))

    # ---------------- target-aware
    if target and task in ("classification", "regression") and target in df.columns:
        ts = stats.target_summary(df, target, task)
        if ts.get("nulls"):
            ins.append(Insight("target_nulls", "target", f"El objetivo tiene {ts['nulls']} nulos",
                               "Esas filas se descartan al entrenar.", 60, [target],
                               _step_action("Filtrar filas sin objetivo",
                                            {"op": "filter_rows", "condition": f'"{target}" IS NOT NULL'})))
        if task == "classification":
            if ts["minority_pct"] < 10:
                ins.append(Insight("imbalance", "target",
                                   f"Clases desbalanceadas: la minoritaria es {ts['minority_pct']}%",
                                   "La exactitud será engañosa. Usa F1 / PR-AUC / balanced accuracy, validación estratificada "
                                   "y pesos de clase o SMOTE.", 85 if ts["minority_pct"] < 5 else 75, [target],
                                   {"label": "Activar manejo de desbalance", "type": "strategy",
                                    "strategy": {"fix_imbalance": True}}))
            elif ts["minority_pct"] < 25:
                ins.append(Insight("imbalance_mild", "target",
                                   f"Desbalance moderado (minoritaria {ts['minority_pct']}%)",
                                   "Usa validación estratificada y revisa F1 además de la exactitud.", 50, [target]))
        assoc = stats.target_association(df, target, task)
        if assoc:
            h_y = None
            if task == "classification":
                import math
                h_y = -sum((c["pct"] / 100) * math.log(c["pct"] / 100) for c in ts["classes"] if c["pct"] > 0)
            for a in assoc[:3]:
                strong = (a.get("test") == "spearman" and abs(a.get("stat") or 0) > 0.97) or \
                         (a.get("test") == "cramers_v" and (a.get("stat") or 0) > 0.97)
                # mutual information close to the target entropy = the feature alone determines the class
                if h_y:
                    strong = strong or a["mutual_info"] / h_y > 0.8
                if strong:
                    ins.append(Insight(f"leak_{a['feature']}", "leakage",
                                       f"Posible fuga de datos: '{a['feature']}' predice casi perfecto el objetivo",
                                       "Si esta variable no está disponible al momento de predecir (o es consecuencia del "
                                       "objetivo), el modelo fallará en producción. Verifícala.",
                                       92, [a["feature"]],
                                       _step_action("Eliminar columna", {"op": "drop", "columns": [a["feature"]]})))
            useful = [a["feature"] for a in assoc[:5] if a["mutual_info"] > 0.01]
            if useful:
                ins.append(Insight("top_features", "opportunity", "Variables más asociadas al objetivo",
                                   "Ranking por información mutua: " + ", ".join(
                                       f"{a['feature']} ({a['mutual_info']:.3f})" for a in assoc[:5]),
                                   40, useful))
            weak = [a["feature"] for a in assoc if a["mutual_info"] < 1e-3]
            if weak and len(weak) < len(assoc):
                ins.append(Insight("weak_features", "opportunity", f"{len(weak)} variables sin asociación detectable",
                                   "Información mutua ≈ 0 con el objetivo: " + ", ".join(weak[:10]) +
                                   ". Candidatas a eliminar (confírmalo con SHAP tras entrenar).", 30, weak))

    ins.sort(key=lambda i: -i.score)
    return [{**asdict(i), "severity": i.severity} for i in ins]

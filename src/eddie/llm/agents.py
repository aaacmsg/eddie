"""Specialist agents of the assistant: each one has its own role prompt and its own tools.

The supervisor (``eddie.llm.supervisor``) hands a message to one or two specialists. Every specialist runs
the same tool loop (``Orchestrator``) but sees only its tools, which keeps the prompt short and the tool
choice accurate on a small local model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentSpec:
    name: str
    title: str
    icon: str
    role: str  # one line: what this agent is responsible for (also used to route with Jev)
    guide: str  # tool guide added to the system prompt
    tools: tuple[str, ...]
    steps: tuple[str, ...]  # UI steps where this agent is the default


# Tools every specialist can use: look at the data, draw, pin a panel, read the log.
SHARED = ("query_data", "make_chart", "add_analysis", "decision_log")

SPECIALISTS: dict[str, AgentSpec] = {a.name: a for a in (
    AgentSpec(
        "datos", "Datos", "📊",
        "analista de datos: exploración (EDA), consultas, gráficos, calidad, outliers, segmentos y limpieza",
        "- Conteos, promedios, tasas, agrupaciones o filtros -> query_data con SQL sobre la tabla `data` "
        "(ej: SELECT contract, COUNT(*) AS n, AVG(churned) AS tasa FROM data GROUP BY contract).\n"
        "- Una columna -> column_analysis; por grupos -> grouped_analysis; outliers -> outlier_analysis; "
        "segmentos -> segment_analysis; hallazgos -> list_insights.\n"
        "- Limpieza: llama cleaning_plan, presenta cada recomendación con su motivo y PREGUNTA \"¿aplico X? (sí/no)\". "
        "Llama decide_cleaning SOLO cuando el usuario responda.",
        SHARED + ("dataset_overview", "column_details", "column_analysis", "list_insights", "correlations",
                  "outlier_report", "grouped_analysis", "outlier_analysis", "segment_analysis", "cleaning_plan",
                  "decide_cleaning", "remove_analysis"),
        ("ingesta", "eda", "insights")),
    AgentSpec(
        "features", "Features", "🧪",
        "ingeniero de features: variable objetivo, relación de las variables con el objetivo y pasos de "
        "preparación (crear, transformar o eliminar columnas)",
        "- Fijar/definir el objetivo -> set_target (si no se sabe cuál, primero suggest_target). No basta con sugerir.\n"
        "- Qué variables explican el objetivo -> target_analysis.\n"
        "- Aplicar/eliminar/crear una feature -> add_feature (sugerencias: suggest_features); deshacer -> remove_feature.\n"
        "- Cociente a / b -> add_feature con op=ratio, a=<columna>, b=<columna>; eliminar columnas -> op=drop, columns=[...].",
        SHARED + ("suggest_target", "set_target", "target_analysis", "suggest_features", "add_feature",
                  "remove_feature", "list_insights"),
        ("objetivo", "features")),
    AgentSpec(
        "modelado", "Modelado", "🤖",
        "ingeniero de ML: estrategia (algoritmos, métrica, validación), entrenamiento, comparación, ajuste y "
        "elección del modelo final",
        "- Qué modelos o validación usar -> recommend_strategy; cambiarla -> update_strategy.\n"
        "- Entrenar/comparar -> train_models; elegir, ajustar o ensamblar el final -> finalize_model.\n"
        "- Comparar intentos -> list_runs; umbral de decisión -> set_threshold.",
        SHARED + ("recommend_strategy", "update_strategy", "train_models", "finalize_model", "list_runs",
                  "set_threshold"),
        ("estrategia", "entrenamiento")),
    AgentSpec(
        "explicador", "Explicador", "💡",
        "experto en explicabilidad y producción: por qué predice el modelo (SHAP), diagnósticos "
        "(sobreajuste, fuga), umbral y preparación para exportar",
        "- Importancia de variables y diagnósticos -> explain_model.\n"
        "- Comparar corridas -> list_runs; umbral precisión/recall -> set_threshold.",
        SHARED + ("explain_model", "list_runs", "set_threshold"),
        ("explicabilidad", "exportar")),
)}

DEFAULT_AGENT = "datos"


def for_step(step: str | None) -> AgentSpec:
    """The specialist that owns a UI step (the supervisor's default)."""
    return next((a for a in SPECIALISTS.values() if step in a.steps), SPECIALISTS[DEFAULT_AGENT])


def unassigned_tools() -> list[str]:
    """Registry tools no specialist can use (should be empty: checked by the tests)."""
    from eddie import tools

    owned = {t for a in SPECIALISTS.values() for t in a.tools}
    return sorted(set(tools.REGISTRY) - owned)

"""Jev advisor: quick, calibrated second opinions on the decisions a user makes in each step.

Every function sends only metadata (goal, column names, task, metrics, finding titles), never data
rows. Answers are cached per project in ``advisor.json`` so each distinct question costs one call.
They are advisory: nothing here changes the project; the UI uses them as defaults and badges.
"""

from __future__ import annotations

import hashlib
import json

from eddie.llm import decide as D
from eddie.project import Project


def enabled() -> bool:
    return D.backend_name() == "jev"


def _cache_path(project: Project):
    return project.dir / "advisor.json"


def _ask(project: Project, state, questions: dict) -> dict:
    """Jev answers for `questions`, cached by content. Raises JevError when Jev is unavailable."""
    key = hashlib.sha256(json.dumps([state, questions], sort_keys=True, default=str).encode()).hexdigest()[:24]
    path = _cache_path(project)
    try:
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return cache[key]
    dec = D.decide(state, questions, backend="jev", fallback=False)
    out = {"answers": dec.answers, "model": dec.model, "latency_ms": dec.latency_ms}
    cache[key] = out
    if len(cache) > 300:
        cache = dict(list(cache.items())[-300:])
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return out


def _base_state(project: Project) -> dict:
    return {"objetivo_de_negocio": project.goal or "(no definido)", "dataset": project.name,
            "columnas": project.raw().columns[:120], "variable_objetivo": project.target, "tarea": project.task}


def target_pick(project: Project, goal: str, candidates: list[dict]) -> dict | None:
    """Which candidate column best matches the business goal? -> {column, confidence, probabilities}."""
    cands = candidates[:8]
    if not cands or not (goal or "").strip():
        return None
    opts = {c["column"]: f"{c['task']}; " + "; ".join(c.get("reasons", [])[:3]) for c in cands}
    state = {**_base_state(project), "objetivo_de_negocio": goal}
    out = _ask(project, state, {"target": D.choice(
        "¿Qué columna debe ser la variable objetivo (lo que el modelo predice) para cumplir el objetivo de negocio? "
        "Debe ser el resultado que se quiere anticipar, no un identificador ni una causa.", opts)})
    a = out["answers"]["target"]
    return {"column": a["choice"], "confidence": a.get("confidence", 0), "probabilities": a.get("probabilities", {}),
            "latency_ms": out["latency_ms"]}


def leakage_check(project: Project, columns: list[str]) -> dict[str, float]:
    """Probability that each flagged column is genuine leakage (known only after the outcome)."""
    if not columns or not project.target:
        return {}
    qs = {f"c{i}": D.noul(
        f"La columna '{c}' predice casi perfecto a '{project.target}'. ¿Es una fuga de datos, es decir, información "
        f"que solo se conoce después (o como consecuencia) de '{project.target}' y no estará disponible al predecir?",
        true="Sí: se registra después del resultado o es consecuencia directa de él",
        false="No: es información legítima disponible antes del resultado")
        for i, c in enumerate(columns[:20])}
    out = _ask(project, _base_state(project), qs)
    return {c: float(out["answers"][f"c{i}"]["noul"]) for i, c in enumerate(columns[:20])}


FEATURE_LEVELS = ["No conviene: no aporta, es redundante o puede perjudicar",
                  "Opcional: beneficio dudoso",
                  "Recomendada: mejora el modelo (señal útil, limpieza necesaria o evita ruido/sobreajuste)"]


def feature_relevance(project: Project, suggestions: list[dict]) -> list[float | None]:
    """How advisable each feature-engineering suggestion is, 0-2 (index-aligned)."""
    if not suggestions:
        return []
    sub = suggestions[:25]
    qs = {f"f{i}": D.score(
        f"Para un modelo que predice '{project.target}' ({project.task}), ¿conviene aplicar este paso de "
        f"preparación de datos? Paso: {s['description']}. Motivo: {s['reason']}. Eliminar identificadores o "
        f"constantes y crear ratios con significado de negocio suelen ser buenas prácticas.", FEATURE_LEVELS)
        for i, s in enumerate(sub)}
    out = _ask(project, _base_state(project), qs)
    return [float(out["answers"][f"f{i}"]["score"]) for i in range(len(sub))] + [None] * (len(suggestions) - len(sub))


def _scalars(d: dict, depth: int = 0) -> dict:
    """Numeric metrics only (drops curves and matrices), rounded, at most two levels deep."""
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[k] = round(float(v), 4)
        elif isinstance(v, dict) and depth < 1:
            sub = _scalars(v, depth + 1)
            if sub:
                out[k] = sub
    return out


READINESS_LEVELS = ["No listo: hay problemas graves (fuga, sobreajuste, peor que el baseline)",
                    "Usable con reservas: revisar antes de producción",
                    "Listo para producción"]


def export_readiness(project: Project, run: dict, findings: list[dict]) -> dict:
    """Score 0-2 of how ready a trained model is for production, with confidence."""
    state = {**_base_state(project), "modelo": run.get("model_name"), "metrica_principal": run.get("primary_metric"),
             "puntaje_holdout": run.get("holdout_score"), "metricas": _scalars(run.get("metrics") or {}),
             "diagnosticos": [{"titulo": f.get("title"), "severidad": f.get("severity"), "detalle": f.get("detail")}
                              for f in findings],
             "pasos_de_features": len(project.feature_steps)}
    out = _ask(project, json.loads(json.dumps(state, default=str)),
               {"ready": D.score("¿Está este modelo listo para usarse en producción?", READINESS_LEVELS)})
    a = out["answers"]["ready"]
    return {"score": float(a["score"]), "confidence": a.get("confidence", 0), "level": round(float(a["score"])),
            "label": READINESS_LEVELS[min(2, max(0, round(float(a["score"]))))], "latency_ms": out["latency_ms"]}

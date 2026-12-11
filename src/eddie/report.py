"""Markdown report: dataset, insights, decisions, model comparison, SHAP and diagnostics."""

from __future__ import annotations

from datetime import datetime

from eddie import tracking
from eddie.agents import explain, insights
from eddie.agents.quality import dataset_quality
from eddie.project import Project
from eddie.runtime.features import describe_step


def _table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_(vacío)_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(r.get(c, "")).replace("|", "/").replace("\n", " ") for c in cols) + " |\n"
    return out


def build_markdown(project: Project, run_id: str | None = None) -> str:
    rid = run_id or project.best_run_id
    q = dataset_quality(project.data())
    md = [f"# EDDIE · Reporte del proyecto «{project.name}»",
          f"_Generado: {datetime.now():%Y-%m-%d %H:%M}_\n",
          "## 1. Datos",
          f"- Origen: `{project.source}`",
          f"- Dataset de modelado: **{q['rows']:,} filas × {q['columns']} columnas** · calidad {q['quality_score']}/100 · "
          f"nulos {q['missing_pct']}% · duplicados {q['duplicate_rows']}",
          "## 2. Objetivo",
          f"- Objetivo de negocio: {project.goal or '—'}",
          f"- Variable objetivo: **{project.target or '—'}** · tarea: **{project.task or '—'}**",
          "## 3. Insights principales"]
    ins = insights.generate(project.data(), project.target, project.task)[:12]
    md.append(_table([{"importancia": f"{i['score']:.0f}", "severidad": i["severity"], "hallazgo": i["title"],
                       "detalle": i["detail"]} for i in ins], ["importancia", "severidad", "hallazgo", "detalle"]))
    md.append("## 4. Feature engineering")
    md.append("\n".join(f"{n + 1}. {describe_step(s)}" for n, s in enumerate(project.feature_steps)) or "_Sin pasos._")
    if project.strategy:
        s = project.strategy
        md += ["## 5. Estrategia",
               f"- Motor: {s.get('engine')} · métrica: **{s.get('metric')}** · validación: {s.get('cv_scheme')} × "
               f"{s.get('folds')} · holdout {s.get('holdout')}",
               f"- Modelos evaluados: {', '.join(s.get('models', []))}",
               f"- Desbalance: {s.get('fix_imbalance')} · clusters como features: {s.get('cluster_features')}"]
    runs = tracking.list_runs(project.id)
    if runs:
        md.append("## 6. Corridas")
        md.append(_table([{"run": r["run_id"], "modelo": r["model_name"], "motor": r["engine"],
                           "métrica": r["primary_metric"], "cv": r["cv_score"], "holdout": r["holdout_score"]}
                          for r in runs], ["run", "modelo", "motor", "métrica", "cv", "holdout"]))
    if rid:
        run = tracking.get_run(rid)
        md.append(f"## 7. Modelo seleccionado: {run['model_name']}")
        md.append(_table([{"métrica": k, "holdout": v} for k, v in run["metrics"].get("holdout", {}).items()],
                         ["métrica", "holdout"]))
        if run["task"] != "clustering":
            try:
                sh = explain.shap_values(rid)
                md.append("### Variables más influyentes (SHAP)")
                md.append(_table([{"variable": c["column"], "importancia": c["importance"],
                                   "participación": f"{100 * c['share']:.1f}%"} for c in sh["by_column"][:15]],
                                 ["variable", "importancia", "participación"]))
            except Exception as exc:
                sh = None
                md.append(f"_SHAP no disponible: {exc}_")
            md.append("### Diagnóstico")
            md += [f"- **{d['title']}**: {d['detail']}" for d in explain.diagnostics(rid, sh)]
    md.append("## 8. Bitácora de decisiones")
    md.append(_table([{k: d[k] for k in ("ts", "step", "actor", "action", "rationale")}
                      for d in reversed(tracking.list_decisions(project.id))],
                     ["ts", "step", "actor", "action", "rationale"]))
    return "\n".join(md) + "\n"

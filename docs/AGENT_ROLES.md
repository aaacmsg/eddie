# Roles de los agentes

EDDIE se construye con un equipo de agentes de IA. **El humano es el director del proyecto**: define el problema y la arquitectura, prioriza, aprueba los issues y fusiona los PRs. Los agentes trabajan con un rol fijo en cada fase del ciclo.

Hay dos grupos de agentes:
- **Agentes de desarrollo**: construyen EDDIE. Son subagentes de Claude Code definidos en [`.claude/agents/`](../.claude/agents/) y coordinados por el skill [`milestone`](../.claude/skills/milestone/SKILL.md).
- **Agentes del producto**: trabajan dentro de EDDIE para el usuario final (ver [al final](#agentes-dentro-del-producto)).

## Equipo de desarrollo

| Rol | Quién | Responsabilidad | Entrega | Definición |
|---|---|---|---|---|
| **Director del proyecto** | Humano | Problema, outcome, arquitectura de alto nivel, prioridades. Aprueba issues, revisa y **fusiona** PRs. Da el feedback de las demos | Decisiones, aprobaciones, merges | — |
| **Planner** | Claude Code (subagente) | Convierte una idea en un issue con objetivo, alcance, restricciones y criterios de aceptación | Borrador de issue, criterios en `specs/acceptance-criteria.md` | [`planner.md`](../.claude/agents/planner.md) |
| **Architect** | Claude Code (subagente) | Diseño de cambios que cruzan capas; ADRs; diagrama final | Nota de diseño, `docs/adr/`, `specs/architecture.md` | [`architect.md`](../.claude/agents/architect.md) |
| **Developer** | Claude Code (sesión principal) | Implementa en una rama por issue, con commits pequeños | Código, commits, PR | [`milestone`](../.claude/skills/milestone/SKILL.md) |
| **QA / tester** | Claude Code (subagente) + Playwright | Una prueba por criterio, suite completa, recorrido en navegador | Pruebas, resultados, capturas | [`qa-tester.md`](../.claude/agents/qa-tester.md) |
| **UX reviewer** | Claude Code (subagente) | Claridad, textos en español, accesibilidad y colores de gráficos | Hallazgos con capturas | [`ux-reviewer.md`](../.claude/agents/ux-reviewer.md) |
| **Code reviewer** | Claude Code (subagente, solo lectura) | Revisa el diff: errores, fuga de datos, acuerdos de diseño, seguridad, pruebas | Comentario de revisión en el PR con veredicto | [`code-reviewer.md`](../.claude/agents/code-reviewer.md) |
| **Docs writer** | Claude Code (subagente) | Changelog, AI log, specs y cuerpo del PR | Documentación al día | [`docs-writer.md`](../.claude/agents/docs-writer.md) |
| **DevOps** | Claude Code (subagente) | CI, Docker con PyCaret, GitHub Pages, releases | Workflows y builds en verde | [`devops.md`](../.claude/agents/devops.md) |

## Ciclo del proyecto y quién actúa en cada fase

Fases de la guía del proyecto final. **R** = responsable, **A** = aprueba, **C** = consultado.

| Fase | Director | Planner | Architect | Developer | QA | UX | Reviewer | Docs | DevOps |
|---|---|---|---|---|---|---|---|---|---|
| Idea | **R** | C | | | | | | | |
| Descubrimiento | **R** | C | C | | | | | | |
| Requerimientos | A | **R** | C | | C | | | | |
| Backlog (issues) | A | **R** | | | | | | | |
| UX/UI | A | | | C | | **R** | | | |
| Arquitectura | A | C | **R** | C | | | | C | |
| Desarrollo | | | C | **R** | | | | | |
| Code review | A | | | C | | | **R** | | |
| Testing | | | | C | **R** | C | | | C |
| Deployment | A | | | | | | | | **R** |
| Feedback | **R** | C | | | | C | | | |
| Mejoras | A | **R** | C | C | | | | C | |
| Documentación | A | | | | | | | **R** | |

## Flujo de un cambio

```mermaid
flowchart LR
    D1([Director: idea o feedback]) --> P[planner<br/>borrador de issue]
    P --> A1{Director aprueba}
    A1 -- no --> P
    A1 -- sí --> I[Issue en GitHub]
    I --> AR[architect<br/>si cruza capas]
    AR --> DEV[developer<br/>rama + commits]
    I --> DEV
    DEV --> QA[qa-tester<br/>pruebas + navegador]
    QA --> UX[ux-reviewer<br/>si cambia la UI]
    UX --> CR[code-reviewer<br/>revisión del diff]
    QA --> CR
    CR -- hallazgos --> DEV
    CR -- aprobado --> DOC[docs-writer<br/>changelog, AI log, specs]
    DOC --> PR[PR con Closes #N<br/>+ revisión como comentario]
    PR --> CI[CI · devops]
    CI --> M{Director revisa<br/>y fusiona}
```

Para lanzarlo en Claude Code: *"usa el skill milestone para …"*, o invoca un rol directamente: *"usa el subagente code-reviewer sobre esta rama"*.

## Cómo se identifica quién hizo qué

| Dónde | Humano | Agente |
|---|---|---|
| Commits | Sin trailer de agente | Trailer `Co-Authored-By: Claude …` y, si existe, `Claude-Session: …` (autor `Claude <noreply@anthropic.com>` en las sesiones en la nube) |
| Issues | Creado por el director | Etiqueta `agente:claude`; los retroactivos llevan `retroactivo` |
| PRs | — | Sección **Autoría** de la plantilla: rol que implementó, quién revisó, decisiones tomadas sin el director |
| Merges | **Los decide el director** (desde su cuenta) | Solo los ejecuta si el director lo ordena explícitamente; queda anotado en el AI log |
| Bitácora de la app | `actor=user` | `actor=llm` (asistente) o `actor=mcp` (agente externo) |

Ver también [`docs/AGREEMENTS.md`](AGREEMENTS.md#identifying-human-and-agent-work).

## Agentes dentro del producto

| Agente | Tipo | Rol | Código |
|---|---|---|---|
| Supervisor | Reglas + Jev opcional | Reparte cada mensaje del chat entre 1 y 2 especialistas, con pizarra compartida | `src/eddie/llm/supervisor.py` |
| 📊 Datos · 🧪 Features · 🤖 Modelado · 💡 Explicador | LLM local (Qwen 2.5 3B), un rol y herramientas propias cada uno | EDA y limpieza · objetivo y features · estrategia y entrenamiento · SHAP, diagnósticos y producción | `src/eddie/llm/agents.py` |
| Revisor | Determinista + LLM si hace falta | Comprueba que cada cifra de la respuesta sale de las herramientas; corrige o avisa | `src/eddie/llm/supervisor.py` (`review`) |
| Orquestador (agente único) | LLM local | Modo sin multiagente: interpreta la intención, elige herramientas, explica resultados | `src/eddie/llm/orchestrator.py` |
| Jev (TypeSafe) | Decisor calibrado, API opcional | Elige la herramienta del chat (≥ 0.6) y aconseja en Objetivo, Insights, Features y Exportar | `src/eddie/llm/decide.py`, `advisor.py` |
| Calidad de datos | Determinista | Tipos, nulos, duplicados, puntaje de calidad | `src/eddie/agents/quality.py` |
| Estadística | Determinista | Distribuciones, percentiles, normalidad, correlaciones, pruebas contra el objetivo | `src/eddie/agents/stats.py` |
| Outliers | Determinista | IQR, z-score, Isolation Forest | `src/eddie/agents/outliers.py` |
| Análisis modular | Determinista | Columna, grupos, relaciones de outliers, segmentos, plan de limpieza | `src/eddie/agents/analysis.py` |
| Insights | Determinista | Hallazgos ordenados por importancia | `src/eddie/agents/insights.py` |
| Objetivo | Determinista | Candidatas a variable objetivo y tipo de problema | `src/eddie/agents/target.py` |
| Features | Determinista | Sugerencias de feature engineering | `src/eddie/agents/features.py` |
| Recomendación | Determinista | Modelos, validación, métrica, desbalance, ensambles | `src/eddie/agents/recommend.py` |
| Entrenamiento | Determinista | Leaderboard con CV, tuning, ensambles, holdout (nativo y PyCaret) | `src/eddie/agents/training.py` |
| Explicabilidad | Determinista | SHAP y diagnósticos con acciones | `src/eddie/agents/explain.py` |
| Trazabilidad | Determinista | Bitácora de decisiones y registro de corridas | `src/eddie/tracking.py` |

Los agentes deterministas calculan; los LLM explican y enrutan ([RN-04](../specs/business-rules.md)). Todos se exponen como herramientas por el mismo registro, en el chat y por MCP ([API](../specs/api.md)).

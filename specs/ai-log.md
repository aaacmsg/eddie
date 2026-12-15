# AI Development Log

Cómo se construyó EDDIE con agentes de IA, con el dueño del proyecto (Cesar Santiago) como director.

> **Fuentes.** Este log se reconstruyó el 14-dic-2026 a partir del historial de git, los 18 PRs, `docs/HANDOFF.md`, `docs/adr/0001-decisions.md` y la sesión de ese día. Los prompts exactos de las sesiones anteriores no se conservaron. Donde se cita lo que pidió el humano, sale de esas fuentes. La sección [Pendiente de completar por el director](#pendiente-de-completar-por-el-director) lista lo que solo él puede aportar.

## Resumen

| | |
|---|---|
| Periodo | 10-dic-2026 → 14-dic-2026, en 3 sesiones |
| Agente de desarrollo | Claude Code (modelo Claude Opus 5.5), con subagentes y herramientas por rol (ver [roles](#roles-de-los-agentes)) |
| IA dentro del producto | Qwen 2.5 3B en Ollama (local) y Jev de TypeSafe (API, opcional) |
| Commits del agente | 19 de 37 (los otros 18 son merges de PR). Todos llevan `Co-Authored-By: Claude` |
| PRs | 18 integrados (#1–#18), más #42–#45 y #47 del 14-dic |
| Issues | #19–#37 (registrados de forma retroactiva, uno por hito/PR), #38–#41 y #46 (error encontrado en revisión) |
| Pruebas | 10 en M1 → 59 al cierre (3 omitidas por diseño: PyCaret, Ollama en vivo, Jev en vivo) |
| Tamaño | ~7 100 líneas de Python en `src/` y `app.py` |

## Roles de los agentes

El humano define el problema, la arquitectura y las prioridades, revisa y decide. Los agentes ejecutan con un rol fijo por fase.

| Rol | Quién | Fases | Evidencia |
|---|---|---|---|
| **Director del proyecto** | Humano | Idea, problema, arquitectura de alto nivel, prioridades, revisión, aceptación | `docs/EDDIE_Problema_Outcome.md`, diagrama original, Jev en la arquitectura, cambios de tema visual, clave de Jev |
| **Planificador / arquitecto** | Claude Code | Requerimientos, backlog, arquitectura detallada, ADR | `docs/PLAN.md` (M0–M7), `docs/ARCHITECTURE.md`, ADR 0001 |
| **Desarrollador** | Claude Code | Desarrollo, una rama y un PR por hito | `feat/*`, PRs #1–#6, #9–#13, #15–#18 |
| **QA / tester** | Claude Code + Playwright (Chromium sin interfaz) | Testing, pruebas unitarias y de UI, recorrido en navegador | `tests/`, `scripts/qa_walkthrough.py`, PR #8, #14 |
| **Revisor de código** | Claude Code (autorrevisión documentada) y el humano al fusionar | Code review | Secciones "Verification" y "Known gaps" de cada PR; desde el 14-dic, subagente `code-reviewer` |
| **DevOps** | Claude Code | Docker, CI, GitHub Pages | PR #6, #18, #42 |
| **Documentador** | Claude Code | README, guías, specs, este log | PR #7, #14, #18, #43, #44 |
| **Asistente del producto** | Qwen 2.5 3B (Ollama) | Dentro de EDDIE: interpreta, elige herramientas, explica | `src/eddie/llm/orchestrator.py` |
| **Decisor calibrado** | Jev (TypeSafe) | Dentro de EDDIE: enruta el chat y aconseja en cada paso | `src/eddie/llm/decide.py`, `advisor.py` |

## Sesiones

### Sesión 1 · 10-dic 23:25 → 11-dic 01:14 (autónoma, nocturna)
**Encargo del humano:** construir el MVP de EDDIE a partir del problema, el outcome y el diagrama de arquitectura, de ser posible sobre PyCaret, y dejar un handoff para revisar en la mañana.

| Hora | Hito | Qué hizo el agente | Cómo lo verificó | PR / issue |
|---|---|---|---|---|
| 23:25 | M0 Scaffold | Plan por hitos, arquitectura, acuerdos de trabajo, ADR, `CLAUDE.md` | — | `0faca2d` / #19 |
| 23:30 | M1 Agentes base | Ingesta, calidad, estadística, outliers, insights, objetivo, estado y bitácora | 10 pruebas; la fuga plantada sale #1 | #1 / #20 |
| 23:44 | M2 Modelado | Recomendación con razones, features, motores nativo y PyCaret, SHAP, diagnósticos | 16 pruebas; SHAP coincide con el generador del demo | #2 / #21 |
| 00:00 | M3 LLM + MCP | 21 herramientas, orquestador Qwen, servidor MCP | 21 pruebas + prueba en vivo con qwen2.5:3b | #3 / #22 |
| 00:09 | M4 UI | 9 pasos en Streamlit, asistente, "Explicar con IA" | AppTest: todas las páginas y un flujo por clics | #4 / #23 |
| 00:12 | M5 Kedro | Export a Kedro con el mismo código de `runtime/` | `kedro run` en subproceso; holdout igual a 1e-6 | #5 / #24 |
| 00:43 | M6 Docker | Imagen Python 3.11 con PyCaret, compose, doc MCP | Suite completa y PyCaret dentro del contenedor | #6 / #25 |
| 00:43 | M7 Handoff | `docs/HANDOFF.md` | — | #7 / #26 |
| 00:59 | QA de UI | Recorrido con Playwright; corrige 3 defectos visuales | Recorrido repetido; capturas revisadas | #8 / #27 |
| 01:13 | Umbral + chat | Curva de umbral, umbral en `predict()` y en el export; chat persistente | 28 pruebas | #9 / #28 |

**Decisiones que el agente tomó sin el humano** (listadas en `HANDOFF.md` para que las revisara):
1. PyCaret como motor **opcional** en Docker, no como núcleo: el equipo solo permite Python 3.14 (Windows Smart App Control) y PyCaret exige ≤ 3.11.
2. Kedro para el "código listo para producción".
3. LLM por defecto `qwen2.5:3b` tras comparar con `qwen3:4b` en 3 tareas.
4. UI en español; código y docs en inglés.
5. Fusionar los PRs él mismo con merge commits (se registran con la cuenta del dueño).
6. Fijar `scikit-learn==1.7.2` en el equipo local.

### Sesión 2 · 13-dic 15:17 → 18:45 (con el director)
**Encargo del humano:** implementar la caja Jev del diagrama con su clave de TypeSafe, acelerar el asistente, ampliar el EDA, y cambiar el aspecto visual (primero madera/pasto, después oscuro nogal) hasta que le gustara.

| Hora | Trabajo | Qué hizo el agente | Cómo lo verificó | PR / issue |
|---|---|---|---|---|
| 15:17 | Jev: enrutamiento | Cliente TypeSafe, preguntas tipadas, respaldo local, umbral de confianza 0.6 | Pruebas con Jev simulado + en vivo: `make_chart` 0.99 en 1.2 s | #10 / #29 |
| 15:41 | Jev: consejos por paso | Objetivo, fuga, features, preparación para exportar | Pruebas de UI con Jev simulado + recorrido con Jev real | #11 / #30 |
| 15:49 | Velocidad | Streaming, `keep_alive`, precalentamiento | Primera respuesta 33.5 s → 5.1 s | #12 / #31 |
| 16:02 | Series de tiempo + calibración | `lag`/`rolling`/`diff` sin fuga; calibración con ECE | RMSE 197 → 128; ECE 0.133 → 0.033 | #13 / #32 |
| 16:10 | Capturas | Recorrido que espera la respuesta completa | Capturas revisadas | #14 / #33 |
| 17:37 | EDA modular | Tablero, análisis por columna/grupos/outliers/segmentos, limpieza sí/no | 49 pruebas + 3 pedidos en vivo al asistente | #15 / #34 |
| 17:52 | Tema madera | Paleta validada para daltonismo | Validador de paleta + recorrido | #16 / #35 |
| 18:28 | Tema oscuro | Tema nogal, animaciones, fragments | Recarga 2.3 s → 0.07 s; paleta revalidada | #17 / #36 |
| 18:45 | Sitio + lanzador | Inicio, 10 guías, docs, comando `eddie`, GitHub Pages | `test_site.py` + navegador a 1440 y 390 px | #18 / #37 |

### Sesión 3 · 14-dic (revisión contra la guía del proyecto final)
**Encargo del humano:** verificar que el repo funcione y cumpla la guía; después, montar CI, AI Development Log, issues, roles y specs.

| Trabajo | Qué hizo el agente | Cómo lo verificó |
|---|---|---|
| Revisión | Clonó el repo, instaló en Linux, corrió la suite, levantó la app y el servidor MCP, y comparó con la sección "Entregar" | 55 passed, 3 skipped; app y MCP responden |
| Issues | 19 issues retroactivos (#19–#37), uno por hito/PR, cerrados con enlace a su PR; 4 issues nuevos (#38–#41) | Cada issue enlaza su PR y commit |
| CI | `.github/workflows/ci.yml`: pytest en Python 3.11 y 3.13 | Verde en GitHub Actions en el PR #42 |
| Specs | `specs/` con outcome, arquitectura original y final, reglas de negocio, API, criterios de aceptación y modelo de datos; `tests/test_specs.py` | 59 passed; diagramas renderizados sin errores |
| Este log y `CHANGELOG.md` | Reconstrucción desde git, PRs y handoff | Fechas y números cotejados con `git log` y los PRs |
| Roles | `docs/AGENT_ROLES.md`, 7 subagentes en `.claude/agents/`, skill `milestone`, plantillas de issue y PR | `tests/test_agent_roles.py`; PR #45 |
| Revisión de código (rol en funcionamiento) | El subagente `code-reviewer` revisó el PR de specs (#43) y verificó 12 afirmaciones contra el código. Encontró 2 problemas importantes y 5 menores; su informe quedó como comentario en #43 | El developer aplicó los 7 puntos en #43 |
| Error encontrado por el revisor | Los pasos de features podían leer el objetivo por `a`, `b` o `sql_expr` (fuga del objetivo). Issue #46 → PR #47 con prueba de regresión | 57 passed en la rama del arreglo |

### Sesión 4 · 14-dic (asistente multiagente)
**Encargo del humano:** "¿mi app usa multiagentes? ¿Cómo podría implementarlo si no?"

| Trabajo | Qué hizo el agente | Cómo lo verificó |
|---|---|---|
| Diagnóstico | Leyó el código y respondió que no del todo: un solo agente LLM (`Orchestrator`) con herramientas y un enrutador. `src/eddie/agents/*` son módulos deterministas | Lectura de `orchestrator.py`, `decide.py` y `advisor.py` |
| Plan | Propuso supervisor + especialistas + revisor; el director aprobó el plan | Plan aprobado en la sesión |
| Implementación | `llm/agents.py` (4 especialistas), `llm/supervisor.py` (reglas → Jev → paso, pizarra, revisor), `Orchestrator` parametrizado, interruptor en la UI, `ask_agent` en MCP, ADR 0002 | `tests/test_multiagent.py` y suite completa en verde |
| Revisión de código | El subagente `code-reviewer` encontró 6 problemas importantes: un especialista podía ejecutar herramientas ajenas escritas como JSON; respuestas sin herramientas sin revisar; falsos positivos con miles en español (7.043); falsos negativos por el escalado ×100; enrutado por subcadenas ("oportunidad" iba a Modelado); errores ocultos en el segundo agente | Todos corregidos con pruebas de regresión (28 pruebas en `test_multiagent.py`) |
| Prueba en vivo | qwen2.5:3b: "tasa de abandono por contrato" → Datos usa `grouped_analysis` y el revisor verifica 6 cifras. La primera versión anunciaba la consulta sin ejecutarla e inventaba un enlace de imagen; se ajustó el prompt, se añadió el empujón ante promesas y se eliminan las imágenes falsas | Ejecución en vivo contra Ollama local |

**Merges del 14-dic:** el director revisó los PRs #42–#45 y #47 y ordenó fusionarlos. El agente ejecutó los merges desde su cuenta (`aaacmsg`), en orden, después de que CI pasara en cada uno. Los commits de los PRs conservan el trailer `Co-Authored-By: Claude`, y los merge commits son del director.

## Problemas que aparecieron y cómo se corrigieron

| Problema | Dónde | Corrección |
|---|---|---|
| Qwen 3B mandaba una pregunta de agregación a la herramienta equivocada | M3, prueba en vivo | Herramientas por paso, pistas explícitas y corrección automática de ejes |
| Qwen describía la herramienta en vez de llamarla | M6 | Un reintento con recordatorio y ruta determinista para "fija X como objetivo" |
| `qwen3:4b`: ~7 min por respuesta y su razonamiento se filtraba | M6, comparación | Se quedó `qwen2.5:3b` por defecto; se filtran bloques `<think>` |
| Qwen local decidía con 0.9 de confianza y se equivocaba | PR #10 | Enrutamiento solo con Jev; local opcional |
| Windows Smart App Control bloqueaba Pythons y DLLs nuevas | Todo el proyecto | Python 3.14 del sistema, scikit-learn 1.7.2, PyCaret en Docker |
| La sugerencia de partes de fecha borraba la columna de tiempo y desactivaba la validación temporal sin avisar | PR #13 | Se conserva la columna; prueba agregada |
| Encabezado del asistente cortado, ejes numéricos en la matriz de confusión, razones truncadas | PR #8, QA en navegador | Corregidos y verificados con capturas |
| El emoji del banner tumbaba el lanzador en consolas cp1252 de Windows | PR #18 | Corregido |
| La primera publicación de GitHub Pages falló | Actions, 13-dic | Se relanzó manualmente y pasó |
| Riesgo de llamar a la API de pago en las pruebas | PR #10 | `tests/conftest.py` bloquea Jev salvo con `EDDIE_JEV_TESTS=1` |
| Los pasos de features podían usar el objetivo en `a`, `b` o `sql_expr` (fuga del objetivo); la regla RN-13 lo daba por bloqueado | Revisión del agente `code-reviewer` en #43, 14-dic | Issue #46, corrección y prueba en #47 |
| La prueba de specs solo buscaba nombres y no detectaba cambios de parámetros | Misma revisión | Compara la tabla generada desde el código con la spec (#43) |

## Cómo se aseguró la calidad con IA
- **Los números no los inventa el LLM** (ADR 0001 §2): salen de agentes deterministas con pruebas; el LLM explica y enruta.
- **Cada PR declara cómo se verificó y qué no se verificó** ("Known gaps").
- **QA en navegador real** (Chromium sin interfaz) además de pruebas unitarias, porque las pruebas en verde no detectan problemas visuales.
- **Las decisiones autónomas del agente quedaron listadas** para revisión humana en `docs/HANDOFF.md`.
- **CI** desde el 14-dic: ningún PR se integra con pruebas rojas.
- **Specs verificadas por pruebas** (`tests/test_specs.py`).

## Lecciones
1. Un modelo local pequeño elige mejor entre pocas herramientas: el registro por paso cambió más la precisión que cambiar de modelo.
2. Un decisor calibrado (Jev) y un generador (Qwen) se complementan: uno decide en 1 s y el otro redacta.
3. Las pruebas pasaban mientras la interfaz se veía mal: el recorrido en navegador encontró defectos que las pruebas no ven.
4. Pedir al agente que escriba "Known gaps" y "decisiones tomadas sin ti" hace que la revisión humana sea rápida y honesta.
5. Los issues deben crearse **antes** del trabajo, no después: aquí se registraron de forma retroactiva.
6. Un agente revisor con un rol distinto al que escribió el código encuentra errores que el autor no vio: el primer uso del `code-reviewer` destapó una fuga del objetivo que llevaba días en `main` con todas las pruebas en verde.
7. Con un modelo de 3B, darle a cada especialista menos herramientas y una guía con un ejemplo de SQL cambió más el resultado que el propio patrón multiagente. El revisor de cifras es barato porque es determinista y solo llama al modelo cuando encuentra una cifra sin respaldo.

## Pendiente de completar por el director
- [ ] Prompts o instrucciones exactas que diste al inicio de cada sesión.
- [ ] Qué revisaste tú en cada PR y qué pediste cambiar.
- [ ] Horas invertidas por ti frente al tiempo de los agentes.
- [ ] Tu valoración: qué hizo bien la IA, qué tuviste que corregir.

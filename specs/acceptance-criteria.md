# Spec: criterios de aceptación

Formato *Dado / Cuando / Entonces*. Cada criterio dice cómo se verifica: una prueba automática (`tests/`), una prueba en vivo con Ollama o Jev, o el recorrido en navegador (`scripts/qa_walkthrough.py`). El issue y el PR de cada hito están en GitHub.

Estado: ✅ cubierto por prueba automática · 🔴 en vivo (requiere Ollama o Jev) · 👁️ recorrido en navegador.

## Ingesta y proyecto (M1 · #20 · PR #1)
| ID | Criterio | Verificación |
|---|---|---|
| CA-01 | Dado un CSV con `;` y fechas en texto, cuando se carga, entonces se detecta el separador y las fechas quedan como fecha | ✅ `test_core.py::test_ingest_semicolon_csv`, `test_core.py::test_ingest_csv_parses_dates_and_nulls` |
| CA-02 | Dada una base de datos, cuando se pide una consulta que no es `SELECT`/`WITH`, entonces se rechaza | ✅ `test_core.py::test_ingest_sql` |
| CA-03 | Dado un proyecto, cuando se fija el objetivo y se agregan features, entonces cada acción queda en la bitácora con actor | ✅ `test_core.py::test_project_lifecycle_and_decisions` |
| CA-04 | Dado cualquier paso de features, cuando se aplica, entonces `raw.parquet` no cambia | ✅ `test_specs.py::test_raw_dataset_is_never_modified` |

## EDA, insights y objetivo (M1, #34 · PR #1, #15)
| ID | Criterio | Verificación |
|---|---|---|
| CA-05 | Dado el demo de abandono, cuando se calculan los insights, entonces la fuga `cancellation_reason` sale primera y crítica | ✅ `test_core.py::test_insights_rank_leakage_first` |
| CA-06 | Dados los demos de abandono y de casas, cuando se piden candidatas a objetivo, entonces salen primero `churned` y `price` (regresión) | ✅ `test_core.py::test_target_suggestion` |
| CA-07 | Dada una columna cuyo nulo decide el objetivo, cuando se genera el plan de limpieza, entonces se recomienda eliminarla sin indicador | ✅ `test_analysis.py::test_cleaning_plan_and_leakage_via_nulls` |
| CA-08 | Dada una recomendación de limpieza, cuando el usuario responde sí o no, entonces se aplica (o no) y queda registrado | ✅ `test_analysis.py::test_decide_cleaning_yes_and_no_are_logged`, `test_ui.py::test_eda_board_and_cleaning_clicks` |
| CA-09 | Dado el EDA, cuando se fija un análisis en el tablero, entonces aparece en el paso y se puede quitar | ✅ `test_analysis.py::test_board_tools` |
| CA-10 | Dados outliers en varias columnas, cuando se analizan, entonces se reporta si coinciden entre columnas y con el objetivo | ✅ `test_analysis.py::test_outlier_relations` |

## Modelado (M2, #32 · PR #2, #9, #13)
| ID | Criterio | Verificación |
|---|---|---|
| CA-11 | Dado un objetivo desbalanceado, cuando se recomienda la estrategia, entonces se recomiendan modelos (incluida la línea base `dummy`), validación estratificada y ROC-AUC o PR-AUC según el desbalance | ✅ `test_modeling.py::test_recommendation_classification` |
| CA-12 | Dada una columna de tiempo, cuando se recomienda, entonces se usa `TimeSeriesSplit` | ✅ `test_modeling.py::test_recommendation_timeseries_and_small` |
| CA-13 | Dado un proyecto de clasificación, cuando se compara, finaliza y explica, entonces hay leaderboard, métricas de holdout, SHAP y diagnósticos | ✅ `test_modeling.py::test_compare_finalize_explain_classification` |
| CA-14 | Dados regresión y clustering, cuando se entrenan, entonces producen métricas propias (RMSE, silhouette) | ✅ `test_modeling.py::test_regression_and_clustering` |
| CA-15 | Dado un clasificador binario, cuando se guarda un umbral, entonces cambia las predicciones | ✅ `test_modeling.py::test_threshold_tuning` |
| CA-16 | Dadas features de rezago, cuando se calculan, entonces solo usan filas anteriores de su serie | ✅ `test_modeling.py::test_time_series_ops_use_only_previous_rows` |
| CA-17 | Dado un modelo con ECE > 0.05, cuando se calibra, entonces baja el ECE y desaparece el diagnóstico | ✅ `test_modeling.py::test_calibration` |
| CA-18 | Dado el motor PyCaret, cuando se entrena clasificación y regresión, entonces devuelve el mismo formato que el nativo | ✅ en Docker: `test_pycaret.py` |

## Asistente, Jev y MCP (M3, #22, #29–#31 · PR #3, #10–#12)
| ID | Criterio | Verificación |
|---|---|---|
| CA-19 | Dado el registro, cuando se generan los esquemas, entonces todos son JSON Schema válidos | ✅ `test_tools_mcp.py::test_schemas_are_valid` |
| CA-20 | Dado el asistente, cuando una herramienta cambia el proyecto, entonces la decisión queda con `actor=llm` | ✅ `test_tools_mcp.py::test_tool_flow_logs_llm_decisions` |
| CA-21 | Dado un cliente MCP, cuando crea un proyecto y llama herramientas, entonces responde por stdio | ✅ `test_tools_mcp.py::test_mcp_server_roundtrip` |
| CA-22 | Dado "fija X como objetivo", cuando se envía al chat, entonces se fija sin depender del LLM | ✅ `test_tools_mcp.py::test_fast_path_set_target` |
| CA-23 | Dada una respuesta en streaming, cuando incluye JSON de herramientas o `<think>`, entonces no se muestra | ✅ `test_tools_mcp.py::test_streaming_hides_json_and_collects_tool_calls` |
| CA-24 | Dado Jev con confianza < 0.6, cuando enruta, entonces Qwen recibe todas las herramientas del paso | ✅ `test_decide.py::test_route_restricts_tools_only_when_confident` |
| CA-25 | Dado que Jev falla, cuando se pide una decisión, entonces responde el respaldo local | ✅ `test_decide.py::test_decide_falls_back_to_local` |
| CA-26 | Dado Qwen en Ollama, cuando el usuario pide fijar el objetivo, entonces llama `set_target` | 🔴 `EDDIE_LLM_TESTS=1 pytest -k live` |
| CA-27 | Dada la clave de Jev, cuando se pregunta "grafica age por churned", entonces enruta a `make_chart` con alta confianza | 🔴 `EDDIE_JEV_TESTS=1 pytest tests/test_decide.py -k live` |

## Asistente multiagente (ADR 0002 · rama `feat/multiagent`)
| ID | Criterio | Verificación |
|---|---|---|
| CA-37 | Dado el registro de herramientas, cuando se arma cada especialista, entonces toda herramienta pertenece a alguno y cada especialista solo ve las suyas | ✅ `test_multiagent.py::test_every_tool_belongs_to_a_specialist_and_agents_see_only_theirs` |
| CA-38 | Dado un mensaje, cuando el supervisor lo reparte, entonces "grafica…" va a `datos`, "entrena" a `modelado` y "entrena y explica" a `modelado` → `explicador` | ✅ `test_multiagent.py::test_supervisor_rules` |
| CA-39 | Dados dos especialistas, cuando el segundo trabaja, entonces recibe la pizarra con lo que hizo el primero | ✅ `test_multiagent.py::test_handoff_passes_the_blackboard_and_logs_agent_actors` |
| CA-40 | Dada una respuesta con una cifra que no sale de las herramientas, cuando la revisa el revisor, entonces la marca y pide una corrección | ✅ `test_multiagent.py::test_reviewer_flags_invented_figures_and_accepts_tool_figures`, `test_multiagent.py::test_reviewer_corrects_with_the_model` |
| CA-41 | Dado un especialista que cambia el proyecto, cuando se registra, entonces el actor es `llm:<agente>` y la delegación queda como `supervisor` | ✅ `test_multiagent.py::test_specialist_change_is_logged_with_its_actor` |
| CA-43 | Dado un especialista, cuando el modelo pide una herramienta de otro agente, entonces no se ejecuta | ✅ `test_multiagent.py::test_specialist_cannot_run_another_agents_tools` |
| CA-44 | Dado un error en el segundo especialista, cuando termina, entonces se conserva la respuesta del primero, se avisa del error y se registra la delegación | ✅ `test_multiagent.py::test_second_agent_failure_keeps_partial_reply_and_logs` |
| CA-42 | Dado el modo multiagente apagado, cuando se usa el chat, entonces se comporta como el agente único | ✅ `test_multiagent.py::test_single_assistant_unchanged` |

## Interfaz y sitio (M4, #23, #27, #35–#37 · PR #4, #8, #16–#18)
| ID | Criterio | Verificación |
|---|---|---|
| CA-28 | Dado un proyecto entrenado y el LLM apagado, cuando se abre cada paso, entonces todos se renderizan sin error | ✅ `test_ui.py::test_all_pages_render` |
| CA-29 | Dado el demo, cuando el usuario hace clic de la ingesta a comparar modelos, entonces el flujo termina con leaderboard | ✅ `test_ui.py::test_guided_flow_by_clicking` |
| CA-30 | Dada una conversación, cuando se recarga la página, entonces el chat sigue ahí | ✅ `test_ui.py::test_chat_persistence` |
| CA-31 | Dado el sitio, cuando se revisan sus enlaces, entonces todos resuelven y no hay path traversal | ✅ `test_site.py` |
| CA-32 | Dado el flujo completo en un navegador, cuando se recorre, entonces no hay errores visibles | 👁️ `scripts/qa_walkthrough.py`, capturas en `docs/img/screens/` |

## Producción (M5, M6 · #24, #25 · PR #5, #6)
| ID | Criterio | Verificación |
|---|---|---|
| CA-33 | Dado un modelo entrenado, cuando se exporta y se ejecuta `kedro run`, entonces la métrica de holdout coincide con EDDIE (1e-6) y el pipeline de inferencia produce predicciones | ✅ `test_export.py::test_kedro_export_runs_and_matches` |
| CA-34 | Dado un proyecto entrenado, cuando se genera el reporte Markdown, entonces incluye las features y la bitácora de decisiones | ✅ `test_export.py::test_report` |

## Proceso (#38–#41)
| ID | Criterio | Verificación |
|---|---|---|
| CA-35 | Dado un PR hacia `main`, cuando se abre, entonces CI ejecuta la suite en Python 3.11 y 3.13 | GitHub Actions (`.github/workflows/ci.yml`, PR #42) |
| CA-36 | Dada la spec de API y de datos, cuando cambia una herramienta (nombre, parámetros, descripción), un campo de `Project` o una columna de SQLite, entonces las pruebas fallan hasta que se actualiza la spec | ✅ `test_specs.py` |

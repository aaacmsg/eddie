# Spec: reglas de negocio

Reglas que EDDIE hace cumplir. Cada una dice por qué existe, dónde está en el código y qué prueba la cubre (`tests/`).

## Trazabilidad y control

<a id="rn-01"></a>
### RN-01 · Toda acción que cambia el proyecto queda registrada
Fijar objetivo, agregar o quitar features, cambiar la estrategia, entrenar, aceptar o rechazar limpieza, guardar umbral y exportar escriben una fila en `decisions` con **actor** (`user`, `eddie`, `llm`, `llm:<agente>`, `supervisor`, `mcp`), razón y detalle.
- **Por qué:** el problema del proyecto es que "no queda registro de por qué se tomó cada decisión".
- **Código:** `Project.log` → `tracking.log_decision` (`src/eddie/project.py`, `src/eddie/tracking.py`); el actor llega desde `tools.call`.
- **Pruebas:** `test_core.py::test_project_lifecycle_and_decisions`, `test_tools_mcp.py::test_tool_flow_logs_llm_decisions`, `test_analysis.py::test_decide_cleaning_yes_and_no_are_logged`.

### RN-02 · La limpieza solo se aplica con un sí del usuario
El plan de limpieza recomienda (imputar, eliminar, recortar, deduplicar) con razón y alternativas, pero nada cambia hasta que el usuario responde **Sí** o **No**. El asistente debe presentar la recomendación y esperar la respuesta antes de llamar a `decide_cleaning`.
- **Código:** `tools.cleaning_plan`, `tools.decide_cleaning`, `Project.decide_cleaning`.
- **Pruebas:** `test_analysis.py::test_decide_cleaning_yes_and_no_are_logged`, `test_ui.py::test_eda_board_and_cleaning_clicks`.

### RN-03 · Jev aconseja, no decide
Las opiniones de Jev (objetivo, fuga, features, preparación para exportar) se muestran con su probabilidad y preseleccionan opciones, pero ningún cambio ocurre sin el usuario.
- **Código:** `src/eddie/llm/advisor.py`, páginas en `src/eddie/ui/`.
- **Pruebas:** `test_ui.py::test_pages_with_jev_advice`, `test_decide.py::test_advisor_caches_and_parses`.

## Cálculo y LLM

### RN-04 · Los números salen de agentes deterministas; el LLM explica y enruta
Estadísticas, pruebas, recomendaciones y entrenamiento son Python reproducible con semilla fija (`EDDIE_RANDOM_STATE=42`). El LLM interpreta la intención, elige herramientas y explica resultados. La app funciona completa con el LLM apagado.
- **Código:** `src/eddie/agents/`, `src/eddie/llm/orchestrator.py`.
- **Pruebas:** `test_ui.py::test_all_pages_render` (sin LLM), `test_modeling.py`.

### RN-05 · Enrutamiento con Jev solo con confianza suficiente
Si Jev elige una herramienta con confianza **≥ 0.6**, Qwen recibe solo esa herramienta. Para responder sin herramientas (pregunta conceptual) exige **≥ 0.8**, para no contestar de memoria preguntas sobre los datos. Por debajo, Qwen recibe todas las herramientas del paso.
- **Código:** `Orchestrator.ROUTE_MIN_CONFIDENCE`, `DIRECT_MIN_CONFIDENCE`, `Orchestrator.route`.
- **Pruebas:** `test_decide.py::test_route_restricts_tools_only_when_confident`, `test_decide.py::test_route_direct_answer_drops_tools`, `test_decide.py::test_routing_is_off_without_jev`.

### RN-06 · Cada paso ofrece pocas herramientas
El asistente de la app solo ve las herramientas del paso actual (`tools.STEP_TOOLS`): los modelos pequeños eligen mejor entre menos opciones. El servidor MCP expone todas.
- **Pruebas:** `test_tools_mcp.py::test_schemas_are_valid`.

### RN-07 · Una herramienta nunca tumba el chat
`tools.call` captura cualquier error y devuelve `{"error": ...}`; los argumentos desconocidos se descartan.
- **Pruebas:** `test_tools_mcp.py::test_json_tool_call_recovery`, `test_tools_mcp.py::test_tool_flow_logs_llm_decisions`.

## Privacidad y seguridad

### RN-08 · Local primero: ningún dato sale del equipo
Ollama corre en `localhost`. La única llamada externa es Jev, que solo se activa con `TYPESAFE_API_KEY` **y** el interruptor de la barra lateral, y **nunca recibe filas**: solo el mensaje, el paso, nombres de columnas, el objetivo, textos de sugerencias y métricas escalares.
- **Código:** `src/eddie/llm/decide.py`, `src/eddie/llm/advisor.py`.
- **Pruebas:** `test_decide.py::test_decide_uses_jev_when_key_present` (forma de la petición); `tests/conftest.py` bloquea la API real en las pruebas.

### RN-09 · SQL de solo lectura
Las consultas a bases de datos y la herramienta `query_data` solo aceptan `SELECT` o `WITH`. Las contraseñas de las URL se ocultan antes de registrarlas.
- **Código:** `ingest.load_sql`, `ingest.redact_url`, `tools.query_data`.
- **Pruebas:** `test_core.py::test_ingest_sql`.

### RN-10 · Las features en SQL se validan, nunca se ejecutan con `eval`
Las expresiones del usuario o del LLM se interpretan como expresiones SQL de Polars (`pl.sql_expr`).
- **Código:** `runtime/features.py` (`sql_expr`).
- **Pruebas:** `test_core.py::test_feature_runtime`.

## Calidad del modelo

### RN-11 · Los hallazgos se ordenan por cuánto pueden invalidar un modelo
Cada insight tiene un puntaje de 0 a 100: **crítico ≥ 80**, alto ≥ 60, medio ≥ 40, bajo < 40. La fuga de datos va primero (correlación |r| ≥ 0.95, asociación > 0.97 o información mutua > 80 % de la entropía del objetivo), luego el desbalance severo, nulos y outliers.
- **Código:** `src/eddie/agents/insights.py`.
- **Pruebas:** `test_core.py::test_insights_rank_leakage_first`.

### RN-12 · Fuga por nulos: se elimina la columna sin indicador
Si que una columna esté llena casi decide el objetivo (p. ej. `cancellation_reason`: 0 % vs 100 %), se marca como fuga y se recomienda eliminarla **sin** indicador de nulos, porque el indicador llevaría la fuga.
- **Pruebas:** `test_analysis.py::test_cleaning_plan_and_leakage_via_nulls`.

### RN-13 · Los pasos de features no pueden tocar el objetivo
Ningún paso puede modificar ni eliminar la variable objetivo, ni crear una feature que use su valor actual (p. ej. `diff` del objetivo). Sí se permiten `lag` y `rolling` del objetivo, porque solo miran filas pasadas. Las tareas supervisadas exigen un objetivo que exista en el dataset.
- **Código:** `Project.set_target`, `Project.add_feature_step`.
- **Pruebas:** `test_modeling.py::test_time_series_suggestions_and_training` (diferencia del objetivo bloqueada).
- **Estado:** la revisión de este PR encontró que los pasos con el objetivo en `a`, `b` o dentro de una expresión `sql_expr` se aceptaban (issue #46). La corrección y su prueba (test_feature_steps_cannot_read_the_target) están en el PR #47.

### RN-14 · Sin fuga temporal
Las features de series de tiempo (`lag`, `rolling`, `diff`) solo usan filas anteriores, ordenadas por la columna de tiempo y por serie. Con columna de tiempo, la validación es `TimeSeriesSplit`.
- **Pruebas:** `test_modeling.py::test_time_series_ops_use_only_previous_rows`, `test_modeling.py::test_recommendation_timeseries_and_small`.

### RN-15 · El preprocesamiento aprendido vive dentro del pipeline
Imputación, escalado, codificación y features de clusters se ajustan dentro de cada fold de validación cruzada, para evitar fuga. Las transformaciones fila a fila viven en los pasos de features.
- **Código:** `runtime/modeling.py`.
- **Pruebas:** `test_modeling.py::test_compare_finalize_explain_classification`.

### RN-16 · Diagnósticos que disparan acciones
| Diagnóstico | Condición | Acción sugerida |
|---|---|---|
| Sobreajuste | Brecha train vs holdout > 10 % | Regularizar / re-entrenar |
| Apenas supera la línea base | Mejora sobre el modelo `dummy` < 5 % | Volver a feature engineering |
| Una columna domina | > 60 % de la importancia SHAP con más de 3 columnas | Revisar fuga |
| Probabilidades poco calibradas | ECE > 0.05 | Calibrar y re-entrenar |
- **Código:** `src/eddie/agents/explain.py`.
- **Pruebas:** `test_modeling.py::test_compare_finalize_explain_classification`, `test_modeling.py::test_calibration`.

### RN-17 · El umbral guardado viaja con el modelo
En clasificación binaria, el umbral elegido se usa en `predict()` y se lleva al proyecto Kedro exportado.
- **Pruebas:** `test_modeling.py::test_threshold_tuning`.

## Producción

### RN-18 · Lo que se exporta es exactamente lo que se entrenó
`runtime/features.py` y `runtime/modeling.py` no importan nada de `eddie` y se copian tal cual al proyecto Kedro. La métrica de holdout de Kedro debe coincidir con la de EDDIE.
- **Pruebas:** `test_export.py::test_kedro_export_runs_and_matches` (coincide a 1e-6).

### RN-19 · El dataset original nunca se modifica
`data/raw.parquet` es inmutable; el dataset de modelado se deriva con `raw + feature_steps`.
- **Código:** `Project.raw`, `Project.data`.
- **Pruebas:** `test_specs.py::test_raw_dataset_is_never_modified`.

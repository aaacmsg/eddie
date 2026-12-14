# Spec: outcome

## Problema
Hay demasiadas pruebas estadísticas, técnicas y métricas. Elegir la ruta correcta hasta un buen modelo es difícil:
- No es claro qué pruebas aplicar según el tipo de datos y el objetivo.
- Hay muchos modelos posibles y no es obvio cuál conviene.
- Comparar métricas entre intentos es confuso y se pierde el hilo.

Además, el EDA y el seguimiento de métricas son tediosos: se repite el mismo código en cada proyecto y no queda registro de por qué se tomó cada decisión.

## Usuario
Analista o científico de datos (también estudiante) que tiene un dataset tabular y una pregunta de negocio, y quiere llegar a un modelo explicado sin escribir el mismo código de siempre ni enviar sus datos a la nube.

## Outcome
El usuario carga un dataset y EDDIE lo guía, en lenguaje natural, por una ruta clara desde el EDA hasta un modelo listo para producción:
1. Ejecuta el EDA automáticamente: calidad, distribuciones, percentiles, outliers, segmentos.
2. Prioriza los hallazgos por cuánto pueden invalidar un modelo (fuga de datos primero).
3. Recomienda pruebas, transformaciones, modelos, validación y métrica, y explica por qué.
4. Entrena, compara y da seguimiento a cada modelo en un solo lugar.
5. Explica el modelo (SHAP, diagnósticos) y propone correcciones aplicables en un clic.
6. Exporta un proyecto **Kedro** que reproduce exactamente el modelo.
7. Registra cada decisión (usuario, EDDIE o IA) para revisar y reproducir el análisis.

Todo corre en local con Ollama y Qwen. Jev (opcional) mejora las decisiones del asistente sin enviar filas de datos.

## Métricas de éxito

| Métrica | Cómo se mide | Resultado observado |
|---|---|---|
| Tiempo de dataset a modelo evaluado | Recorrido del demo de abandono (`docs/HANDOFF.md`, 5 minutos) | ~5 min con clics, sin escribir código |
| El usuario entiende por qué se eligió el modelo | Cada recomendación trae su razón; SHAP y diagnósticos en el paso 8 | Factores SHAP del demo coinciden con el generador de datos |
| Decisiones registradas y comparables | Bitácora con actor y razón; historial de corridas | 100 % de las acciones que cambian estado (RN-01) |
| Detecta problemas que invalidan un modelo | Fuga plantada en el demo | `cancellation_reason` sale #1 como crítica |
| Producción idéntica a lo entrenado | Holdout en Kedro vs EDDIE | Igual a 1e-6 (`test_export.py`) |
| Asistente utilizable en CPU | Primera respuesta conceptual | 33.5 s → 5.1 s con Jev y streaming |

## Fuera de alcance (backlog)
- Flujo de n8n funcionando (documentado en `docs/INTEGRATIONS.md`, sin probar)
- Modelos de deep learning y pronóstico multi-paso
- Autenticación multiusuario

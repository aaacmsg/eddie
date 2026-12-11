# EDDIE: Exploratory Data Analysis & Intelligence Engine

## Problema
Hay demasiadas pruebas estadísticas, técnicas y métricas disponibles. Por eso, elegir la ruta correcta hasta un buen modelo se vuelve difícil:
- No es claro qué pruebas aplicar según el tipo de datos y el objetivo.
- Hay muchos modelos posibles y no es obvio cuál conviene para cada caso.
- Comparar métricas entre varios intentos es confuso y se pierde el hilo.

Además, el EDA y el seguimiento de métricas son tediosos. Se repite el mismo código en cada proyecto y no queda registro de por qué se tomó cada decisión.

## Outcome (resultado para el usuario)
El usuario carga un dataset y EDDIE le guía, en lenguaje natural, por una ruta clara desde el EDA hasta el modelo:
- Ejecuta el EDA de forma automática: calidad de datos, distribuciones, percentiles y outliers.
- Recomienda las pruebas, transformaciones y modelos adecuados según los datos y el objetivo, y explica por qué.
- Entrena, compara y da seguimiento a las métricas de cada modelo en un solo lugar.
- Registra cada decisión para que el análisis se pueda revisar y reproducir.

Todo corre en local con Ollama y Qwen, así que los datos no salen del equipo del usuario.

## Métricas de éxito
- Menos tiempo desde que se carga el dataset hasta tener un modelo evaluado.
- El usuario entiende por qué se eligió el modelo final.
- Las métricas y decisiones de cada intento quedan registradas y se pueden comparar.

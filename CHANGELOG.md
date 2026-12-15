# Changelog

Cambios notables de EDDIE. Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/). Cada entrada enlaza su PR; el detalle de cómo se construyó está en el [AI Development Log](specs/ai-log.md).

## [Sin publicar] · 2026-12-14
### Agregado
- CI en GitHub Actions: pytest en Python 3.11 y 3.13 en cada PR y push a `main` ([#42](https://github.com/aaacmsg/eddie/pull/42)).
- `specs/`: outcome, arquitectura original y final, reglas de negocio, API, criterios de aceptación y modelo de datos, con `tests/test_specs.py` ([#43](https://github.com/aaacmsg/eddie/pull/43)).
- AI Development Log (`specs/ai-log.md`) y este changelog ([#44](https://github.com/aaacmsg/eddie/pull/44)).
- Roles de los agentes de desarrollo, subagentes en `.claude/agents/` y plantillas de issue y PR ([#45](https://github.com/aaacmsg/eddie/pull/45)).
- Issues #19–#37 registrados de forma retroactiva para cada hito y PR.
- **Asistente multiagente**:
  - un supervisor reparte cada mensaje entre los especialistas 📊 Datos, 🧪 Features, 🤖 Modelado y 💡 Explicador, cada uno con su rol y sus herramientas, y les pasa una pizarra compartida;
  - un revisor comprueba que las cifras salgan de los resultados y, si no, corrige o avisa;
  - la bitácora registra el actor `llm:<agente>`;
  - nuevo interruptor 🤝 Modo multiagente (`EDDIE_MULTIAGENT`) y nueva herramienta MCP `ask_agent`;
  - ADR 0002 (rama `feat/multiagent`).
  - **Cambia el comportamiento por defecto**: el modo multiagente viene activado. Con Jev, el supervisor puede consultarlo además del especialista. `EDDIE_MULTIAGENT=0` vuelve al agente único.
### Corregido
- Los pasos de features ya no pueden leer el objetivo por `a`, `b`, `group_by`, `order_by` ni dentro de `sql_expr`; antes eso filtraba la etiqueta a las features. Lo encontró el agente `code-reviewer` ([#47](https://github.com/aaacmsg/eddie/pull/47), issue #46).

## [0.2.0] · 2026-12-13
### Agregado
- Jev (TypeSafe) como capa de decisión: elige la herramienta del asistente con probabilidad calibrada ([#10](https://github.com/aaacmsg/eddie/pull/10)).
- Consejos de Jev en Objetivo, Insights, Features y Exportar ([#11](https://github.com/aaacmsg/eddie/pull/11)).
- Features de series de tiempo (`lag`, `rolling`, `diff`), demo de ventas de tiendas y calibración de probabilidades ([#13](https://github.com/aaacmsg/eddie/pull/13)).
- EDA modular: tablero por paso, análisis por columna, grupos, outliers y segmentos, plan de limpieza con sí/no registrado, detección de fuga por nulos ([#15](https://github.com/aaacmsg/eddie/pull/15)).
- Sitio de inicio, 10 guías y documentación en GitHub Pages; comando `eddie` que abre sitio y app ([#18](https://github.com/aaacmsg/eddie/pull/18)).
### Cambiado
- Respuestas del asistente en streaming, modelo siempre cargado y precalentado: primera respuesta 33.5 s → 5.1 s ([#12](https://github.com/aaacmsg/eddie/pull/12)).
- Tema visual madera/pasto ([#16](https://github.com/aaacmsg/eddie/pull/16)) y después oscuro nogal con animaciones; recargas 2.3 s → 0.07 s ([#17](https://github.com/aaacmsg/eddie/pull/17)).
- Capturas nuevas y recorrido de QA más robusto ([#14](https://github.com/aaacmsg/eddie/pull/14)).
### Corregido
- La sugerencia de partes de fecha borraba la columna de tiempo y desactivaba la validación temporal ([#13](https://github.com/aaacmsg/eddie/pull/13)).
- El lanzador fallaba en consolas Windows cp1252 por un emoji ([#18](https://github.com/aaacmsg/eddie/pull/18)).

## [0.1.0] · 2026-12-11
### Agregado
- Estructura del repositorio, plan por hitos, arquitectura, acuerdos y ADR (`0faca2d`).
- Agentes base: ingesta de archivos y SQL, calidad, estadística, outliers, insights ordenados, objetivo, estado del proyecto y bitácora ([#1](https://github.com/aaacmsg/eddie/pull/1)).
- Modelado: recomendación con razones, features sugeridas, motores nativo y PyCaret, ensambles, SHAP y diagnósticos ([#2](https://github.com/aaacmsg/eddie/pull/2)).
- Registro de herramientas, orquestador Qwen/Ollama y servidor MCP ([#3](https://github.com/aaacmsg/eddie/pull/3)).
- Interfaz Streamlit de 9 pasos con asistente ([#4](https://github.com/aaacmsg/eddie/pull/4)).
- Export a proyecto Kedro ([#5](https://github.com/aaacmsg/eddie/pull/5)).
- Imagen Docker con PyCaret y documentación de integraciones MCP ([#6](https://github.com/aaacmsg/eddie/pull/6)).
- Handoff ([#7](https://github.com/aaacmsg/eddie/pull/7)).
- Ajuste del umbral de decisión y chat persistente ([#9](https://github.com/aaacmsg/eddie/pull/9)).
### Corregido
- Encabezado del asistente cortado, ejes de la matriz de confusión y razones truncadas, encontrados con QA en navegador ([#8](https://github.com/aaacmsg/eddie/pull/8)).

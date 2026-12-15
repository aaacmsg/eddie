# EDDIE: Exploratory Data Analysis & Intelligence Engine

[![CI](https://github.com/aaacmsg/eddie/actions/workflows/ci.yml/badge.svg)](https://github.com/aaacmsg/eddie/actions/workflows/ci.yml)

Plataforma inteligente y multiagente, **100 % local**, que guía al usuario desde un dataset crudo hasta un modelo de ML explicado y listo para producción, mediante una interfaz visual por pasos y un asistente en lenguaje natural (Ollama + Qwen).

**🌐 Guía y documentación: [aaacmsg.github.io/eddie](https://aaacmsg.github.io/eddie/)**

> *A local, LLM-guided, multi-agent platform that takes you from a raw dataset (CSV / Parquet / Excel / SQL table) to an explained, production-ready model (Kedro export), with every decision logged.*

![Arquitectura](docs/img/architecture.jpg)

## Capturas

| Tablero de análisis (EDA modular) | Limpieza con sí / no registrado |
|---|---|
| ![](docs/img/screens/03_eda_tablero.png) | ![](docs/img/screens/03_eda_limpieza.png) |
| **Outliers y sus relaciones** | **Segmentos recomendados** |
| ![](docs/img/screens/03_eda_outliers.png) | ![](docs/img/screens/03_eda_segmentos.png) |
| **Insights priorizados** | **Explicabilidad (SHAP + diagnóstico)** |
| ![](docs/img/screens/04_insights.png) | ![](docs/img/screens/08_explicabilidad.png) |
| **Estrategia recomendada** | **Asistente que consulta los datos** |
| ![](docs/img/screens/06_estrategia.png) | ![](docs/img/screens/11_chat.png) |
| **Jev elige la variable objetivo** | **Jev recomienda features** |
| ![](docs/img/screens/02_objetivo_jev.png) | ![](docs/img/screens/05_features.png) |
| **Umbral y calibración** | **Jev evalúa si el modelo está listo** |
| ![](docs/img/screens/08_calibracion.png) | ![](docs/img/screens/09_exportar.png) |

## ¿Qué hace?

| Paso | EDDIE |
|---|---|
| 1. Ingesta | Carga CSV / Parquet / Excel o conecta a una base de datos (SQLAlchemy) y elige tabla o consulta |
| 2. Objetivo | Sugiere la variable objetivo y el tipo de problema (clasificación / regresión / clustering) y explica por qué |
| 3. EDA | **Tablero modular**: análisis por dataset, por columna y por grupos; % de outliers y si se relacionan entre columnas o con el objetivo; segmentos (clusters) recomendados; **plan de limpieza** (imputar media/mediana/moda, eliminar, recortar) que confirmas con **sí / no** y queda en la bitácora. Pide al asistente *“agrega al tablero…”* y el panel se fija |
| 4. Insights | Hallazgos **ordenados por importancia** (fuga de datos, desbalance, nulos, ...) con acción sugerida aplicable en un clic |
| 5. Feature engineering | Features sugeridas y manuales (fechas, log, indicadores de nulos, ratios, expresiones SQL; **series de tiempo**: lags, medias móviles y diferencias por serie), declarativas y reproducibles |
| 6. Estrategia | Algoritmos recomendados, esquema de validación, métrica, desbalance, **calibración de probabilidades**, ensambles, clusters como features |
| 7. Entrenamiento | Leaderboard con validación cruzada, tuning, blend/stack, holdout, historial de corridas |
| 8. Explicabilidad | SHAP, matriz de confusión, ROC, umbral de decisión, curva de calibración, residuos y diagnósticos con "aplicar y re-entrenar" |
| 9. Exportar | Proyecto **Kedro** listo para producción, modelo `.joblib` y reporte Markdown |

En cada paso hay un **asistente (Qwen vía Ollama)** que responde preguntas, consulta los datos, dibuja gráficos y ejecuta herramientas. Todo queda en el **registro de decisiones**.

## Diseño

Tema oscuro "nogal": fondos café profundo, acentos verdes intensos, texto blanco en tipografía sans moderna y animaciones suaves (entrada de contenido, tarjetas que se elevan, botones con brillo). La paleta de gráficos está validada para daltonismo sobre el fondo oscuro (`.streamlit/config.toml`, plantilla Plotly `eddie_dark`). Las secciones del EDA se calculan solo al abrirlas y el chat se re-ejecuta por separado, así que interactuar no recarga la página.

## Inicio rápido

```bash
# 1. LLM local
ollama pull qwen2.5:3b

# 2. Entorno (Python >= 3.10)
python -m venv .venv
.venv/Scripts/activate        # Windows  (source .venv/bin/activate en Linux/Mac)
pip install -e ".[dev,kedro]"

# 3. Iniciar: guía en http://localhost:8500 y app en http://localhost:8501 (abre el navegador)
eddie                         # o solo la app: streamlit run app.py
```

### Con PyCaret (Docker, Python 3.11)
```bash
docker compose -f docker/compose.yml up --build
# guía http://localhost:8500 · app http://localhost:8501  (usa Ollama del host)
```

### Servidor MCP (Claude Desktop, n8n, otros agentes)
```bash
python -m eddie.mcp_server            # stdio
python -m eddie.mcp_server --http     # streamable HTTP en :8765
```

## Cómo funciona por dentro

- **Agentes deterministas** (`src/eddie/agents/`): calidad, estadística, outliers, insights, objetivo, features, recomendación, entrenamiento, explicabilidad. Todo número sale de aquí: reproducible y testeado.
- **Asistente multiagente** (`src/eddie/llm/`): un **supervisor** reparte cada mensaje entre especialistas LLM (📊 Datos, 🧪 Features, 🤖 Modelado, 💡 Explicador), cada uno con su rol y sus herramientas, y les pasa una pizarra compartida. Un **revisor** comprueba que cada cifra salga de los resultados. La bitácora registra qué agente hizo cada cambio (`llm:<agente>`). Funciona con Qwen vía Ollama; con `EDDIE_MULTIAGENT=0` vuelve al agente único. Si Ollama no está, la app sigue funcionando. Ver [ADR 0002](docs/adr/0002-multiagent.md).
- **Decisiones con Jev** (`src/eddie/llm/decide.py`, opcional): si defines `TYPESAFE_API_KEY`, [Jev](https://en.wikipedia.org/wiki/Jev_(AI_model)) (TypeSafe) decide en ~1 s qué herramienta debe usar el asistente y da una segunda opinión calibrada en cada paso: qué columna es el objetivo, si una fuga es real, qué features convienen y si el modelo está listo para producción. Nunca envía filas de datos (solo nombres de columnas, objetivo y métricas). Sin clave, todo sigue en local.
- **Registro de herramientas** (`src/eddie/tools.py`): las mismas 29 herramientas alimentan el chat de la app y el **servidor MCP**.
- **Motores de entrenamiento**: nativo (scikit-learn / LightGBM / XGBoost) y **PyCaret** (imagen Docker, Python 3.11), con la misma interfaz.
- **Runtime exportable** (`src/eddie/runtime/`): los pasos de features y el pipeline de modelo se copian tal cual al proyecto **Kedro** exportado; el resultado en producción es idéntico al de EDDIE.
- **Trazabilidad**: cada decisión (usuario, EDDIE o LLM) queda en SQLite y en el reporte.

## Tests

```bash
python -m pytest                       # ~2 min: agentes, modelado, herramientas/MCP, UI (AppTest), export Kedro
EDDIE_LLM_TESTS=1 python -m pytest -k live   # prueba en vivo con Ollama
docker run --rm eddie:latest python -m pytest tests/test_pycaret.py   # motor PyCaret
```

En GitHub, el workflow [CI](.github/workflows/ci.yml) ejecuta la suite completa con Python 3.11 y 3.13 en cada PR y en cada push a `main`. Las pruebas que necesitan Ollama o la clave de Jev se omiten allí.

## Documentación
- **[Specs](specs/)**: [outcome](specs/outcome.md) · [arquitectura original y final](specs/architecture.md) · [reglas de negocio](specs/business-rules.md) · [API](specs/api.md) · [criterios de aceptación](specs/acceptance-criteria.md) · [modelo de datos](specs/data-model.md)
- **[AI Development Log](specs/ai-log.md)** · [Historial de cambios](CHANGELOG.md)
- [Roles de los agentes](docs/AGENT_ROLES.md) (subagentes en `.claude/agents/`)
- [Plan e hitos](docs/PLAN.md)
- [Arquitectura](docs/ARCHITECTURE.md)
- [Acuerdos de trabajo](docs/AGREEMENTS.md)
- [Decisiones técnicas (ADR)](docs/adr/0001-decisions.md)
- [Problema y outcome](docs/EDDIE_Problema_Outcome.md)
- [Integraciones (MCP / n8n)](docs/INTEGRATIONS.md)
- [Handoff](docs/HANDOFF.md)

## Stack
Python · Polars · Streamlit · Plotly · scikit-learn · LightGBM · XGBoost · PyCaret · SHAP · Ollama (Qwen) · MCP · Kedro · SQLite

Proyecto final · Cesar Santiago · DSaIA-1GS242

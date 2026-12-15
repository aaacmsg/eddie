# Spec: modelo de datos

Todo vive en la carpeta del workspace (`EDDIE_HOME`, por defecto `./workspace`). No hay servidor de base de datos: un archivo SQLite para la trazabilidad y una carpeta por proyecto.

```
workspace/
├── eddie.db                         # SQLite: decisions + runs
├── projects/<project_id>/
│   ├── project.json                 # estado del proyecto (clase Project)
│   ├── chat.json                    # historial del asistente
│   ├── data/raw.parquet             # dataset ingerido, nunca se modifica
│   └── models/<run_id>.joblib       # un pipeline entrenado por corrida
└── exports/<paquete>/               # proyecto Kedro exportado (+ .zip)
```

## Diagrama entidad-relación

```mermaid
erDiagram
    PROJECT ||--o{ DECISION : "registra"
    PROJECT ||--o{ RUN : "entrena"
    PROJECT ||--|| RAW_DATASET : "data/raw.parquet"
    PROJECT ||--o{ FEATURE_STEP : "feature_steps (orden)"
    PROJECT ||--o{ ANALYSIS : "analyses (tablero)"
    PROJECT ||--o{ CLEANING_DECISION : "cleaning"
    PROJECT ||--o{ CHAT_MESSAGE : "chat.json"
    RUN ||--|| MODEL_ARTIFACT : "models/run_id.joblib"
    RUN }o--o{ FEATURE_STEP : "spec.feature_steps (copia)"

    PROJECT {
        string id PK "slug-nombre + 6 hex"
        string name
        string created_at "ISO 8601 UTC"
        json source "archivo, demo o SQL (sin contraseña)"
        string goal "objetivo de negocio en texto"
        string target "nullable"
        string task "classification | regression | clustering"
        any positive_class
        string time_column "nullable"
        json strategy "modelos, métrica, CV, desbalance, calibración..."
        string best_run_id "nullable"
        string current_step
    }
    DECISION {
        int id PK
        string project_id FK
        string ts "ISO 8601 UTC"
        string step "ingesta ... exportar"
        string action "set_target, add_feature_step, ..."
        string actor "user | eddie | llm | llm:agente | supervisor | mcp"
        string rationale
        json payload
    }
    RUN {
        string run_id PK
        string project_id FK
        string ts
        string engine "native | pycaret"
        string task
        string model_key
        string model_name
        string primary_metric
        float cv_score
        float holdout_score
        json metrics "holdout, train, curvas, calibración, umbral"
        json spec "modelo, params, miembros, estrategia, feature_steps"
        string artifact "ruta del .joblib"
    }
    FEATURE_STEP {
        string op "drop, log1p, ratio, sql_expr, lag, rolling, diff, ..."
        json args "columnas, expresión, ventana, group_by..."
    }
    ANALYSIS {
        string id
        string step
        string kind "column, grouped, outliers, segments, cleaning, chart, ..."
        string title
        string created_by "actor"
    }
    CLEANING_DECISION {
        string recommendation_id PK
        bool accepted
        int option
        string reason
        string ts
    }
```

## SQLite: `eddie.db`

Definido en `src/eddie/tracking.py` (`_SCHEMA`). Las tablas se crean al abrir la conexión.

### `decisions`: bitácora de decisiones

| Columna | Tipo | Nulo | Descripción |
|---|---|---|---|
| `id` | INTEGER PK AUTOINCREMENT | no | Orden de registro |
| `project_id` | TEXT | no | Proyecto (índice `ix_dec_project`) |
| `ts` | TEXT | no | Fecha y hora UTC, ISO 8601 |
| `step` | TEXT | no | Paso de la UI donde ocurrió |
| `action` | TEXT | no | Acción (ver tabla abajo) |
| `actor` | TEXT | no | Quién decidió: `user`, `eddie`, `llm` (agente único), `llm:<agente>` (especialista: `datos`, `features`, `modelado`, `explicador`), `supervisor` (delegación) o `mcp` |
| `rationale` | TEXT | sí | Razón en lenguaje natural |
| `payload` | TEXT (JSON) | sí | Detalle: paso de feature, estrategia, métricas... |

Acciones registradas por paso:

| Paso | Acciones |
|---|---|
| ingesta | `create_project` |
| objetivo | `set_goal`, `set_target` |
| eda | `cleaning_accept`, `cleaning_reject`, `cleaning_reopen` |
| cualquier paso | `add_analysis`, `remove_analysis` (con el paso del tablero donde se fijó el panel) |
| features | `add_feature_step`, `remove_feature_step` |
| estrategia | `set_strategy` |
| entrenamiento | `compare_models`, `train_model` |
| explicabilidad | `set_threshold` |
| exportar | `export_kedro` |

### `runs`: registro de corridas de entrenamiento

| Columna | Tipo | Descripción |
|---|---|---|
| `run_id` | TEXT PK | Identificador de la corrida |
| `project_id` | TEXT | Proyecto (índice `ix_runs_project`) |
| `ts` | TEXT | Fecha y hora UTC |
| `engine` | TEXT | `native` (scikit-learn / LightGBM / XGBoost) o `pycaret` |
| `task` | TEXT | `classification`, `regression` o `clustering` |
| `model_key` / `model_name` | TEXT | Modelo (`ensemble` para voting/stacking) |
| `primary_metric` | TEXT | Métrica elegida en la estrategia |
| `cv_score` | REAL | Puntaje de validación cruzada |
| `holdout_score` | REAL | Puntaje en el holdout |
| `metrics` | TEXT (JSON) | Métricas de holdout y train, matriz de confusión, ROC, curva de umbral, calibración (Brier, ECE) |
| `spec` | TEXT (JSON) | Todo lo necesario para reproducir: modelo, parámetros, miembros del ensamble, estrategia y pasos de features |
| `artifact` | TEXT | Ruta del pipeline `.joblib` |

## `project.json`: clase `Project`

Definida en `src/eddie/project.py` (dataclass, se serializa completa con `asdict`).

| Campo | Tipo | Descripción |
|---|---|---|
| `id` | str | `slug(nombre)-xxxxxx` |
| `name` | str | Nombre visible |
| `created_at` | str | ISO 8601 UTC |
| `source` | dict | Origen del dataset (archivo, demo o SQL; la contraseña de la URL se oculta) |
| `goal` | str | Objetivo de negocio escrito por el usuario |
| `target` | str \| None | Variable objetivo |
| `task` | str \| None | `classification`, `regression` o `clustering` |
| `positive_class` | Any | Clase positiva en clasificación binaria |
| `time_column` | str \| None | Columna de tiempo (activa validación temporal y features de series) |
| `feature_steps` | list[dict] | Pasos de features declarativos, en orden |
| `strategy` | dict | Modelos, métrica, validación, desbalance, calibración, ensambles, motor |
| `run_ids` | list[str] | Corridas del proyecto |
| `best_run_id` | str \| None | Corrida que se exporta por defecto |
| `current_step` | str | Último paso abierto en la UI |
| `analyses` | list[dict] | Paneles fijados en el tablero de cada paso |
| `cleaning` | dict | Decisiones sí/no del plan de limpieza, por id de recomendación |

## Dataset derivado

El dataset de modelado **nunca se guarda**: se calcula siempre como `raw.parquet` + `feature_steps` (`Project.data()`, que usa `runtime.features.apply_steps`). Así cada estado es reproducible y el export de Kedro aplica exactamente los mismos pasos.

## Proyecto Kedro exportado

`src/eddie/exporter.py` escribe un proyecto con su propio catálogo de datos:

| Dataset | Ruta |
|---|---|
| Datos crudos | `data/01_raw/raw.parquet` |
| Datos con features | `data/02_intermediate/model_input.parquet` |
| Datos nuevos a predecir | `data/05_model_input/new_data.parquet` |
| Modelo entrenado por Kedro | `data/06_models/model_bundle.joblib` |
| Modelo original de EDDIE | `data/06_models/eddie_trained_bundle.joblib` |
| Predicciones | `data/07_model_output/predictions.csv` |
| Métricas de holdout | `data/08_reporting/metrics.json` |

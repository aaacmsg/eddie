# Spec: arquitectura

## Original (enviada al profesor)

![Arquitectura original](../docs/img/architecture.jpg)

Cinco capas dentro del equipo del usuario: presentación (Streamlit), orquestación (agente orquestador, MCP, n8n, Jev), agentes especializados expuestos como herramientas MCP, procesamiento y almacenamiento (Polars, scikit-learn, Parquet, joblib, SQLite, reportes) e IA local (Ollama + Qwen).

## Final (lo que está construido)

```mermaid
flowchart TB
    U([Usuario<br/>analista / científico de datos])
    EXT([Clientes MCP<br/>Claude Desktop · Claude Code · n8n])

    subgraph LOCAL["Equipo del usuario (local)"]
        direction TB
        subgraph P["1 · Presentación"]
            SITE["Sitio: inicio · guías · docs<br/>site/ · :8500"]
            UI["Streamlit UI: 9 pasos + bitácora<br/>panel de asistente · :8501"]
        end
        subgraph O["2 · Orquestación"]
            ORCH["Supervisor + especialistas<br/>llm/supervisor.py · llm/agents.py<br/>Datos · Features · Modelado · Explicador<br/>revisor de cifras · tool calling · streaming"]
            REG["Registro de herramientas<br/>tools.py · 29 herramientas"]
            MCP["Servidor MCP<br/>mcp_server.py · stdio / HTTP :8765"]
            ADV["Asesor por paso<br/>llm/advisor.py"]
        end
        subgraph A["3 · Agentes especializados (deterministas)"]
            direction LR
            Q[Calidad] --- S[Estadística] --- OUT[Outliers] --- AN[Análisis modular<br/>y limpieza sí/no]
            IN[Insights] --- TG[Objetivo] --- FE[Features] --- RC[Recomendación]
            TR[Entrenamiento<br/>nativo · PyCaret] --- EX[Explicabilidad<br/>SHAP · diagnósticos] --- TRK[Trazabilidad]
        end
        subgraph D["4 · Procesamiento y almacenamiento"]
            POL[Polars] --- SK[scikit-learn · LightGBM · XGBoost] --- PC[PyCaret<br/>Docker · Py 3.11]
            RAW[(raw.parquet)] --- JOB[(modelos .joblib)] --- DB[(eddie.db SQLite<br/>decisions · runs)] --- PJ[(project.json<br/>chat.json)]
        end
        subgraph L["5 · IA local"]
            CTX["Prompt: esquema + estado<br/>+ decisiones recientes"] --> OLL["Ollama"] --> QW["Qwen 2.5 3B"]
        end
        KED["Export Kedro<br/>data_processing · training · inference<br/>runtime/ copiado tal cual"]
    end

    JEV{{"Jev · TypeSafe API<br/>opcional · solo metadatos"}}

    U --> SITE --> UI
    U --> UI
    UI -- clics --> A
    UI -- chat --> ORCH
    ORCH --> REG
    EXT --> MCP --> REG
    REG --> A
    ORCH -- prompt --> CTX
    QW -. "tool calls · texto en streaming" .-> ORCH
    ORCH -. "¿qué herramienta? (≥0.6)" .-> JEV
    ADV -. "objetivo · fuga · features · listo" .-> JEV
    UI --> ADV
    A <--> D
    UI -- paso 9 --> KED
    D --> KED
```

## Qué cambió y por qué

| Elemento | Original | Final | Motivo |
|---|---|---|---|
| Jev | Caja sin función definida | **Capa de decisión** (elige la herramienta del chat con probabilidad calibrada) y **asesor** por paso. Servicio externo, opcional, sin filas de datos | Qwen 3B elegía mal la herramienta y tardaba 12–25 s en decidir; Jev decide en ~1 s (ADR 0001 §6) |
| Agente orquestador | Un orquestador | **Supervisor** que delega en 4 **especialistas** LLM (rol y herramientas propios) con pizarra compartida, y un **revisor** que comprueba las cifras; el agente único sigue disponible | Un modelo de 3B elige mejor entre pocas herramientas, y la bitácora muestra qué agente actuó (ADR 0002) |
| Registro de herramientas | Implícito en MCP | `tools.py`: un registro, dos puertas (chat y MCP) | Un solo código para el asistente y los clientes externos |
| n8n | Workflows del pipeline | Se conecta por el servidor MCP; documentado, **no implementado** | Prioridad menor que el flujo principal; queda en backlog |
| Motores de ML | scikit-learn | Nativo (scikit-learn, LightGBM, XGBoost) + **PyCaret** en Docker | PyCaret exige Python ≤ 3.11 y el equipo de desarrollo solo permite 3.14 (ADR 0001 §1) |
| Producción | No estaba | **Export a Kedro** con el mismo código de `runtime/` | Pasar de notebook a código de producción sin reescribir (ADR 0001 §3) |
| Presentación | Streamlit | Streamlit + **sitio** de guías y documentación + lanzador `eddie` | Que cualquier persona pueda instalar y aprender a usar la app |
| Reportes | Markdown / HTML | Markdown | Suficiente para el MVP |
| Registro de decisiones | SQLite / JSON | SQLite (`decisions`, `runs`) + `project.json` | Ver [modelo de datos](data-model.md) |
| Calidad | — | CI en GitHub Actions con la suite completa de pruebas | Integrar solo con pruebas en verde |

## Flujo de una pregunta al asistente

```mermaid
sequenceDiagram
    actor U as Usuario
    participant UI as Streamlit
    participant O as Orquestador
    participant J as Jev (opcional)
    participant Q as Qwen (Ollama)
    participant T as Herramientas
    participant DB as eddie.db
    U->>UI: "grafica age por churned"
    UI->>O: mensaje + paso actual
    O->>J: ¿qué herramienta? (mensaje, paso, columnas)
    J-->>O: make_chart (0.99)
    O->>Q: prompt + solo make_chart
    Q-->>O: tool call make_chart(x=age, y=churned)
    O->>T: tools.call(actor="llm")
    T-->>O: gráfico + datos
    O->>DB: decisión (si cambia estado)
    O-->>UI: respuesta en streaming + gráfico
```

Detalle de capas a código: [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md). Decisiones: [`docs/adr/0001-decisions.md`](../docs/adr/0001-decisions.md) y [`docs/adr/0002-multiagent.md`](../docs/adr/0002-multiagent.md).

## Flujo multiagente

```mermaid
sequenceDiagram
    actor U as Usuario
    participant S as Supervisor
    participant M as 🤖 Modelado
    participant E as 💡 Explicador
    participant R as Revisor
    participant T as Herramientas
    U->>S: "entrena los modelos y explícame el mejor"
    S->>S: plan por reglas: [modelado, explicador]
    S->>M: mensaje + sus 10 herramientas
    M->>T: train_models (actor llm:modelado)
    T-->>M: leaderboard
    M-->>S: respuesta + resumen para la pizarra
    S->>E: mensaje + pizarra + sus 7 herramientas
    E->>T: explain_model
    T-->>E: SHAP + diagnósticos
    E-->>S: respuesta
    S->>R: respuesta conjunta + resultados
    R-->>S: cifras verificadas (o corrección)
    S-->>U: 🤖 Modelado → 💡 Explicador · ✔ revisado
```

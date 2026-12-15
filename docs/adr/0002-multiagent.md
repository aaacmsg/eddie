# ADR 0002: Asistente multiagente (supervisor + especialistas + revisor)

**Estado:** propuesto (rama `feat/multiagent`) · **Fecha:** 2026-12-14

## Contexto
EDDIE se presentaba como "multiagente", pero el asistente era **un solo agente LLM** (`Orchestrator`): un prompt, las herramientas del paso actual y, opcionalmente, Jev para elegir la herramienta. Los módulos de `src/eddie/agents/` son funciones deterministas: calculan, no deciden. Ningún agente delegaba trabajo en otro ni revisaba su resultado.

## Decisión
Patrón **supervisor → especialistas → revisor**, todo sobre el mismo modelo local:

| Pieza | Código | Qué hace |
|---|---|---|
| Supervisor | `src/eddie/llm/supervisor.py` | Elige 1 o 2 especialistas en cascada: reglas por palabras clave (coste 0), luego Jev si está activo, y si no el dueño del paso actual. Una petición encadenada ("entrena **y** explícame") se reparte entre dos agentes en orden. |
| Especialistas | `src/eddie/llm/agents.py` | `datos`, `features`, `modelado`, `explicador`. Cada uno tiene su prompt de rol y su subconjunto de herramientas, y reutiliza el bucle de herramientas de `Orchestrator`. |
| Pizarra | `Supervisor._blackboard` | El segundo especialista recibe en su prompt qué herramientas usó el primero, con qué argumentos y resultados, y su respuesta. |
| Revisor | `supervisor.review` | Cada cifra de la respuesta (decimales, % o ≥ 100) debe salir de un resultado de herramienta o del contexto del proyecto. Si alguna no sale, pide al modelo una corrección corta; si sigue sin respaldo, añade un aviso. |

- Las herramientas que cambian el proyecto quedan con actor `llm:<agente>`. Si hubo cambios, la delegación se registra con actor `supervisor`.
- Con el interruptor **🤝 Modo multiagente** apagado (`EDDIE_MULTIAGENT=0`), el chat vuelve al agente único de siempre.
- El servidor MCP expone `ask_agent(project_id, question, agent?)`.

## Por qué así
- **Un modelo pequeño elige mejor entre pocas herramientas.** Cada especialista ve entre 7 y 16 herramientas con una guía corta, en vez de las del paso más una guía larga.
- **Sin coste extra en el caso común.** Las reglas resuelven la mayoría de los mensajes sin llamar a ningún modelo, y el revisor es determinista salvo cuando encuentra una cifra sin respaldo.
- **Se reutiliza lo que ya funcionaba**: el bucle de herramientas, el streaming, la recuperación de tool calls en JSON y el enrutado por Jev.
- **Trazabilidad**: la bitácora muestra qué agente hizo cada cambio.

## Alternativas descartadas
- **LangGraph / CrewAI / AutoGen**: añaden dependencias pesadas y un bucle propio, y no mejoran el caso real (un modelo de 3B en CPU). El patrón cabe en unas 250 líneas.
- **Un modelo distinto por agente**: en un portátil, cambiar de modelo obliga a Ollama a recargarlo (de 5 a 20 s).
- **El supervisor como LLM en cada mensaje**: con un modelo local tarda de 10 a 25 s por decisión. Por eso se usan reglas primero y Jev como opción.

## Consecuencias
- Una petición encadenada cuesta dos rondas de modelo (el doble de tiempo en CPU).
- La calidad de cada especialista sigue limitada por qwen2.5:3b. Prueba en vivo del 14-dic:
  - "tasa de abandono por contrato": `datos` → `grouped_analysis`, 6 cifras verificadas;
  - "grafica…": `datos` → `make_chart`.

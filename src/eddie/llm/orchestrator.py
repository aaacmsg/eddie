"""Orchestrator agent: interprets the user's intent, plans, calls tools, explains results.

Runs on a local model through Ollama (default qwen2.5:3b). Numbers always come from
tools; the model routes and explains. Works with small models by keeping context compact
and by recovering tool calls that the model writes as plain JSON text.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable

from eddie import tools, tracking
from eddie.config import LLM_KEEP_ALIVE, LLM_MODEL, LLM_OPTIONS, OLLAMA_HOST
from eddie.project import Project
from eddie.runtime.features import describe_step

SYSTEM = """Eres EDDIE, un científico de datos senior que guía al usuario desde el EDA hasta un modelo de ML listo para producción.
Reglas:
- Responde en el idioma del usuario (por defecto español), claro y conciso, con viñetas cuando ayuden.
- NUNCA inventes números: usa las herramientas para obtener estadísticas, insights, métricas o datos.
- Si el usuario pide un gráfico, llama a make_chart. Si pide cambiar algo (objetivo, features, estrategia, entrenar), usa la herramienta correspondiente.
- Explica siempre el porqué de cada recomendación y sugiere el siguiente paso.
- Las acciones que modifican el proyecto quedan registradas en el log de decisiones.
Guía de herramientas:
- Conteos, promedios, tasas, agrupaciones o filtros sobre los datos -> query_data con SQL sobre la tabla `data` (ej: SELECT contract, COUNT(*) AS n, AVG(churned) AS tasa FROM data GROUP BY contract).
- Gráficos -> make_chart (histogram de una numérica: x=numérica, color=categórica).
- Si el usuario pide fijar/definir/usar una variable objetivo -> llama a set_target (si no sabe cuál, primero suggest_target y en la siguiente llamada set_target con la mejor candidata). No basta con sugerir.
- Si el usuario pide aplicar/eliminar/crear una feature -> add_feature; entrenar -> train_models.
- Análisis puntual: una columna -> column_analysis; por grupos/categoría -> grouped_analysis; outliers y si se relacionan entre columnas -> outlier_analysis; segmentos/clusters -> segment_analysis.
- Si pide AÑADIR / FIJAR / "agrega más análisis" / "muéstrame siempre" -> add_analysis (queda en el tablero del paso).
- Limpieza (imputar, eliminar, recortar): llama cleaning_plan, presenta las recomendaciones con su motivo y PREGUNTA "¿aplico X? (sí/no)". Llama decide_cleaning SOLO cuando el usuario responda: sí -> accept=true; no -> accept=false con su motivo. Nunca decidas por él.

Paso actual del flujo: {step}
{context}"""

AGENT_SYSTEM = """Eres {icon} {title}, el agente especialista de EDDIE en: {role}.
Trabajas en equipo con otros agentes (Datos, Features, Modelado, Explicador); un supervisor te pasó este mensaje.
Reglas:
- Responde en el idioma del usuario (por defecto español), claro y conciso, con viñetas cuando ayuden.
- NUNCA inventes números: usa tus herramientas para obtener estadísticas, métricas o datos.
- No anuncies lo que vas a hacer ("vamos a consultar…"): llama la herramienta directamente.
- Los gráficos y paneles aparecen solos en la interfaz: no escribas imágenes ni enlaces en Markdown.
- Ocúpate solo de tu parte; si el usuario pide algo fuera de tu rol, dilo en una línea y sugiere el paso adecuado.
- Explica el porqué de cada recomendación y sugiere el siguiente paso.
- Las acciones que modifican el proyecto quedan registradas en el log de decisiones.
Guía de herramientas:
- Gráficos -> make_chart. Fijar un análisis en el tablero ("agrega", "fija", "muéstrame siempre") -> add_analysis.
{guide}

Paso actual del flujo: {step}
{context}{handoff}"""

STEPS = ["ingesta", "objetivo", "eda", "insights", "features", "estrategia", "entrenamiento", "explicabilidad", "exportar"]


def project_context(project: Project, max_cols: int = 40) -> str:
    """Compact dataset schema + state + decision history for the system prompt."""
    from eddie.agents.quality import profile_columns

    df = project.data()
    prof = profile_columns(df)
    cols = "; ".join(f"{c['column']}({c['kind']}{', ' + str(c['null_pct']) + '% nulos' if c['null_pct'] else ''})"
                     for c in prof[:max_cols])
    if len(prof) > max_cols:
        cols += f"; ... (+{len(prof) - max_cols} columnas)"
    lines = [f"Proyecto: {project.name} | {df.height} filas × {df.width} columnas",
             f"Columnas: {cols}",
             f"Objetivo de negocio: {project.goal or '(no definido)'}",
             f"Variable objetivo: {project.target or '(no definida)'} | tarea: {project.task or '(no definida)'}"]
    if project.feature_steps:
        lines.append("Feature steps aplicados: " + "; ".join(describe_step(s) for s in project.feature_steps))
    if project.strategy:
        st = project.strategy
        lines.append(f"Estrategia: modelos={st.get('models')} métrica={st.get('metric')} "
                     f"validación={st.get('cv_scheme')}×{st.get('folds')} motor={st.get('engine')}")
    if project.best_run_id:
        r = tracking.get_run(project.best_run_id)
        if r:
            lines.append(f"Mejor modelo: {r['model_name']} ({r['primary_metric']} holdout={r['holdout_score']})")
    if project.analyses:
        lines.append("Paneles fijados: " + "; ".join(f"[{m['id']}] {m['title']} ({m['step']})" for m in project.analyses[-10:]))
    if project.cleaning:
        lines.append(f"Limpieza: {sum(v['accepted'] for v in project.cleaning.values())} aceptadas, "
                     f"{sum(not v['accepted'] for v in project.cleaning.values())} rechazadas")
    decs = tracking.list_decisions(project.id, 8)
    if decs:
        lines.append("Decisiones recientes: " + " | ".join(f"[{d['actor']}] {d['action']}: {d['rationale'][:80]}"
                                                           for d in decs))
    return "\n".join(lines)


@dataclass
class ChatResult:
    reply: str
    events: list[dict] = field(default_factory=list)  # {"tool", "args", "result"}
    error: str | None = None
    route: dict | None = None  # decision-engine routing: {"tool", "confidence", "backend", ...}
    agents: list[dict] = field(default_factory=list)  # multi-agent: [{"name", "title", "icon", "events", "ms"}]
    review: dict | None = None  # reviewer verdict: {"checked", "unsupported", "corrected"}


_JSON_CALL = re.compile(r"\{[^{}]*\"name\"\s*:\s*\"(\w+)\"[^{}]*\"(?:arguments|parameters)\"\s*:\s*(\{.*?\})\s*\}", re.S)


@functools.lru_cache(maxsize=4)
def _client(host: str | None = None):
    """One client per host: building one sets up an SSL context (~0.8 s), so never per call."""
    import ollama

    return ollama.Client(host=host or OLLAMA_HOST)


def available(model: str = LLM_MODEL, host: str | None = None) -> tuple[bool, str]:
    """(is the model reachable?, message)."""
    try:
        models = [m.model for m in _client(host).list().models]
    except Exception as exc:
        return False, f"Ollama no responde en {host or OLLAMA_HOST}: {exc}"
    if not any(m == model or m.split(":")[0] == model or m == f"{model}:latest" for m in models):
        return False, f"Modelo '{model}' no descargado. Ejecuta: ollama pull {model}"
    return True, f"{model} listo"


def list_models(host: str | None = None) -> list[str]:
    try:
        return [m.model for m in _client(host).list().models if "embed" not in m.model]
    except Exception:
        return []


class Orchestrator:
    def __init__(self, project: Project, model: str = LLM_MODEL, host: str | None = None,
                 max_rounds: int = 5, allow_slow: bool = True, decisions: str = "auto", agent=None,
                 handoff: str = ""):
        """agent: an ``eddie.llm.agents.AgentSpec`` to run as that specialist (own prompt and tools);
        None keeps the single general assistant. handoff: what earlier agents did (shared blackboard)."""
        self.project = project
        self.agent = agent
        self.handoff = handoff
        self.actor = f"llm:{agent.name}" if agent else "llm"
        self.decisions = decisions  # auto | jev | local | off: routing through eddie.llm.decide
        self.model = model
        self.host = host
        self.max_rounds = max_rounds
        self.allow_slow = allow_slow

    def _chat(self, messages, tools_schema=None, on_text: Callable[[str], None] | None = None):
        """One model call. With on_text, streams: on_text(text so far) as tokens arrive. Text that looks
        like a JSON tool call or a <think> block is not shown while streaming."""
        kwargs = dict(model=self.model, messages=messages, options=dict(LLM_OPTIONS), keep_alive=LLM_KEEP_ALIVE)
        if tools_schema:
            kwargs["tools"] = tools_schema
        if self.model.startswith("qwen3"):
            kwargs["think"] = False
        if on_text is not None:
            kwargs["stream"] = True
        try:
            resp = _client(self.host).chat(**kwargs)
        except TypeError:
            kwargs.pop("think", None)
            resp = _client(self.host).chat(**kwargs)
        if on_text is None:
            return resp
        content, calls, show = "", [], None
        for chunk in resp:
            m = chunk.message
            if m.tool_calls:
                calls.extend(m.tool_calls)
            if m.content:
                content += m.content
                if show is None and content.strip():
                    show = not content.lstrip().startswith(("{", "```", "<think", "["))
                if show:
                    on_text(content)
        return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=calls or None))

    def system_message(self) -> dict:
        if self.agent is None:
            return {"role": "system", "content": SYSTEM.format(step=self.project.current_step,
                                                               context=project_context(self.project))}
        a = self.agent
        handoff = (f"\n\nTrabajo previo de otros agentes en este mismo mensaje (ya está hecho: no lo repitas, "
                   f"haz solo tu parte):\n{self.handoff}") if self.handoff else ""
        return {"role": "system", "content": AGENT_SYSTEM.format(
            icon=a.icon, title=a.title, role=a.role, guide=a.guide, step=self.project.current_step,
            context=project_context(self.project), handoff=handoff)}

    def tool_schemas(self) -> list[dict]:
        """Tools this agent may call: the specialist's own, or the current step's for the general assistant."""
        if self.agent is not None:
            found = [tools.schema(tools.REGISTRY[n]) for n in self.agent.tools if n in tools.REGISTRY]
        else:
            found = tools.all_schemas(self.project.current_step)
        return [s for s in found if self.allow_slow or not tools.REGISTRY[s["function"]["name"]].slow]

    def chat(self, history: list[dict], on_event: Callable[[dict], None] | None = None,
             on_text: Callable[[str], None] | None = None) -> ChatResult:
        """history: [{"role": "user"|"assistant", "content": str}, ...] ending with the user message.
        on_event gets tool-call progress; on_text gets the reply text as it streams (each round restarts it)."""
        schemas = self.tool_schemas()
        msgs = [self.system_message()] + [{"role": m["role"], "content": m["content"]} for m in history[-12:]]
        events: list[dict] = []
        nudged = False
        fast = self._fast_path(history[-1]["content"] if history else "") \
            if self.agent is None or "set_target" in self.agent.tools else None
        route = None
        if not fast and history and self._PIN.search(history[-1]["content"]) and \
                any(s["function"]["name"] == "add_analysis" for s in schemas):
            # explicit "add/pin ... to the board": deterministic, no model needed to pick the tool
            route = {"tool": "add_analysis", "confidence": 1.0, "backend": "regla", "model": "regla",
                     "latency_ms": 0, "fallback": None, "apply": True}
        elif not fast and history and self.routing_enabled():
            route = self.route(history[-1]["content"], schemas)
        if route and route.get("apply") and route.get("backend") == "regla":
            schemas = [s for s in schemas if s["function"]["name"] == "add_analysis"]
            msgs[0]["content"] += ("\nEl usuario pide fijar un análisis en el tablero: llama add_analysis con el kind "
                                   "adecuado (column, grouped, outliers, segments, cleaning, chart, query, dataset).")
        elif route and route.get("apply"):
            schemas = [s for s in schemas if s["function"]["name"] == route["tool"]]
            if schemas:
                msgs[0]["content"] += (f"\nEl enrutador eligió la herramienta {route['tool']} para este mensaje: "
                                       f"llámala con los argumentos adecuados.")
            else:  # conceptual question: no tool schemas means a much shorter prompt (faster on CPU)
                msgs[0]["content"] += ("\nEste mensaje es conceptual: responde directamente, sin herramientas, "
                                       "y sin inventar cifras del dataset.")
        if fast:
            name, args = fast
            ev = {"tool": name, "args": args, "result": tools.call(name, self.project, args, actor=self.actor)}
            events.append(ev)
            if on_event:
                on_event({**ev, "status": "done"})
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": name, "arguments": args}}]})
            msgs.append({"role": "tool", "content": tools.to_json(ev["result"]), "tool_name": name})
        try:
            for _ in range(self.max_rounds):
                resp = self._chat(msgs, schemas, on_text)
                msg = resp.message
                calls = [(c.function.name, dict(c.function.arguments or {})) for c in (msg.tool_calls or [])]
                content = msg.content or ""
                if not calls:
                    calls = [(m.group(1), json.loads(m.group(2))) for m in _JSON_CALL.finditer(content)
                             if m.group(1) in tools.REGISTRY and _valid_json(m.group(2))]
                    if calls:
                        content = ""
                foreign: list[str] = []
                if self.agent is not None:  # a specialist may only run its own tools, whatever the model writes
                    foreign = [n for n, _ in calls if n not in self.agent.tools]
                    calls = [(n, a) for n, a in calls if n in self.agent.tools]
                    if foreign and not calls and not content:
                        content = (f"Eso le toca a otro agente: yo ({self.agent.title}) no puedo usar "
                                   f"{', '.join(sorted(set(foreign)))}. Pídelo de nuevo y el supervisor lo enviará al adecuado.")
                if not calls and not nudged and not foreign and (any(n in content for n in tools.REGISTRY) or (
                        self.agent is not None and not events and self._PROMISE.search(content))):
                    # small models sometimes describe the tool instead of calling it: ask once more
                    nudged = True
                    msgs.append({"role": "assistant", "content": content})
                    msgs.append({"role": "user", "content": "No lo describas: ejecuta ahora la herramienta "
                                                            "correspondiente con una llamada (tool call)."})
                    continue
                if not calls:
                    return ChatResult(_strip_think(content), events, route=route)
                msgs.append({"role": "assistant", "content": content,
                             "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]})
                for name, args in calls:
                    ev = {"tool": name, "args": args, "result": None}
                    if on_event:
                        on_event({**ev, "status": "running"})
                    ev["result"] = tools.call(name, self.project, args, actor=self.actor)
                    events.append(ev)
                    if on_event:
                        on_event({**ev, "status": "done"})
                    msgs.append({"role": "tool", "content": tools.to_json(ev["result"]), "tool_name": name})
            resp = self._chat(msgs + [{"role": "user", "content": "Resume los resultados para el usuario."}],
                              on_text=on_text)
            return ChatResult(_strip_think(resp.message.content or ""), events, route=route)
        except Exception as exc:
            return ChatResult("", events, error=f"{type(exc).__name__}: {exc}", route=route)

    ROUTE_MIN_CONFIDENCE = 0.6
    DIRECT_MIN_CONFIDENCE = 0.8  # stricter: answering without tools must not be used for data questions

    def routing_enabled(self) -> bool:
        """auto: route only with Jev (fast, calibrated). Local routing is opt-in (decisions="local"):
        a small local model takes 10-25 s per decision and its self-reported confidence is unreliable."""
        from eddie.llm.decide import backend_name

        if self.decisions == "off":
            return False
        if self.decisions == "local":
            return True
        return backend_name("jev" if self.decisions == "jev" else None) == "jev"

    def route(self, text: str, schemas: list[dict]) -> dict:
        """Pick the tool for a message with the decision engine (Jev or local). Only the message,
        the step and column names are sent, never data rows. Restricts tools only when confident."""
        from eddie.llm import decide as D

        names = {s["function"]["name"]: s["function"]["description"] for s in schemas}
        state = {"mensaje_usuario": text, "paso_actual": self.project.current_step,
                 "columnas": self.project.raw().columns[:80], "variable_objetivo": self.project.target}
        try:
            dec = D.decide(state, {"tool": D.route_question(names)},
                           backend=None if self.decisions == "auto" else self.decisions,
                           local_model=self.model, host=self.host, fallback=self.decisions == "local")
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}", "apply": False}
        ans = dec.answers["tool"]
        tool, conf = ans.get("choice"), float(ans.get("confidence") or 0)
        return {"tool": tool, "confidence": round(conf, 3), "backend": dec.backend, "model": dec.model,
                "latency_ms": dec.latency_ms, "fallback": dec.fallback_reason,
                "apply": (tool in names and conf >= self.ROUTE_MIN_CONFIDENCE)
                         or (tool == D.ANSWER_DIRECTLY and conf >= self.DIRECT_MIN_CONFIDENCE)}

    _PIN = re.compile(r"\b(agrega|agregar|añade|añadir|fija|fijar|ancla|anclar|pin|pinea|deja|guarda|add)\b.*"
                      r"\b(tablero|panel|board|fij[oa]s?)\b", re.I | re.S)

    # "vamos a realizar esta consulta": a specialist announcing a tool call instead of making it
    _PROMISE = re.compile(r"\b(vamos a|voy a|procedo a|realizaremos|ejecutar[eé]|let me|i will)\b", re.I)

    _SET_TARGET = re.compile(r"\b(fija|fijar|define|definir|usa|usar|establece|establecer|set|use)\b.*"
                             r"\b(objetivo|target|variable a predecir)", re.I | re.S)

    def _fast_path(self, text: str) -> tuple[str, dict] | None:
        """Deterministic routing for unambiguous commands (reliable even with tiny models)."""
        if not self._SET_TARGET.search(text):
            return None
        from eddie.agents.target import infer_task

        raw = self.project.raw()
        named = [c for c in raw.columns if re.search(rf"\b{re.escape(c)}\b", text, re.I)]
        if len(named) != 1:
            return None
        col = named[0]
        return "set_target", {"column": col, "task": infer_task(raw[col]),
                              "reason": f"Pedido explícito del usuario: {text[:120]}"}

    def explain(self, topic: str, payload: dict | list, audience: str = "analista de datos",
                on_text: Callable[[str], None] | None = None) -> str:
        """One-shot explanation of a deterministic result (no tools)."""
        prompt = (f"Explica para un {audience}, en español y en 5-8 viñetas como máximo, qué significan estos "
                  f"resultados de '{topic}', por qué importan y qué hacer a continuación. Usa solo los datos dados.\n\n"
                  f"{tools.to_json(payload if isinstance(payload, dict) else {'items': payload}, 5000)}")
        try:
            resp = self._chat([self.system_message(), {"role": "user", "content": prompt}], on_text=on_text)
            return _strip_think(resp.message.content or "")
        except Exception as exc:
            return f"(LLM no disponible: {exc})"


def warm_up(model: str = LLM_MODEL, host: str | None = None) -> bool:
    """Load the model into memory ahead of the first question (same options, so no reload later)."""
    try:
        _client(host).generate(model=model, prompt="", options=dict(LLM_OPTIONS), keep_alive=LLM_KEEP_ALIVE)
        return True
    except Exception:
        return False


def _valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

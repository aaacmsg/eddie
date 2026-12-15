"""Decision engine ("Jev" layer of the architecture).

Typed, calibrated decisions for the orchestrator: yes/no (``noul``), pick one option (``choice``) and
ordered scale (``score``). Same question format as TypeSafe's System One API, answered by:

- ``jev``: TypeSafe Jev (hosted API). Used when ``TYPESAFE_API_KEY`` is set. Fast and calibrated,
  but the state and questions leave the machine.
- ``local``: the local Ollama model with schema-constrained output (can only answer allowed options).

``decide()`` returns Jev-shaped answers plus ``backend`` and falls back to local if Jev fails.
Callers send only what a decision needs (e.g. the user's message and column names), never data rows.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from eddie.config import LLM_KEEP_ALIVE, LLM_MODEL, LLM_OPTIONS, OLLAMA_HOST

JEV_URL = os.environ.get("TYPESAFE_API_URL", "https://api.typesafe.ai/v1/systemone")
JEV_MODEL = os.environ.get("EDDIE_JEV_MODEL", "jev-latest")


def noul(instructions, true=None, false=None) -> dict:
    q = {"type": "noul", "instructions": instructions}
    if true or false:
        q["criteria"] = {k: v for k, v in (("true", true), ("false", false)) if v}
    return q


def choice(instructions, options: dict) -> dict:
    return {"type": "choice", "instructions": instructions, "criteria": options}


def score(instructions, levels: list) -> dict:
    return {"type": "score", "instructions": instructions, "criteria": levels}


def jev_key() -> str | None:
    """API key from the environment; on Windows also the user-level variable saved with `setx`."""
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key and os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "TYPESAFE_API_KEY")[0]
        except OSError:
            key = None
    return key or None


def backend_name(preferred: str | None = None) -> str:
    """'jev' or 'local'. EDDIE_DECISIONS = auto (default) | jev | local."""
    mode = (preferred or os.environ.get("EDDIE_DECISIONS", "auto")).lower()
    if mode == "local":
        return "local"
    return "jev" if jev_key() else "local"


@dataclass
class Decision:
    answers: dict
    backend: str
    model: str
    latency_ms: int
    usage: dict = field(default_factory=dict)
    fallback_reason: str | None = None


class JevError(RuntimeError):
    pass


def ask_jev(state, questions: dict, model: str = JEV_MODEL, timeout: float = 20.0, retries: int = 2) -> dict:
    import httpx

    key = jev_key()
    if not key:
        raise JevError("TYPESAFE_API_KEY no configurada")
    body = {"model": model, "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(retries + 1):
        try:
            r = httpx.post(JEV_URL, json=body, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            if attempt == retries:
                raise JevError(f"red: {exc}") from exc
            time.sleep(0.5 * 2 ** attempt)
            continue
        if r.status_code in (429, 529) and attempt < retries:
            time.sleep(0.5 * 2 ** attempt)
            continue
        if r.status_code != 200:
            raise JevError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise JevError("sin respuesta")


def _local_schema(q: dict) -> dict:
    if q["type"] == "choice":
        ans = {"type": "string", "enum": list(q["criteria"])}
    elif q["type"] == "score":
        ans = {"type": "integer", "enum": list(range(len(q["criteria"])))}
    else:
        ans = {"type": "boolean"}
    return {"type": "object", "properties": {"answer": ans, "confidence": {"type": "number"}},
            "required": ["answer", "confidence"]}


def _local_prompt(state, q: dict) -> str:
    if q["type"] == "choice":
        opts = "\n".join(f"- {k}: {v or k}" for k, v in q["criteria"].items())
    elif q["type"] == "score":
        opts = "\n".join(f"- {i}: {v}" for i, v in enumerate(q["criteria"]))
    else:
        crit = q.get("criteria") or {}
        opts = f"- true: {crit.get('true', 'sí')}\n- false: {crit.get('false', 'no')}"
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    return (f"Estado:\n{st}\n\nPregunta: {json.dumps(q['instructions'], ensure_ascii=False)}\n"
            f"Opciones:\n{opts}\n\nResponde solo con JSON: answer (una opción) y confidence (0 a 1).")


def ask_local(state, questions: dict, model: str = LLM_MODEL, host: str | None = None) -> dict:
    from eddie.llm.orchestrator import _client

    client = _client(host)
    answers = {}
    for name, q in questions.items():
        resp = client.chat(model=model, messages=[{"role": "user", "content": _local_prompt(state, q)}],
                           format=_local_schema(q), options={**LLM_OPTIONS, "temperature": 0},
                           keep_alive=LLM_KEEP_ALIVE)
        out = json.loads(resp.message.content or "{}")
        a, conf = out.get("answer"), min(max(float(out.get("confidence", 0.5)), 0.0), 1.0)
        if q["type"] == "noul":
            answers[name] = {"type": "noul", "noul": conf if a else 1 - conf}
        elif q["type"] == "choice":
            opts = list(q["criteria"])
            rest = (1 - conf) / max(len(opts) - 1, 1)
            probs = {o: (conf if o == a else rest) for o in opts}
            answers[name] = {"type": "choice", "choice": a, "confidence": conf, "probabilities": probs}
        else:
            answers[name] = {"type": "score", "score": float(a), "confidence": conf,
                             "legend": {str(i): v for i, v in enumerate(q["criteria"])}}
    return {"model": model, "answers": answers, "usage": {}}


def decide(state, questions: dict, backend: str | None = None, local_model: str = LLM_MODEL,
           host: str | None = None, fallback: bool = True) -> Decision:
    """Answer typed questions with Jev when available, else (or on failure) the local model.
    With fallback=False a Jev failure raises JevError instead of using the local model."""
    t0 = time.perf_counter()
    reason = None
    if backend_name(backend) == "jev":
        try:
            out = ask_jev(state, questions)
            return Decision(out["answers"], "jev", out.get("model", JEV_MODEL),
                            int((time.perf_counter() - t0) * 1000), out.get("usage", {}))
        except Exception as exc:  # degrade gracefully: the app must work offline
            if not fallback:
                raise JevError(str(exc)) from exc
            reason = f"Jev no disponible ({exc}); se usó el modelo local"
            t0 = time.perf_counter()
    out = ask_local(state, questions, model=local_model, host=host)
    return Decision(out["answers"], "local", out["model"], int((time.perf_counter() - t0) * 1000),
                    fallback_reason=reason)


ANSWER_DIRECTLY = "responder"


def route_question(tool_descriptions: dict[str, str]) -> dict:
    opts = {ANSWER_DIRECTLY: "Conversación, explicación o pregunta conceptual que no necesita herramientas"}
    opts.update({n: d.split(". ")[0][:200] for n, d in tool_descriptions.items()})
    return choice("¿Qué herramienta de EDDIE debe atender el último mensaje del usuario?", opts)


def agent_question(agent_roles: dict[str, str]) -> dict:
    """Which specialist agent should handle the user's message (multi-agent supervisor)."""
    return choice("¿Qué agente especialista de EDDIE debe atender el último mensaje del usuario?",
                  {n: r[:200] for n, r in agent_roles.items()})

"""Multi-agent assistant: a supervisor delegates each message to specialist agents and a reviewer
checks the answer before the user sees it.

    usuario -> Supervisor -> plan (1-2 especialistas) -> Especialista A -> pizarra -> Especialista B
                                                                   -> Revisor (cifras vs resultados) -> respuesta

- Supervisor: picks the specialists with rules (free), then Jev when it is on, else the agent that owns the
  current step. A compound request ("entrena y explícame el mejor") gets two agents in order.
- Specialists (``eddie.llm.agents``): each one runs the usual tool loop with its own prompt and tools.
  The second one gets a blackboard with what the first did.
- Reviewer: every figure in the answer must come from a tool result or the project context. Checked
  deterministically; only when something is unsupported it asks the model for a short correction.
"""

from __future__ import annotations

import re
import time
from typing import Callable

from eddie import tools, tracking
from eddie.config import LLM_MODEL
from eddie.llm import agents as A
from eddie.llm.orchestrator import ChatResult, Orchestrator, _strip_think, project_context
from eddie.project import Project

MAX_AGENTS = 2
# Charts render in the UI from the tool result; a small model sometimes adds a fake Markdown image too.
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)\s*")

# Keywords that point at each specialist (Spanish and English). Order in the text decides the order of work.
KEYWORDS: dict[str, str] = {
    "datos": r"gr[aá]fic\w*|chart|plot|histograma|distribuci\w*|consulta\w*|cu[aá]nt[oa]s?|promedio|media\b|tasa"
             r"|nulos?|faltantes|outliers?|at[ií]pic\w*|correlaci\w*|segment\w*|cluster\w*|limpi\w*|imput\w*"
             r"|duplicad\w*|agrupa\w*|por grupo|insights?|hallazgo\w*|eda\b|resumen del dataset|columnas?\b",
    "features": r"objetivo|target|variable a predecir|features?|caracter[ií]stica\w*|variables? nuevas?|ratio"
                r"|transforma\w*|codifica\w*|one-hot|elimina\w* la columna|quita\w* la columna",
    "modelado": r"entren\w*|train\w*|compara\w* (?:los )?modelos|estrategia|m[eé]trica|validaci[oó]n|cross"
                r"|hiperpar[aá]metro\w*|tun\w*|ajusta\w* el modelo|finaliz\w*|ensambl\w*|algoritmo\w*"
                r"|lightgbm|xgboost|random forest|regresi[oó]n log[ií]stica",
    "explicador": r"expl[ií]ca\w*|shap|importancia|interpreta\w*|diagn[oó]stic\w*|sobreajust\w*|overfit\w*"
                  r"|fuga|leakage|export\w*|producci[oó]n|por qu[eé] predice|umbral|threshold",
}
# \b before every alternative: "oportunidad" must not hit "tun…", "queda" must not hit "eda".
_KW = {name: re.compile(r"\b(?:" + rx + ")", re.I) for name, rx in KEYWORDS.items()}
# Two agents only when the request chains actions ("entrena y explica", "luego", "después", "then").
# A comma alone does not chain: "Explica, en pocas palabras, el gráfico" is one request.
_CHAIN = re.compile(r"\b(y|e|luego|despu[eé]s|tambi[eé]n|and|then)\b|;", re.I)


def rule_plan(text: str) -> list[str]:
    """Specialists named by keywords, in the order they appear; [] when no rule matches."""
    hits = sorted((m.start(), name) for name, rx in _KW.items() if (m := rx.search(text)))
    names = list(dict.fromkeys(n for _, n in hits))
    if len(names) > 1 and not _CHAIN.search(text):
        names = names[:1]
    return names[:MAX_AGENTS]


# ------------------------------------------------------------------ reviewer
# A figure as people write it: 1234 · 0.85 · 0,85 · 1,234 · 7.043 · 1.234,56 · −0,12 · 15 % ...
_HUMAN = re.compile(r"(?<![\w.,/-])([-+−]?\d(?:[\d.,]*\d)?)(?![\w/-])(\s?%)?")
# A number as tools and the project context write it (JSON, Python floats).
_MACHINE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _readings(token: str) -> list[tuple[float, int]]:
    """Every sensible reading of a written figure as (value, decimals shown). "7.043" may be 7.043 or 7043,
    "1,234" may be 1234 or 1.234: the reviewer accepts whichever reading has evidence."""
    t = token.replace("−", "-").lstrip("+")
    sign, body = ("-", t[1:]) if t.startswith("-") else ("", t)

    def num(s: str) -> tuple[float, int]:
        return float(sign + s), len(s.split(".", 1)[1]) if "." in s else 0

    try:
        if "." in body and "," in body:  # the last separator is the decimal one
            if body.rfind(",") > body.rfind("."):
                return [num(body.replace(".", "").replace(",", "."))]
            return [num(body.replace(",", ""))]
        for sep, other in ((",", "."), (".", ",")):
            if sep in body:
                if re.fullmatch(r"\d{1,3}(?:\%s\d{3})+" % sep, body):  # grouped thousands (or one decimal sep)
                    out = [num(body.replace(sep, ""))]
                    if body.count(sep) == 1:
                        out.append(num(body.replace(sep, ".")))
                    return out
                if body.count(sep) == 1:
                    return [num(body.replace(sep, "."))]
                return []
        return [num(body)]
    except ValueError:
        return []


def checked_figures(reply: str) -> list[tuple[str, list[tuple[float, int]], bool]]:
    """Figures worth checking as (text, readings, is_percent): percentages, decimals or numbers >= 100.
    Small integers are list numbers, folds, k... and are not claims about the data."""
    out = []
    for m in _HUMAN.finditer(reply):
        reads = _readings(m.group(1))
        if not reads:
            continue
        pct = bool(m.group(2))
        v0, d0 = reads[0]
        if not pct and not d0 and len(reads) == 1 and 1900 <= v0 <= 2100:  # a year, not a claim about the data
            continue
        if pct or any(d for _, d in reads) or abs(v0) >= 100:
            out.append((m.group(0).strip(), reads, pct))
    return out


def _supported(reads: list[tuple[float, int]], pct: bool, evidence: list[float]) -> bool:
    for v, d in reads:
        tol = 0.5 * 10 ** -d + 1e-9
        for e in evidence:
            # "15.3 %" in prose is 0.153 in a tool result; the ×100 reading only applies to percentages
            for cand in ((e, e * 100) if pct else (e,)):
                if abs(cand - v) <= tol:
                    return True
    return False


def evidence_numbers(events: list[dict], context: str = "", user_text: str = "") -> list[float]:
    """Numbers the answer may legitimately use: tool results and arguments, project context, user message."""
    import json

    blob = context + " " + " ".join(json.dumps([ev.get("args") or {}, ev.get("result") or {}], default=str)
                                    for ev in events)
    nums = [float(x) for x in _MACHINE.findall(blob)]
    nums += [v for m in _HUMAN.finditer(user_text) for v, _ in _readings(m.group(1))]
    return nums


def review(reply: str, events: list[dict], context: str = "", user_text: str = "") -> dict:
    """Which figures in the reply are not backed by a tool result, the project context or the user's message."""
    evidence = evidence_numbers(events, context, user_text)
    figs = checked_figures(reply)
    bad = [tok for tok, reads, pct in figs if not _supported(reads, pct, evidence)]
    return {"checked": len(figs), "unsupported": list(dict.fromkeys(bad)), "corrected": False}

REVIEW_PROMPT = """Eres el agente revisor de EDDIE. La respuesta de abajo contiene cifras que no aparecen en los
resultados de las herramientas: {bad}. Reescríbela corrigiendo esas cifras con los datos reales o quitándolas.
No añadas cifras nuevas que no estén en los datos. Devuelve solo la respuesta corregida, en el mismo idioma.

Respuesta:
{reply}

Resultados de las herramientas:
{evidence}"""


class Supervisor:
    """Same interface as ``Orchestrator.chat`` so the UI can swap one for the other."""

    def __init__(self, project: Project, model: str = LLM_MODEL, host: str | None = None,
                 decisions: str = "auto", allow_slow: bool = True, max_rounds: int = 5, review: bool = True):
        self.project = project
        self.model, self.host, self.decisions = model, host, decisions
        self.allow_slow, self.max_rounds, self.review = allow_slow, max_rounds, review

    # .................................................................. planning
    def plan(self, text: str) -> dict:
        """{"agents": [...], "backend": "regla" | "jev" | "paso", "confidence"}."""
        names = rule_plan(text)
        if names:
            return {"agents": names, "backend": "regla", "confidence": 1.0}
        if self.decisions in ("auto", "jev"):
            from eddie.llm import decide as D

            if D.backend_name("jev" if self.decisions == "jev" else None) == "jev":
                try:
                    dec = D.decide({"mensaje_usuario": text, "paso_actual": self.project.current_step},
                                   {"agent": D.agent_question({n: a.role for n, a in A.SPECIALISTS.items()})},
                                   backend="jev", fallback=False)
                    ans = dec.answers["agent"]
                    if ans.get("choice") in A.SPECIALISTS and float(ans.get("confidence") or 0) >= 0.5:
                        return {"agents": [ans["choice"]], "backend": "jev",
                                "confidence": round(float(ans["confidence"]), 3), "latency_ms": dec.latency_ms}
                except Exception:
                    pass  # Jev down: fall back to the step owner
        return {"agents": [A.for_step(self.project.current_step).name], "backend": "paso", "confidence": None}

    # .................................................................. running
    def chat(self, history: list[dict], on_event: Callable[[dict], None] | None = None,
             on_text: Callable[[str], None] | None = None) -> ChatResult:
        text = history[-1]["content"] if history else ""
        plan = self.plan(text)
        all_events: list[dict] = []
        done: list[dict] = []
        replies: list[tuple[A.AgentSpec, str]] = []
        route = None
        for i, name in enumerate(plan["agents"]):
            spec = A.SPECIALISTS[name]
            if on_event:
                on_event({"status": "agent", "agent": name, "title": spec.title, "icon": spec.icon,
                          "index": i, "total": len(plan["agents"])})
            orch = Orchestrator(self.project, model=self.model, host=self.host, max_rounds=self.max_rounds,
                                allow_slow=self.allow_slow, decisions=self.decisions, agent=spec,
                                handoff=self._blackboard(done))
            prefix = self._joined(replies)

            def _text(t, _p=prefix, _s=spec):
                if on_text:
                    on_text(_p + (f"**{_s.icon} {_s.title}:** " if len(plan["agents"]) > 1 else "") + t)

            def _event(ev, _n=name):
                if on_event:
                    on_event({**ev, "agent": _n})

            t0 = time.perf_counter()
            res = orch.chat(history, _event, _text if on_text else None)
            route = route or res.route
            for ev in res.events:
                ev["agent"] = name
            all_events.extend(res.events)
            done.append({"name": name, "title": spec.title, "icon": spec.icon, "events": len(res.events), "via": plan["backend"],
                         "tools": [ev["tool"] for ev in res.events], "ms": int((time.perf_counter() - t0) * 1000),
                         "summary": self._summary(res), "error": res.error})
            if res.error:  # keep what earlier agents did, say who failed, and still log their changes
                self._log(plan, done, all_events)
                partial = self._joined(replies, final=True)
                warn = f"⚠️ El agente {spec.icon} {spec.title} falló: {res.error}"
                return ChatResult(f"{partial}\n\n{warn}" if partial else "", all_events, error=res.error, route=route,
                                  agents=self._public(done))
            text_out = _IMG.sub("", res.reply).strip()
            if text_out:
                replies.append((spec, text_out))
        reply = self._joined(replies, final=True)
        verdict = self._review(reply, all_events, text) if self.review else None
        if verdict and verdict.get("final"):
            reply = verdict.pop("final")
        self._log(plan, done, all_events)
        return ChatResult(reply, all_events, route=route, agents=self._public(done),
                          review=verdict)

    @staticmethod
    def _joined(replies: list, final: bool = False) -> str:
        if len(replies) == 0:
            return ""
        if len(replies) == 1 and final:
            return replies[0][1]
        return "".join(f"**{s.icon} {s.title}:** {r}\n\n" for s, r in replies).rstrip() + ("" if final else "\n\n")

    @staticmethod
    def _summary(res: ChatResult) -> str:
        calls = "; ".join(f"{ev['tool']}({tools.to_json(ev['args'], 200)}) -> {tools.to_json(ev['result'], 600)}"
                          for ev in res.events)
        return (f"Herramientas: {calls}\n" if calls else "") + f"Respuesta: {res.reply[:600]}"

    @staticmethod
    def _blackboard(done: list[dict]) -> str:
        return "\n".join(f"- {d['icon']} {d['title']}: {d['summary']}" for d in done)

    @staticmethod
    def _public(done: list[dict]) -> list[dict]:
        return [{k: d[k] for k in ("name", "title", "icon", "events", "tools", "ms", "via")} for d in done]

    def _review(self, reply: str, events: list[dict], user_text: str = "") -> dict:
        try:
            ctx = project_context(self.project)
        except Exception:
            ctx = ""
        verdict = review(reply, events, ctx, user_text)
        if not verdict["unsupported"]:
            return verdict
        if not events:
            # no tool results to correct against: report the figures (the UI says "sin verificar") without
            # rewriting a conversational answer
            return {**verdict, "tool_free": True}
        evidence = "\n".join(f"{ev['tool']}: {tools.to_json(ev['result'], 3000)}" for ev in events)
        prompt = REVIEW_PROMPT.format(bad=", ".join(verdict["unsupported"]), reply=reply, evidence=evidence)
        try:
            orch = Orchestrator(self.project, model=self.model, host=self.host)
            fixed = _strip_think(orch._chat([{"role": "user", "content": prompt}]).message.content or "")
        except Exception:
            fixed = ""
        if fixed:
            again = review(fixed, events, ctx, user_text)
            if len(again["unsupported"]) < len(verdict["unsupported"]):
                return {"checked": again["checked"], "unsupported": again["unsupported"], "corrected": True,
                        "original_unsupported": verdict["unsupported"], "final": fixed}
        note = ("\n\n> ⚠️ Revisor: no encontré estas cifras en los resultados de las herramientas: "
                + ", ".join(verdict["unsupported"]) + ". Compruébalas antes de usarlas.")
        return {**verdict, "final": reply + note}

    def _log(self, plan: dict, done: list[dict], events: list[dict]) -> None:
        """Log the delegation when it changed the project (read-only questions do not fill the log)."""
        changed = [ev["tool"] for ev in events if ev["tool"] in tools.REGISTRY and tools.REGISTRY[ev["tool"]].mutates]
        if not changed:
            return
        tracking.log_decision(
            self.project.id, self.project.current_step, "delegate",
            f"Supervisor → {' → '.join(d['title'] for d in done)} ({plan['backend']})",
            {"plan": plan, "agents": self._public(done), "mutating_tools": changed}, actor="supervisor")

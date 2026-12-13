"""Decision engine (Jev layer): request format, fallback and orchestrator routing, with Jev mocked."""

import os
import types

import pytest

from eddie.llm import decide as D
from eddie.llm import orchestrator


@pytest.fixture
def project(churn):
    from eddie.project import Project

    return Project.create("churn", churn.head(300))


class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, str(payload)

    def json(self):
        return self._p


def _fake_jev(monkeypatch, answer_for, status=200):
    sent = []

    def post(url, json, headers, timeout):
        sent.append({"url": url, "json": json, "headers": headers})
        if status != 200:
            return _Resp(status, {"detail": "boom"})
        return _Resp(200, {"model": "jev-1.14.0", "usage": {"input_tokens": 50, "output_tokens": 1},
                           "answers": {k: answer_for(q) for k, q in json["questions"].items()}})

    monkeypatch.setattr(D, "jev_key", lambda: "test-key")
    monkeypatch.setattr("httpx.post", post)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    return sent


def test_question_builders_match_jev_schema():
    assert D.noul("¿Hay fuga?", true="sí")["criteria"] == {"true": "sí"}
    assert D.choice("x", {"a": "A"})["criteria"] == {"a": "A"}
    assert D.score("x", ["bajo", "alto"])["type"] == "score"
    q = D.route_question({"make_chart": "Crea un gráfico. Detalles extra"})
    assert q["criteria"]["make_chart"] == "Crea un gráfico" and D.ANSWER_DIRECTLY in q["criteria"]


def test_decide_uses_jev_when_key_present(monkeypatch):
    sent = _fake_jev(monkeypatch, lambda q: {"type": "choice", "choice": "b", "confidence": 0.9,
                                             "probabilities": {"a": 0.1, "b": 0.9}})
    d = D.decide("estado", {"pick": D.choice("¿cuál?", {"a": None, "b": None})})
    assert d.backend == "jev" and d.answers["pick"]["choice"] == "b" and d.usage["input_tokens"] == 50
    assert sent[0]["headers"]["Authorization"] == "Bearer test-key"
    assert sent[0]["json"]["model"] == D.JEV_MODEL and sent[0]["json"]["state"] == "estado"


def test_decide_falls_back_to_local(monkeypatch):
    _fake_jev(monkeypatch, None, status=500)
    monkeypatch.setattr(D, "ask_local", lambda state, qs, model, host: {
        "model": "qwen-test", "answers": {"pick": {"type": "choice", "choice": "a", "confidence": 0.7}}})
    d = D.decide("s", {"pick": D.choice("?", {"a": None})})
    assert d.backend == "local" and "Jev no disponible" in d.fallback_reason
    with pytest.raises(D.JevError):
        D.decide("s", {"pick": D.choice("?", {"a": None})}, fallback=False)


def test_local_answer_conversion(monkeypatch):
    replies = iter(['{"answer": "b", "confidence": 0.8}', '{"answer": false, "confidence": 0.9}',
                    '{"answer": 2, "confidence": 0.6}'])

    class FakeClient:
        def __init__(self, host):
            pass

        def chat(self, model, messages, format, options, **kw):
            return types.SimpleNamespace(message=types.SimpleNamespace(content=next(replies)))

    monkeypatch.setattr("ollama.Client", FakeClient)
    out = D.ask_local("s", {"c": D.choice("?", {"a": None, "b": None}), "n": D.noul("?"),
                            "s": D.score("?", ["0", "1", "2"])})["answers"]
    assert out["c"]["probabilities"] == pytest.approx({"a": 0.2, "b": 0.8})
    assert out["n"]["noul"] == pytest.approx(0.1)
    assert out["s"]["score"] == 2.0


def test_routing_is_off_without_jev(project):
    assert not orchestrator.Orchestrator(project).routing_enabled()
    assert not orchestrator.Orchestrator(project, decisions="off").routing_enabled()
    assert orchestrator.Orchestrator(project, decisions="local").routing_enabled()


def test_route_restricts_tools_only_when_confident(project, monkeypatch):
    conf = {"v": 0.95}
    _fake_jev(monkeypatch, lambda q: {"type": "choice", "choice": "make_chart", "confidence": conf["v"]})
    o = orchestrator.Orchestrator(project)
    assert o.routing_enabled()
    schemas = orchestrator.tools.all_schemas("eda")
    r = o.route("grafica age por churned", schemas)
    assert r["apply"] and r["tool"] == "make_chart" and r["backend"] == "jev"
    conf["v"] = 0.3
    assert not o.route("algo ambiguo", schemas)["apply"]


@pytest.mark.skipif(not os.environ.get("EDDIE_JEV_TESTS"), reason="set EDDIE_JEV_TESTS=1 to call the real Jev API")
def test_live_jev_routing():
    names = {s["function"]["name"]: s["function"]["description"] for s in orchestrator.tools.all_schemas("eda")}
    d = D.decide({"mensaje_usuario": "grafica age por churned", "columnas": ["age", "churned"]},
                 {"tool": D.route_question(names)}, backend="jev", fallback=False)
    assert d.backend == "jev" and d.answers["tool"]["choice"] == "make_chart"


def test_advisor_caches_and_parses(project, monkeypatch):
    from eddie.llm import advisor

    calls = []

    def fake_decide(state, questions, backend=None, fallback=True, **kw):
        calls.append(questions)
        ans = {}
        for k, q in questions.items():
            if q["type"] == "choice":
                ans[k] = {"type": "choice", "choice": next(iter(q["criteria"])), "confidence": 0.8,
                          "probabilities": {o: 0.8 if i == 0 else 0.2 for i, o in enumerate(q["criteria"])}}
            elif q["type"] == "noul":
                ans[k] = {"type": "noul", "noul": 0.9}
            else:
                ans[k] = {"type": "score", "score": 1.7, "confidence": 0.6}
        return D.Decision(ans, "jev", "jev-test", 3)

    monkeypatch.setattr(D, "decide", fake_decide)
    cands = [{"column": "churned", "task": "classification", "reasons": ["binaria"]}]
    assert advisor.target_pick(project, "predecir abandono", cands)["column"] == "churned"
    advisor.target_pick(project, "predecir abandono", cands)
    assert len(calls) == 1  # second call served from advisor.json
    assert advisor.target_pick(project, "", cands) is None
    project.set_target("churned", "classification")
    assert advisor.leakage_check(project, ["cancellation_reason"]) == {"cancellation_reason": 0.9}
    sug = [{"description": f"paso {i}", "reason": "r"} for i in range(30)]
    rel = advisor.feature_relevance(project, sug)
    assert len(rel) == 30 and rel[0] == 1.7 and rel[-1] is None
    rd = advisor.export_readiness(project, {"model_name": "lgbm", "metrics": {"holdout": {"auc": 0.8},
                                                                               "roc": [[0, 1]]}}, [])
    assert rd["level"] == 2 and rd["label"] == advisor.READINESS_LEVELS[2]
    assert advisor._scalars({"a": 1, "roc": [1], "h": {"x": 2.0, "c": [1]}}) == {"a": 1.0, "h": {"x": 2.0}}


def test_route_direct_answer_drops_tools(project, monkeypatch):
    _fake_jev(monkeypatch, lambda q: {"type": "choice", "choice": D.ANSWER_DIRECTLY, "confidence": 0.95})
    r = orchestrator.Orchestrator(project).route("¿qué es la validación cruzada?",
                                                 orchestrator.tools.all_schemas("eda"))
    assert r["apply"] and r["tool"] == D.ANSWER_DIRECTLY

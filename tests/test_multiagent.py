"""Multi-agent assistant: specialists own disjoint roles, the supervisor delegates, the reviewer checks figures."""

import os
from types import SimpleNamespace as NS

import pytest

from eddie import tools, tracking
from eddie.llm import agents as A
from eddie.llm import orchestrator, supervisor
from eddie.project import Project


@pytest.fixture
def project(churn):
    return Project.create("churn", churn.head(800))


class FakeClient:
    """Answers each chat() with the next scripted round: (text, [(tool, args), ...])."""

    def __init__(self, rounds):
        self.rounds, self.calls = iter(rounds), []

    def chat(self, **kw):
        self.calls.append(kw)
        text, calls = next(self.rounds)
        tc = [NS(function=NS(name=n, arguments=a)) for n, a in calls] or None
        return NS(message=NS(content=text, tool_calls=tc))


def _fake(monkeypatch, rounds):
    client = FakeClient(rounds)
    monkeypatch.setattr(orchestrator, "_client", lambda host=None: client)
    return client


def test_every_tool_belongs_to_a_specialist_and_agents_see_only_theirs(project):
    assert A.unassigned_tools() == []
    for spec in A.SPECIALISTS.values():
        assert set(spec.tools) <= set(tools.REGISTRY)
        names = {s["function"]["name"] for s in orchestrator.Orchestrator(project, agent=spec).tool_schemas()}
        assert names == set(spec.tools)
    assert "train_models" not in A.SPECIALISTS["datos"].tools
    assert "set_target" not in A.SPECIALISTS["modelado"].tools
    for step in orchestrator.STEPS:  # every UI step has an owner
        assert A.for_step(step).name in A.SPECIALISTS


@pytest.mark.parametrize("text, plan", [
    ("grafica monthly_charges por churned", ["datos"]),
    ("¿cuántos clientes tienen contrato mensual?", ["datos"]),
    ("fija churned como objetivo", ["features"]),
    ("entrena los modelos", ["modelado"]),
    ("explícame el mejor modelo con SHAP", ["explicador"]),
    ("entrena los modelos y explícame el mejor", ["modelado", "explicador"]),
    ("hola, ¿qué tal?", []),
    ("¿hay alguna oportunidad de mejora?", []),          # "tun" inside "oportunidad" is not tuning
    ("¿Qué queda por hacer?", []),                       # "eda" inside "queda" is not EDA
    ("Explica, en pocas palabras, el gráfico", ["explicador"]),  # commas alone do not chain two agents
])
def test_supervisor_rules(text, plan):
    assert supervisor.rule_plan(text) == plan


def test_supervisor_defaults_to_the_step_owner(project):
    project.current_step = "entrenamiento"
    sup = supervisor.Supervisor(project, decisions="off")
    assert sup.plan("hola") == {"agents": ["modelado"], "backend": "paso", "confidence": None}


def test_reviewer_flags_invented_figures_and_accepts_tool_figures():
    events = [{"tool": "query_data", "args": {}, "result": {"rows": [{"tasa": 0.4275, "n": 1234}]}}]
    ok = supervisor.review("La tasa es 42.75 % (0,43) sobre 1,234 clientes; usa 5 folds.", events)
    assert ok["unsupported"] == [] and ok["checked"] >= 3
    bad = supervisor.review("La tasa es 61.2 % sobre 1234 clientes.", events)
    assert bad["unsupported"] == ["61.2 %"]


@pytest.mark.parametrize("reply, evidence, bad", [
    ("Hay 7.043 filas.", {"n": 7043}, []),                   # Spanish thousands separator
    ("Total 1.234,56 €", {"t": 1234.56}, []),
    ("La caída es de −0,12.", {"d": -0.12}, []),             # Unicode minus
    ("Invento 0.91.", {"x": 91.2}, ["0.91"]),                # ×100 only for percentages
    ("Bajó un -5 %.", {"d": 0.05}, ["-5 %"]),                # the sign counts
    ("Datos de 2024-01-05 en tenure_2024.", {}, []),         # dates and names are not figures
])
def test_reviewer_number_formats(reply, evidence, bad):
    ev = [{"tool": "query_data", "args": {}, "result": evidence}]
    assert supervisor.review(reply, ev)["unsupported"] == bad


def test_reviewer_accepts_figures_from_the_user_and_tool_args():
    ev = [{"tool": "set_threshold", "args": {"threshold": 0.35}, "result": {"ok": True}}]
    assert supervisor.review("Umbral fijado en 0.35.", ev)["unsupported"] == []
    assert supervisor.review("Uso 0,42 como pediste.", [], user_text="pon el umbral en 0,42")["unsupported"] == []


def test_reviewer_checks_answers_without_tools(project, monkeypatch):
    _fake(monkeypatch, [("La tasa de abandono es 31,7 %.", [])])
    res = supervisor.Supervisor(project, decisions="off").chat([{"role": "user", "content": "hola"}])
    assert res.review["unsupported"] == ["31,7 %"] and res.review.get("tool_free")
    assert res.reply == "La tasa de abandono es 31,7 %."  # reported in the badge, not rewritten


def test_specialist_cannot_run_another_agents_tools(project, monkeypatch):
    _fake(monkeypatch, [("", [("train_models", {})])])
    spec = A.SPECIALISTS["datos"]
    res = orchestrator.Orchestrator(project, decisions="off", agent=spec).chat(
        [{"role": "user", "content": "entrena"}])
    assert res.events == [] and "train_models" in res.reply
    assert not tracking.list_runs(project.id)


def test_second_agent_failure_keeps_partial_reply_and_logs(project, monkeypatch):
    rounds = iter([("Listo: churned es el objetivo.", [])])

    class Client:
        def chat(self, **kw):
            try:
                text, _ = next(rounds)
            except StopIteration:
                raise ConnectionError("Ollama se cayó")
            return NS(message=NS(content=text, tool_calls=None))

    monkeypatch.setattr(orchestrator, "_client", lambda host=None: Client())
    sup = supervisor.Supervisor(project, decisions="off")
    sup.plan = lambda text: {"agents": ["features", "datos"], "backend": "regla", "confidence": 1.0}
    res = sup.chat([{"role": "user", "content": "Fija churned como variable objetivo y luego cuenta las filas"}])
    assert res.error and "Ollama se cayó" in res.reply and "churned es el objetivo" in res.reply
    assert "supervisor" in {d["actor"] for d in tracking.list_decisions(project.id, 20)}


def test_handoff_passes_the_blackboard_and_logs_agent_actors(project, monkeypatch):
    client = _fake(monkeypatch, [
        ("", [("suggest_target", {})]),                       # features: one tool round
        ("Sugiero churned como objetivo.", []),               # features: reply
        ("", [("query_data", {"sql": "SELECT COUNT(*) AS n FROM data"})]),  # datos
        ("Hay 800 filas.", []),
    ])
    sup = supervisor.Supervisor(project, decisions="off")
    sup.plan = lambda text: {"agents": ["features", "datos"], "backend": "regla", "confidence": 1.0}
    seen = []
    res = sup.chat([{"role": "user", "content": "sugiere el objetivo y luego cuenta filas"}], on_event=seen.append)
    assert res.error is None
    assert [a["name"] for a in res.agents] == ["features", "datos"]
    assert [ev["agent"] for ev in res.events] == ["features", "datos"]
    assert [e["agent"] for e in seen if e["status"] == "agent"] == ["features", "datos"]
    # the second specialist's system prompt carries the blackboard with the first one's work
    datos_system = client.calls[2]["messages"][0]["content"]
    assert "Trabajo previo de otros agentes" in datos_system and "suggest_target" in datos_system
    assert "Features" in res.reply and "800" in res.reply
    tool_names = {t["function"]["name"] for t in client.calls[2]["tools"]}
    assert tool_names == set(A.SPECIALISTS["datos"].tools)
    assert res.review["unsupported"] == []


def test_specialist_change_is_logged_with_its_actor(project, monkeypatch):
    _fake(monkeypatch, [("Listo: churned es el objetivo.", [])])
    project.current_step = "objetivo"
    res = supervisor.Supervisor(project, decisions="off").chat(
        [{"role": "user", "content": "Fija churned como variable objetivo"}])
    assert res.error is None and res.agents[0]["name"] == "features"
    assert Project.load(project.id).target == "churned"
    actors = {d["actor"] for d in tracking.list_decisions(project.id, 20)}
    assert "llm:features" in actors and "supervisor" in actors


def test_reviewer_corrects_with_the_model(project, monkeypatch):
    _fake(monkeypatch, [
        ("", [("query_data", {"sql": "SELECT COUNT(*) AS n FROM data"})]),
        ("Hay 4321 filas.", []),
        ("Hay 800 filas.", []),  # the reviewer's correction call
    ])
    res = supervisor.Supervisor(project, decisions="off").chat([{"role": "user", "content": "¿cuántas filas hay?"}])
    assert res.reply == "Hay 800 filas."
    assert res.review["corrected"] and res.review["original_unsupported"] == ["4321"]


def test_single_assistant_unchanged(project, monkeypatch):
    client = _fake(monkeypatch, [("Hola.", [])])
    res = orchestrator.Orchestrator(project, decisions="off").chat([{"role": "user", "content": "hola"}])
    assert res.reply == "Hola." and res.agents == [] and res.review is None
    assert "Eres EDDIE" in client.calls[0]["messages"][0]["content"]


def test_mcp_ask_agent_validates_input(project, monkeypatch):
    from eddie import mcp_server

    assert "projects" in mcp_server.ask_agent_impl("no-existe", "hola")
    assert mcp_server.ask_agent_impl(project.id, "hola", agent="chef")["agents"] == sorted(A.SPECIALISTS)
    monkeypatch.setattr(orchestrator, "available", lambda *a, **k: (True, "ok"))
    _fake(monkeypatch, [("Hola desde Modelado.", [])])
    out = mcp_server.ask_agent_impl(project.id, "hola", agent="modelado")
    assert out["reply"] == "Hola desde Modelado." and out["agents"][0]["name"] == "modelado"


@pytest.mark.skipif(not os.environ.get("EDDIE_LLM_TESTS"), reason="set EDDIE_LLM_TESTS=1 to run live Ollama tests")
def test_live_multiagent_compound_request(project):
    ok, msg = orchestrator.available()
    if not ok:
        pytest.skip(msg)
    project.current_step = "objetivo"
    res = supervisor.Supervisor(project, decisions="off").chat(
        [{"role": "user", "content": "Fija churned como objetivo y luego grafica tenure_months por churned"}])
    assert res.error is None
    assert [a["name"] for a in res.agents] == ["features", "datos"]
    assert Project.load(project.id).target == "churned"

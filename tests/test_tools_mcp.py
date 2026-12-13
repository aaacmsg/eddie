import asyncio
import json
import os

import pytest

from eddie import tools, tracking
from eddie.llm import orchestrator
from eddie.project import Project


@pytest.fixture
def project(churn):
    return Project.create("churn", churn.head(800))


def test_schemas_are_valid():
    for s in tools.all_schemas():
        f = s["function"]
        assert f["name"] in tools.REGISTRY and f["description"]
        assert "project" not in f["parameters"]["properties"]
        assert "actor" not in f["parameters"]["properties"]
    step = [s["function"]["name"] for s in tools.all_schemas("eda")]
    assert "query_data" in step and "train_models" not in step


def test_tool_flow_logs_llm_decisions(project):
    assert tools.call("dataset_overview", project)["rows"] == 800
    assert tools.call("list_insights", project, {"top_n": 3})["insights"]
    res = tools.call("set_target", project, {"column": "churned", "task": "classification"})
    assert res["ok"] and project.target == "churned"
    q = tools.call("query_data", project, {"sql": "SELECT contract, COUNT(*) AS n, AVG(churned) AS rate FROM data GROUP BY contract"})
    assert q["rows"] == 3
    assert "error" in tools.call("query_data", project, {"sql": "DROP TABLE data"})
    res = tools.call("add_feature", project, {"op": "drop", "columns": ["customer_id"]})
    assert res["ok"]
    assert "error" in tools.call("add_feature", project, {"op": "log1p", "column": "nope"})
    chart = tools.call("make_chart", project, {"kind": "histogram", "x": "churned", "y": "monthly_charges"})
    assert chart["chart"]["x"] == "monthly_charges" and chart["chart"]["color"] == "churned"
    assert "error" in tools.call("unknown_tool", project)
    actors = {d["actor"] for d in tracking.list_decisions(project.id)}
    assert "llm" in actors


def test_json_tool_call_recovery():
    text = 'Voy a usar {"name": "list_insights", "arguments": {"top_n": 3}} ahora'
    m = list(orchestrator._JSON_CALL.finditer(text))
    assert m and m[0].group(1) == "list_insights" and json.loads(m[0].group(2)) == {"top_n": 3}


def test_project_context(project):
    project.set_target("churned", "classification")
    ctx = orchestrator.project_context(project)
    assert "churned" in ctx and "Decisiones recientes" in ctx


def test_mcp_server_roundtrip(tmp_path):
    from eddie.mcp_server import build_server

    from tests.conftest import DATA

    server = build_server()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"create_project_from_file", "list_insights", "train_models", "export_kedro"} <= names
    r = asyncio.run(server.call_tool("create_project_from_file", {"path": str(DATA / "house_prices.csv")}))
    pid = json.loads(r.content[0].text)["project_id"]
    r = asyncio.run(server.call_tool("set_target", {"project_id": pid, "column": "price", "task": "regression"}))
    assert json.loads(r.content[0].text)["ok"]
    assert Project.load(pid).target == "price"


@pytest.mark.skipif(not os.environ.get("EDDIE_LLM_TESTS"), reason="set EDDIE_LLM_TESTS=1 to run live Ollama tests")
def test_live_llm_sets_target(project):
    ok, msg = orchestrator.available()
    if not ok:
        pytest.skip(msg)
    project.current_step = "objetivo"
    res = orchestrator.Orchestrator(project).chat(
        [{"role": "user", "content": "Quiero predecir qué clientes abandonan (churned). Fija esa variable objetivo."}])
    assert res.error is None
    assert Project.load(project.id).target == "churned"


def test_fast_path_set_target(project):
    o = orchestrator.Orchestrator(project)
    assert o._fast_path("Fija churned como variable objetivo") == (
        "set_target", {"column": "churned", "task": "classification",
                       "reason": "Pedido explícito del usuario: Fija churned como variable objetivo"})
    assert o._fast_path("¿qué variable objetivo me recomiendas?") is None


def test_streaming_hides_json_and_collects_tool_calls(project, monkeypatch):
    from types import SimpleNamespace as NS

    def chunks(parts, calls=None):
        out = [NS(message=NS(content=p, tool_calls=None)) for p in parts]
        if calls:
            out.append(NS(message=NS(content="", tool_calls=calls)))
        return iter(out)

    rounds = iter([
        chunks(["", '{"name": "x"'], [NS(function=NS(name="dataset_overview", arguments={}))]),
        chunks(["Hola", ", el dataset", " tiene 800 filas."]),
    ])

    class FakeClient:
        def chat(self, **kw):
            assert kw["stream"] and kw["keep_alive"] and kw["options"]["num_ctx"]
            return next(rounds)

    monkeypatch.setattr(orchestrator, "_client", lambda host=None: FakeClient())
    seen = []
    res = orchestrator.Orchestrator(project, decisions="off").chat(
        [{"role": "user", "content": "resume el dataset"}], on_text=seen.append)
    assert [e["tool"] for e in res.events] == ["dataset_overview"]
    assert res.reply == "Hola, el dataset tiene 800 filas."
    assert seen == ["Hola", "Hola, el dataset", "Hola, el dataset tiene 800 filas."]  # no JSON shown

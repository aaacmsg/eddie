"""Headless smoke tests of every Streamlit page (no browser, LLM disabled)."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["ingesta", "objetivo", "eda", "insights", "features", "estrategia", "entrenamiento", "explicabilidad",
         "exportar", "bitacora"]


@pytest.fixture
def trained_project(churn, monkeypatch):
    from eddie.agents import training
    from eddie.project import Project

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # LLM unreachable: UI must still work
    p = Project.create("ui", churn.head(600))
    p.set_target("churned", "classification")
    p.add_feature_step({"op": "drop", "columns": ["customer_id", "country", "cancellation_reason", "agent_notes"]})
    p.set_strategy({"engine": "native", "models": ["dummy", "logreg", "lightgbm"], "metric": "roc_auc",
                    "cv_scheme": "stratified", "folds": 3, "holdout": 0.2, "fix_imbalance": False,
                    "cluster_features": 0, "tune_iter": 3, "ignore_features": []})
    training.compare(p)
    training.finalize(p, "lightgbm")
    return p


def test_all_pages_render(trained_project):
    from eddie.llm import orchestrator

    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.session_state["project_id"] = trained_project.id
    at.session_state["llm_status"] = (False, "offline (test)")
    at.session_state["llm_status_model"] = orchestrator.LLM_MODEL
    at.run()
    assert not at.exception, at.exception
    for page in PAGES:
        at.session_state["_eddie_page"] = page
        at.run()
        assert not at.exception, f"{page}: {at.exception}"


def _click(at, label):
    btn = next(b for b in at.button if b.label == label)
    btn.click()
    at.run()
    assert not at.exception, at.exception


def test_guided_flow_by_clicking(monkeypatch):
    """Demo dataset -> confirm target -> apply top insight -> save strategy -> compare models."""
    from eddie.llm import orchestrator
    from eddie.project import Project

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    at.session_state["llm_status"] = (False, "offline (test)")
    at.session_state["llm_status_model"] = orchestrator.LLM_MODEL
    at.session_state["assistant_on"] = False
    at.run()
    at.button(key="demo_houses").click()
    at.run()
    assert not at.exception, at.exception
    pid = at.session_state["project_id"]

    at.session_state["_eddie_page"] = "objetivo"
    at.run()
    _click(at, "Confirmar objetivo")
    p = Project.load(pid)
    assert p.target == "price" and p.task == "regression"

    at.session_state["_eddie_page"] = "insights"
    at.run()
    assert not at.exception, at.exception

    at.session_state["_eddie_page"] = "estrategia"
    at.run()
    _click(at, "Guardar estrategia")
    p = Project.load(pid)
    assert p.strategy["metric"] in ("rmse", "mae")
    p.set_strategy({**p.strategy, "models": ["dummy", "ridge"], "folds": 3})

    at.session_state["_eddie_page"] = "entrenamiento"
    at.run()
    _click(at, "▶️ Comparar modelos")
    from eddie.agents import training

    assert training.last_leaderboard(Project.load(pid))[0]["model_key"] == "ridge"


def test_chat_persistence(churn):
    from eddie.project import Project
    from eddie.ui.common import load_chat, save_chat

    p = Project.create("chat", churn.head(50))
    assert load_chat(p) == []
    save_chat(p, [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¡hola!", "events": []}])
    assert [m["role"] for m in load_chat(p)] == ["user", "assistant"]

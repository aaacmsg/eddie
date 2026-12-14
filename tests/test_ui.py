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


def test_pages_with_jev_advice(trained_project, monkeypatch):
    """With a (mocked) Jev, objetivo/insights/features/exportar show its advice without errors."""
    from eddie.llm import advisor, orchestrator

    trained_project.goal = "anticipar qué clientes cancelan"
    trained_project.save()
    monkeypatch.setattr("eddie.llm.decide.jev_key", lambda: "test-key")
    monkeypatch.setattr(advisor, "target_pick", lambda p, g, c: {
        "column": "churned", "confidence": 0.97, "probabilities": {"churned": 0.97, "region": 0.03}, "latency_ms": 5})
    monkeypatch.setattr(advisor, "leakage_check", lambda p, cols: {c: 0.9 for c in cols})
    monkeypatch.setattr(advisor, "feature_relevance", lambda p, sug: [1.8] * len(sug))
    monkeypatch.setattr(advisor, "export_readiness", lambda p, run, f: {
        "score": 1.6, "confidence": 0.7, "level": 2, "label": advisor.READINESS_LEVELS[2], "latency_ms": 5})
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.session_state["project_id"] = trained_project.id
    at.session_state["llm_status"] = (False, "offline (test)")
    at.session_state["llm_status_model"] = orchestrator.LLM_MODEL
    texts = {}
    for page in ["objetivo", "insights", "features", "exportar"]:
        at.session_state["_eddie_page"] = page
        at.run()
        assert not at.exception, f"{page}: {at.exception}"
        texts[page] = " ".join(str(e.value) for e in list(at.info) + list(at.success) + list(at.markdown)
                               + list(at.caption))
    assert "Jev** elige **churned" in texts["objetivo"]
    assert "Jev preseleccionó" in texts["features"]
    assert "Listo para producción" in texts["exportar"]


def test_eda_board_and_cleaning_clicks(trained_project):
    """EDA tabs render; every board panel kind renders; yes/no on a cleaning card is applied and logged."""
    from eddie import tracking
    from eddie.llm import orchestrator
    from eddie.project import Project

    p = Project.load(trained_project.id)
    p.set_step("eda")
    for kind, params in [("dataset", {}), ("column", {"column": "satisfaction"}), ("grouped", {"by": "region"}),
                         ("outliers", {}), ("segments", {"k": 3}), ("cleaning", {}), ("correlations", {}),
                         ("query", {"sql": "SELECT region, COUNT(*) AS n FROM data GROUP BY region"}),
                         ("chart", {"chart": {"kind": "histogram", "x": "age"}})]:
        p.add_analysis({"kind": kind, "params": params, "title": kind, "step": "eda"})
    p.add_analysis({"kind": "column", "params": {"column": "age"}, "title": "edad", "step": "features"})
    at = st_testing.AppTest.from_file(APP, default_timeout=240)
    at.session_state["project_id"] = p.id
    at.session_state["llm_status"] = (False, "offline (test)")
    at.session_state["llm_status_model"] = orchestrator.LLM_MODEL
    at.session_state["_eddie_page"] = "eda"
    at.run()
    assert not at.exception, at.exception
    yes = [b for b in at.button if b.label == "✅ Sí, aplicar"]
    assert yes
    yes[0].click()
    at.run()
    assert not at.exception, at.exception
    assert any(d["action"] == "cleaning_accept" for d in tracking.list_decisions(p.id, 30))
    at.session_state["_eddie_page"] = "features"
    at.run()
    assert not at.exception, at.exception
    assert any("Análisis fijados" in str(h.value) for h in at.subheader)


def test_llm_status_recovers_when_ollama_starts(monkeypatch):
    """A failed check is not sticky: once Ollama answers, the sidebar turns green without a restart."""
    from eddie.llm import orchestrator
    from eddie.ui import common

    status = {"ok": False}
    monkeypatch.setattr(orchestrator, "available",
                        lambda model=None, host=None: (True, "listo") if status["ok"] else (False, "caído"))
    monkeypatch.setattr(orchestrator, "list_models", lambda host=None: [orchestrator.LLM_MODEL] if status["ok"] else [])
    monkeypatch.setattr(common, "LLM_RETRY_SECONDS", 0.0)
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.session_state["assistant_on"] = False
    at.run()
    assert not at.exception, at.exception
    assert any("caído" in c.value for c in at.caption)
    assert any(b.label == "🔄 Reintentar conexión" for b in at.button)
    status["ok"] = True
    next(b for b in at.button if b.label == "🔄 Reintentar conexión").click()
    at.run()
    assert not at.exception, at.exception
    assert any("listo" in c.value for c in at.caption)
    assert not any(b.label == "🔄 Reintentar conexión" for b in at.button)

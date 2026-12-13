"""Modular EDA: analyses, cleaning plan with yes/no decisions (logged) and the pinned board."""

import pytest

from eddie import tools, tracking
from eddie.agents import analysis as A
from eddie.project import Project


@pytest.fixture
def project(churn):
    p = Project.create("churn", churn)
    p.set_target("churned", "classification")
    return p


def test_column_grouped_dataset(project):
    df = project.data()
    r = A.column_report(df, "satisfaction", "churned", "classification")
    assert r["null_pct"] > 5 and r["target_relation"]["by_group"] and r["recommendations"]
    g = A.grouped(df, "contract", "churned", "classification")
    rates = {row["contract"]: row["tasa_churned=1"] for row in g["table"]}
    assert rates["mensual"] > rates["anual"]  # planted effect
    assert A.dataset_summary(df)["rows"] == df.height


def test_outlier_relations(project):
    r = A.outlier_relations(project.data(), "churned", "classification")
    by = {c["column"]: c for c in r["columns"]}
    assert by["last_login_days"]["informative"] is True  # long-inactive customers churn more
    assert any({p["a"], p["b"]} == {"monthly_charges", "total_charges"} for p in r["related_pairs"])
    assert 0 < r["rows_with_2plus_pct"] < r["rows_with_any_pct"]


def test_segments(project):
    r = A.segments(project.data(), "churned", "classification")
    assert 2 <= r["k"] <= 6 and len(r["profiles"]) == r["k"] and len(r["points"]["x"]) <= 2000
    assert sum(p["n"] for p in r["profiles"]) == project.data().height


def test_cleaning_plan_and_leakage_via_nulls(project):
    recs = {r["id"]: r for r in A.cleaning_plan(project.data(), "churned", "classification")}
    leak = recs["nulls:cancellation_reason"]
    assert leak["steps"] == [{"op": "drop", "columns": ["cancellation_reason"]}]  # no missing indicator
    assert "fuga" in leak["title"]
    sat = recs["nulls:satisfaction"]
    assert sat["steps"][0]["op"] == "fill_null" and sat["alternatives"]
    assert recs["outliers:last_login_days"]["steps"] == []  # informative outliers: keep


def test_decide_cleaning_yes_and_no_are_logged(project):
    recs = {r["id"]: r for r in A.cleaning_plan(project.data(), "churned", "classification")}
    project.decide_cleaning(recs["nulls:satisfaction"], True, "la mediana es razonable", option=1)
    assert project.data()["satisfaction"].null_count() == 0
    res = tools.call("decide_cleaning", project, {"recommendation_id": "drop:country", "accept": False,
                                                  "reason": "la necesitamos en el reporte"})
    assert res["ok"] and not res["accepted"] and "country" in project.data().columns
    acts = [d["action"] for d in tracking.list_decisions(project.id, 20)]
    assert "cleaning_accept" in acts and "cleaning_reject" in acts
    pending = tools.call("cleaning_plan", project, {})["pending"]
    assert all(p["id"] not in ("nulls:satisfaction", "drop:country") for p in pending)
    project.reopen_cleaning("drop:country")
    assert "drop:country" in [p["id"] for p in tools.call("cleaning_plan", project, {})["pending"]]


def test_board_tools(project):
    project.set_step("eda")
    r = tools.call("add_analysis", project, {"kind": "grouped", "by": "region", "note": "pedido del usuario"})
    assert r["ok"] and r["step"] == "eda"
    assert tools.call("add_analysis", project, {"kind": "column", "column": "nope"}).get("error")
    lenient = tools.call("add_analysis", project, {"kind": "grouped", "columns": ["contract"]})  # by in columns
    assert lenient["ok"]
    project.remove_analysis(lenient["id"])
    tools.call("add_analysis", project, {"kind": "query", "sql": "SELECT region, COUNT(*) n FROM data GROUP BY region"})
    p = Project.load(project.id)
    assert [m["kind"] for m in p.analyses] == ["grouped", "query"]
    tools.call("remove_analysis", p, {"analysis_id": p.analyses[0]["id"]})
    assert [m["kind"] for m in Project.load(project.id).analyses] == ["query"]
    acts = [d["action"] for d in tracking.list_decisions(project.id, 20)]
    assert acts.count("add_analysis") == 3 and acts.count("remove_analysis") == 2
    out = tools.call("outlier_analysis", p, {})
    assert out["analysis"]["kind"] == "outliers" and out["result"]["columns"]

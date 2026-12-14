import sqlite3

import polars as pl
import pytest

from eddie import tracking
from eddie.agents import insights, outliers, quality, stats, target
from eddie.ingest import list_tables, load_file, load_sql, redact_url
from eddie.project import Project
from eddie.runtime.features import FeatureStepError, apply_steps, describe_step


def test_ingest_csv_parses_dates_and_nulls(churn):
    assert churn.height == 3000
    assert churn.schema["signup_date"].is_temporal()
    assert churn["satisfaction"].null_count() > 0


def test_ingest_semicolon_csv():
    df = load_file(b"a;b;c\n1;x;2020-01-01\n2;y;2020-02-01\n", filename="t.csv")
    assert df.columns == ["a", "b", "c"] and df.schema["c"].is_temporal()


def test_ingest_sql(tmp_path, churn):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    churn.head(50).drop("signup_date").to_pandas().to_sql("customers", con, index=False)
    con.close()
    url = f"sqlite:///{db.as_posix()}"
    assert "customers" in list_tables(url)
    assert load_sql(url, table="customers").height == 50
    assert load_sql(url, query="SELECT age, churned FROM customers WHERE age > 30", limit=5).height <= 5
    with pytest.raises(ValueError):
        load_sql(url, query="DELETE FROM customers")
    assert "secret" not in redact_url("postgresql://u:secret@h/db")


def test_column_kinds(churn):
    k = quality.kinds_map(churn)
    assert k["customer_id"] == "id"
    assert k["country"] == "constant"
    assert k["signup_date"] == "datetime"
    assert k["agent_notes"] == "text"
    assert k["churned"] == "boolean"
    assert k["support_tickets"] == "numeric"


def test_quality_summary(churn):
    q = quality.dataset_quality(churn)
    assert q["rows"] == 3000 and 0 < q["quality_score"] <= 100


def test_stats_and_outliers(churn):
    s = stats.numeric_summary(churn["monthly_charges"])
    assert s["p50"] is not None and s["skew"] > 0
    assert outliers.univariate(churn)
    iso = outliers.isolation_forest(churn)
    assert iso["n_anomalies"] >= 0
    assoc = stats.target_association(churn, "churned", "classification")
    assert assoc[0]["mutual_info"] >= assoc[-1]["mutual_info"]


def test_target_suggestion(churn, houses):
    assert target.suggest_targets(churn)[0]["column"] == "churned"
    top = target.suggest_targets(houses)[0]
    assert top["column"] == "price" and top["task"] == "regression"


def test_insights_rank_leakage_first(churn):
    ins = insights.generate(churn, "churned", "classification")
    assert ins[0]["category"] == "leakage" and "cancellation_reason" in ins[0]["columns"]
    assert ins == sorted(ins, key=lambda i: -i["score"])
    assert any(i["id"] == "id_customer_id" for i in ins)


def test_feature_runtime(churn):
    steps = [
        {"op": "drop", "columns": ["customer_id", "country"]},
        {"op": "datetime_parts", "column": "signup_date", "parts": ["year", "month"]},
        {"op": "log1p", "column": "monthly_charges"},
        {"op": "ratio", "a": "total_charges", "b": "tenure_months", "name": "avg_charge"},
        {"op": "missing_indicator", "column": "satisfaction"},
        {"op": "sql_expr", "expression": "support_tickets * 2 + 1", "name": "tick2"},
        {"op": "filter_rows", "condition": "age >= 20"},
    ]
    out = apply_steps(churn, steps)
    assert {"signup_date_year", "monthly_charges_log1p", "avg_charge", "satisfaction_is_missing", "tick2"} <= set(out.columns)
    assert "customer_id" not in out.columns and out.height < churn.height
    assert apply_steps(churn, steps, mode="inference").height == churn.height
    assert describe_step(steps[2])
    with pytest.raises(FeatureStepError):
        apply_steps(churn, [{"op": "log1p", "column": "nope"}])


def test_project_lifecycle_and_decisions(churn):
    p = Project.create("Churn demo", churn, {"type": "file", "name": "customer_churn.csv"})
    p.set_target("churned", "classification", "obvious target")
    p.add_feature_step({"op": "drop", "columns": ["customer_id"]})
    with pytest.raises(ValueError):
        p.add_feature_step({"op": "drop", "columns": ["churned"]})
    q = Project.load(p.id)
    assert q.target == "churned" and len(q.feature_steps) == 1
    assert "customer_id" not in q.data().columns
    actions = [d["action"] for d in tracking.list_decisions(p.id)]
    assert actions[::-1] == ["create_project", "set_target", "add_feature_step"]
    q.remove_feature_step(0)
    assert "customer_id" in Project.load(p.id).data().columns
    assert Project.list_all()[0]["id"] == p.id


def test_feature_steps_cannot_read_the_target(churn):
    """Issue #46: a step may not read the current target value through any parameter."""
    p = Project.create("guard", churn)
    p.set_target("churned", "classification")
    leaks = [
        {"op": "product", "a": "churned", "b": "tenure_months", "name": "leak"},
        {"op": "ratio", "a": "monthly_charges", "b": "churned", "name": "leak"},
        {"op": "sql_expr", "expression": "churned * 2", "name": "leak"},
        {"op": "sql_expr", "expression": "CASE WHEN churned = 1 THEN 1 ELSE 0 END", "name": "leak"},
        {"op": "missing_indicator", "column": "churned"},
        {"op": "drop", "columns": ["churned"]},
    ]
    for step in leaks:
        with pytest.raises(ValueError):
            p.add_feature_step(step)
    assert p.feature_steps == []
    p.add_feature_step({"op": "sql_expr", "expression": "total_charges / tenure_months", "name": "avg_charge"})
    assert "avg_charge" in p.data().columns


def test_add_feature_tool_reports_target_leak(churn):
    from eddie import tools

    p = Project.create("guard-tool", churn)
    p.set_target("churned", "classification")
    res = tools.call("add_feature", p, {"op": "sql_expr", "expression": "churned + 1", "name": "x"})
    assert "error" in res and p.feature_steps == []

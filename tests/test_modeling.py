import joblib
import pytest

from eddie import tracking
from eddie.agents import explain, features, recommend, training
from eddie.project import Project
from eddie.runtime import modeling as M
from tests.conftest import DATA

CHURN_STEPS = [
    {"op": "drop", "columns": ["customer_id", "country", "cancellation_reason", "agent_notes"]},
    {"op": "datetime_parts", "column": "signup_date", "parts": ["year", "month"]},
]


@pytest.fixture
def churn_project(churn):
    p = Project.create("churn", churn.head(1200))
    p.set_target("churned", "classification")
    for s in CHURN_STEPS:
        p.add_feature_step(s)
    return p


def test_feature_suggestions(churn):
    sug = features.suggest(churn, "churned", "classification")
    ops = [s["step"]["op"] for s in sug]
    assert ops[0] == "drop" and "datetime_parts" in ops
    assert any(s["step"]["op"] == "ratio" and s["step"]["a"] == "total_charges" for s in sug)


def test_recommendation_classification(churn_project):
    rec = recommend.recommend(churn_project.data(), "churned", "classification")
    keys = [m["key"] for m in rec["models"]]
    assert "dummy" in keys and "lightgbm" in keys
    assert rec["validation"]["scheme"] == "stratified"
    assert rec["metric"]["primary"] in ("roc_auc", "pr_auc")
    st = recommend.default_strategy(rec)
    assert st["models"] and st["metric"] == rec["metric"]["primary"]


def test_recommendation_timeseries_and_small(houses):
    rec = recommend.recommend(houses.head(300), "price", "regression", time_column="age_years")
    assert rec["validation"]["scheme"] == "timeseries"
    rec = recommend.recommend(houses.head(300), "price", "regression")
    assert rec["validation"]["scheme"] == "repeated"


def test_compare_finalize_explain_classification(churn_project):
    p = churn_project
    p.set_strategy({"engine": "native", "models": ["dummy", "logreg", "lightgbm"], "metric": "roc_auc",
                    "cv_scheme": "stratified", "folds": 3, "holdout": 0.2, "fix_imbalance": True,
                    "cluster_features": 3, "tune_iter": 3})
    board = training.compare(p)
    assert board[-1]["model_key"] == "dummy" and board[0]["cv_score"] > 0.6
    assert all(r["error"] is None for r in board)
    run = training.finalize(p, "lightgbm", tune=True)
    assert run["holdout_score"] > 0.6 and run["run_id"] in Project.load(p.id).run_ids
    sh = explain.shap_values(run["run_id"])
    assert sh["method"] == "tree" and sh["by_column"][0]["share"] > 0
    assert any(c["column"] == "cluster" for c in sh["by_column"])  # cluster features made it to the model
    diags = explain.diagnostics(run["run_id"], sh)
    assert diags and all("title" in d for d in diags)
    bundle = joblib.load(run["artifact"])
    pred = M.predict(bundle, p.data().to_pandas().head(5))
    assert set(pred["prediction"]) <= {"0", "1"} and "proba_1" in pred
    ens = training.finalize(p, "ensemble", members=["logreg", "lightgbm"])
    assert ens["model_name"].startswith("Ensemble")
    assert len(tracking.list_runs(p.id)) == 2
    assert not explain.compare_runs(p.id).empty


def test_regression_and_clustering(houses):
    p = Project.create("houses", houses)
    p.set_target("price", "regression")
    p.set_strategy({"engine": "native", "models": ["dummy", "ridge", "rf"], "metric": "rmse",
                    "cv_scheme": "kfold", "folds": 3, "holdout": 0.2})
    board = training.compare(p)
    assert board[0]["cv_score"] < board[-1]["cv_score"]  # lower RMSE first, dummy last
    run = training.finalize(p, board[0]["model_key"])
    assert run["metrics"]["holdout"]["r2"] > 0.5
    assert "residuals" in run["metrics"]

    c = Project.create("houses-seg", houses.drop("price"))
    c.set_target(None, "clustering")
    c.set_strategy({"engine": "native", "models": ["kmeans"], "k_range": [2, 4], "metric": "silhouette"})
    board = training.compare(c)
    assert board and board[0]["cv_score"] > 0
    run = training.finalize(c, "kmeans", k=board[0]["k"])
    assert run["metrics"]["cluster_profile"]["sizes"]


def test_compare_advice():
    lb = [{"model_key": "lightgbm", "model_name": "LightGBM", "cv_score": 0.80},
          {"model_key": "logreg", "model_name": "LR", "cv_score": 0.795},
          {"model_key": "dummy", "model_name": "D", "cv_score": 0.5}]
    adv = recommend.compare_advice(lb, "roc_auc")
    assert adv["ensemble"] and set(adv["members"]) == {"lightgbm", "logreg"}


def test_threshold_tuning(churn_project):
    p = churn_project
    p.set_strategy({"engine": "native", "models": ["logreg"], "metric": "roc_auc", "cv_scheme": "stratified",
                    "folds": 3, "holdout": 0.2})
    run = training.finalize(p, "logreg")
    curve = run["metrics"]["threshold_curve"]
    assert len(curve) == 19 and 0 < run["metrics"]["best_f1_threshold"] < 1
    # lower threshold -> recall goes up
    assert curve[0]["recall"] >= curve[-1]["recall"]
    res = training.set_threshold(p, run["run_id"], 0.2)
    assert res["threshold"] == 0.2
    assert tracking.get_run(run["run_id"])["spec"]["model"]["threshold"] == 0.2
    bundle = joblib.load(run["artifact"])
    X = p.data().to_pandas().head(300)
    low = (M.predict(bundle, X)["prediction"] == "1").mean()
    bundle["spec"]["threshold"] = 0.8
    high = (M.predict(bundle, X)["prediction"] == "1").mean()
    assert low > high


def test_time_series_ops_use_only_previous_rows():
    import polars as pl

    from eddie.runtime.features import apply_steps

    df = pl.DataFrame({"t": [3, 1, 2, 1, 2, 3], "g": ["a", "a", "a", "b", "b", "b"],
                       "y": [30.0, 10, 20, 1, 2, 3]})
    out = apply_steps(df, [
        {"op": "lag", "column": "y", "order_by": "t", "group_by": "g"},
        {"op": "rolling", "column": "y", "order_by": "t", "window": 2, "group_by": "g"},
        {"op": "diff", "column": "y", "order_by": "t", "group_by": "g"},
    ])
    assert out["t"].to_list() == [3, 1, 2, 1, 2, 3]  # original order restored
    assert out["y_lag1"].to_list() == [20.0, None, 10.0, None, 1.0, 2.0]
    assert out["y_roll2_mean"].to_list() == [15.0, None, None, None, None, 1.5]  # excludes current row
    assert out["y_diff1"].to_list() == [10.0, None, 10.0, None, 1.0, 1.0]


def test_time_series_suggestions_and_training():
    from eddie.ingest import load_file

    df = load_file(DATA / "store_sales.csv")
    assert features.entity_column(df, "date") == "store"
    sug = features.suggest(df, "sales", "regression", [], time_column="date")
    ops = [s["step"]["op"] for s in sug]
    assert ops[:3] == ["lag", "rolling", "lag"] and all(s["step"].get("group_by") == "store" for s in sug[:3])
    date_step = next(s["step"] for s in sug if s["step"]["op"] == "datetime_parts")
    assert date_step["drop_original"] is False  # the time column must survive for time-ordered validation

    p = Project.create("ventas", df.filter(df["store"].is_in(["norte", "sur"])))
    p.time_column = "date"
    p.set_target("sales", "regression")
    for s in sug:
        p.add_feature_step(s["step"])  # lag/rolling of the target are allowed (past rows only)
    with pytest.raises(ValueError):
        p.add_feature_step({"op": "diff", "column": "sales", "order_by": "date"})  # uses the current target
    rec = recommend.recommend(p.data(), p.target, p.task, p.time_column)
    st = recommend.default_strategy(rec)
    assert st["cv_scheme"] == "timeseries"
    st.update({"models": ["linear", "lightgbm"], "folds": 3, "tune_iter": 2})
    p.set_strategy(st)
    lb = training.compare(p)
    assert all(r["error"] is None for r in lb)


def test_calibration(churn_project):
    import numpy as np
    from sklearn.calibration import CalibratedClassifierCV

    rng = np.random.default_rng(0)
    p_ = rng.random(4000)
    good = M.calibration_summary(rng.random(4000) < p_, p_)
    bad = M.calibration_summary(rng.random(4000) < p_, np.clip(p_ * 0.4 + 0.5, 0, 1))
    assert good["ece"] < 0.03 < bad["ece"] and good["brier"] < bad["brier"]

    st = {"engine": "native", "models": ["rf"], "metric": "roc_auc", "cv_scheme": "stratified", "folds": 3,
          "holdout": 0.25, "fix_imbalance": True, "cluster_features": 0, "tune_iter": 2, "ignore_features": []}
    churn_project.set_strategy(st)
    raw = training.finalize(churn_project, "rf", tune=False)
    churn_project.set_strategy(dict(st, calibration="sigmoid"))
    cal = training.finalize(churn_project, "rf", tune=True)
    assert isinstance(training.load_bundle(tracking.get_run(cal["run_id"]))["pipeline"].named_steps["model"],
                      CalibratedClassifierCV)
    assert cal["metrics"]["calibration"]["ece"] < raw["metrics"]["calibration"]["ece"]
    ids = [d["id"] for d in explain.diagnostics(raw["run_id"])]
    assert "uncalibrated" in ids
    assert "uncalibrated" not in [d["id"] for d in explain.diagnostics(cal["run_id"])]

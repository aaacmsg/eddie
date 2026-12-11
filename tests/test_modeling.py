import joblib
import pytest

from eddie import tracking
from eddie.agents import explain, features, recommend, training
from eddie.project import Project
from eddie.runtime import modeling as M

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

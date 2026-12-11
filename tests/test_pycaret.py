"""PyCaret engine tests: run inside the Docker image (Python 3.11)."""

import pytest

pytest.importorskip("pycaret")

from eddie.agents import explain, training  # noqa: E402
from eddie.project import Project  # noqa: E402


def test_pycaret_classification(churn):
    p = Project.create("pc-churn", churn.head(1000))
    p.set_target("churned", "classification")
    p.add_feature_step({"op": "drop", "columns": ["customer_id", "country", "cancellation_reason", "agent_notes",
                                                  "signup_date"]})
    p.set_strategy({"engine": "pycaret", "models": ["dummy", "logreg", "lightgbm"], "metric": "roc_auc",
                    "cv_scheme": "stratified", "folds": 3, "holdout": 0.2, "fix_imbalance": False, "tune_iter": 3})
    board = training.compare(p)
    assert {r["model_key"] for r in board} >= {"logreg", "lightgbm"}
    assert board[0]["cv_score"] > 0.6
    run = training.finalize(p, "lightgbm", tune=True)
    assert run["engine"] == "pycaret" and run["holdout_score"] > 0.6
    sh = explain.shap_values(run["run_id"])
    assert sh["by_column"]
    ens = training.finalize(p, "ensemble", members=["logreg", "lightgbm"])
    assert ens["holdout_score"] > 0.6


def test_pycaret_regression(houses):
    p = Project.create("pc-houses", houses)
    p.set_target("price", "regression")
    p.set_strategy({"engine": "pycaret", "models": ["ridge", "rf"], "metric": "rmse", "cv_scheme": "kfold",
                    "folds": 3, "holdout": 0.2})
    board = training.compare(p)
    run = training.finalize(p, board[0]["model_key"])
    assert run["metrics"]["holdout"]["r2"] > 0.5

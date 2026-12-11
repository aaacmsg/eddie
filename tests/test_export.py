import json
import subprocess
import sys
import zipfile

import pytest

from eddie import exporter, report
from eddie.agents import training
from eddie.project import Project


@pytest.fixture
def trained(houses):
    p = Project.create("houses", houses)
    p.set_target("price", "regression")
    p.add_feature_step({"op": "ratio", "a": "area_m2", "b": "rooms", "name": "m2_per_room"})
    p.set_strategy({"engine": "native", "models": ["ridge"], "metric": "rmse", "cv_scheme": "kfold", "folds": 3,
                    "holdout": 0.2})
    run = training.finalize(p, "ridge")
    return p, run


def test_report(trained):
    p, run = trained
    md = report.build_markdown(p, run["run_id"])
    assert "# EDDIE" in md and "m2_per_room" in md and "Bitácora" in md


def test_kedro_export_runs_and_matches(trained):
    pytest.importorskip("kedro")
    p, run = trained
    z = exporter.export_kedro(p)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    pkg = names[0].split("/")[0]
    assert any(n.endswith("conf/base/parameters.yml") for n in names)
    assert any(n.endswith(f"src/{pkg}/features.py") for n in names)
    root = z.parent / pkg
    for args in (["run"], ["run", "--pipeline", "inference"]):
        res = subprocess.run([sys.executable, "-m", "kedro", *args], cwd=root, capture_output=True, text=True,
                             timeout=600)
        assert res.returncode == 0, res.stderr[-2000:]
    metrics = json.loads((root / "data" / "08_reporting" / "metrics.json").read_text())
    assert abs(metrics["rmse"] - run["metrics"]["holdout"]["rmse"]) < 1e-6  # same code, same result
    assert (root / "data" / "07_model_output" / "predictions.csv").exists()

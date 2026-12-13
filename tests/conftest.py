import os
from pathlib import Path

import polars as pl
import pytest

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("EDDIE_HOME", str(tmp_path / "ws"))
    if not os.environ.get("EDDIE_JEV_TESTS"):
        # never call the paid Jev API from ordinary test runs, even if a key is configured
        monkeypatch.setattr("eddie.llm.decide.jev_key", lambda: None)
    yield


@pytest.fixture
def churn() -> pl.DataFrame:
    from eddie.ingest import load_file

    return load_file(DATA / "customer_churn.csv")


@pytest.fixture
def houses() -> pl.DataFrame:
    from eddie.ingest import load_file

    return load_file(DATA / "house_prices.csv")

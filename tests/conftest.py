from pathlib import Path

import polars as pl
import pytest

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("EDDIE_HOME", str(tmp_path / "ws"))
    yield


@pytest.fixture
def churn() -> pl.DataFrame:
    from eddie.ingest import load_file

    return load_file(DATA / "customer_churn.csv")


@pytest.fixture
def houses() -> pl.DataFrame:
    from eddie.ingest import load_file

    return load_file(DATA / "house_prices.csv")

"""Keep specs/ in step with the code: every tool, project field and DB column is documented."""

import dataclasses
import re
from pathlib import Path

import polars as pl

from eddie import tools, tracking
from eddie.project import Project

SPECS = Path(__file__).resolve().parents[1] / "specs"


def test_every_tool_is_in_the_api_spec():
    text = (SPECS / "api.md").read_text(encoding="utf-8")
    missing = [n for n in tools.REGISTRY if f"`{n}`" not in text]
    assert not missing, f"Run `python scripts/gen_api_spec.py`; missing in specs/api.md: {missing}"


def test_data_model_matches_project_and_sqlite():
    text = (SPECS / "data-model.md").read_text(encoding="utf-8")
    fields = [f.name for f in dataclasses.fields(Project)]
    cols = re.findall(r"^\s+(\w+) (?:INTEGER|TEXT|REAL)", tracking._SCHEMA, flags=re.M)
    missing = [n for n in fields + cols if f"`{n}`" not in text]
    assert not missing, f"Missing in specs/data-model.md: {missing}"


def test_specs_cite_existing_tests():
    tests_dir = Path(__file__).parent
    for spec in ("business-rules.md", "acceptance-criteria.md"):
        text = (SPECS / spec).read_text(encoding="utf-8")
        for file, name in re.findall(r"`(test_\w+\.py)::(test_\w+)`", text):
            src = (tests_dir / file).read_text(encoding="utf-8")
            assert f"def {name}(" in src, f"{file}::{name} cited in {spec} does not exist"


def test_raw_dataset_is_never_modified(churn):
    p = Project.create("raw-inmutable", churn)
    before = pl.read_parquet(p.raw_path)
    p.set_target("churned", "classification")
    p.add_feature_step({"op": "drop", "columns": ["customer_id"]})
    p.add_feature_step({"op": "log1p", "column": "total_charges"})
    assert "customer_id" not in p.data().columns
    assert pl.read_parquet(p.raw_path).equals(before)

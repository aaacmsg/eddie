"""Keep specs/ in step with the code: every tool, project field and DB column is documented."""

import dataclasses
import importlib.util
import re
from pathlib import Path

import polars as pl

from eddie import tools, tracking
from eddie.project import Project

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "specs"


def _generator():
    spec = importlib.util.spec_from_file_location("gen_api_spec", ROOT / "scripts" / "gen_api_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_api_spec_matches_the_tool_registry():
    gen = _generator()
    text = (SPECS / "api.md").read_text(encoding="utf-8")
    block = text.split(gen.BEGIN, 1)[1].split(gen.END, 1)[0].strip()
    assert block == gen.table(), "specs/api.md is out of date: run `python scripts/gen_api_spec.py`"
    assert all(f"`{n}`" in block for n in tools.REGISTRY)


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
        bare = re.findall(r"(?<!::)`(test_\w+)`", text)
        assert not bare, f"{spec}: cite tests as `file.py::name`: {bare}"
        cited = re.findall(r"`(test_\w+\.py)::(test_\w+)`", text)
        assert len(cited) >= 10, f"{spec}: expected test citations"
        for file, name in cited:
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

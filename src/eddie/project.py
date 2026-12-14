"""Project state: dataset + decisions that define the path from data to model."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from eddie import tracking
from eddie.config import workspace_dir
from eddie.runtime.features import apply_steps, describe_step, validate_step

TASKS = ("classification", "regression", "clustering")

_cache: dict[tuple, pl.DataFrame] = {}


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:40] or "project"


def _target_reads(step: dict) -> set[str]:
    """Columns a feature step reads at the current row (or modifies/drops).

    lag/rolling of a column only look at *previous* rows, so their `column` is not a current read.
    """
    op = step.get("op")
    cols: set[str] = set(step.get("columns") or [])
    if step.get("column") and op not in ("lag", "rolling"):
        cols.add(step["column"])
    for key in ("a", "b", "group_by", "order_by"):
        if isinstance(step.get(key), str) and step[key]:
            cols.add(step[key])
    if op == "sql_expr" and step.get("expression"):
        try:
            cols.update(pl.sql_expr(step["expression"]).meta.root_names())
        except Exception:  # invalid expressions are rejected later by apply_steps
            pass
    return cols


@dataclass
class Project:
    id: str
    name: str
    created_at: str
    source: dict = field(default_factory=dict)
    goal: str = ""
    target: str | None = None
    task: str | None = None
    positive_class: Any = None
    time_column: str | None = None
    feature_steps: list[dict] = field(default_factory=list)
    strategy: dict = field(default_factory=dict)
    run_ids: list[str] = field(default_factory=list)
    best_run_id: str | None = None
    current_step: str = "ingesta"
    analyses: list[dict] = field(default_factory=list)  # pinned analysis modules (board), each with a step
    cleaning: dict = field(default_factory=dict)  # recommendation id -> {"accepted", "option", "reason", "ts"}

    # ---------- persistence ----------
    @property
    def dir(self) -> Path:
        return workspace_dir() / "projects" / self.id

    @property
    def raw_path(self) -> Path:
        return self.dir / "data" / "raw.parquet"

    @property
    def models_dir(self) -> Path:
        d = self.dir / "models"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "project.json").write_text(
            json.dumps(asdict(self), indent=2, default=str, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def create(cls, name: str, df: pl.DataFrame, source: dict | None = None) -> "Project":
        pid = f"{_slug(name)}-{uuid.uuid4().hex[:6]}"
        p = cls(id=pid, name=name, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                source=source or {})
        p.raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(p.raw_path)
        p.save()
        tracking.log_decision(
            pid, "ingesta", "create_project",
            f"Dataset cargado: {df.height} filas × {df.width} columnas",
            {"source": source, "rows": df.height, "cols": df.width}, actor="user",
        )
        return p

    @classmethod
    def load(cls, pid: str) -> "Project":
        path = workspace_dir() / "projects" / pid / "project.json"
        if not path.exists():
            raise FileNotFoundError(f"Project '{pid}' not found")
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @staticmethod
    def list_all() -> list[dict]:
        root = workspace_dir() / "projects"
        out = []
        if root.exists():
            for f in sorted(root.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                d = json.loads(f.read_text(encoding="utf-8"))
                out.append({k: d.get(k) for k in ("id", "name", "created_at", "target", "task", "current_step")})
        return out

    # ---------- data ----------
    def raw(self) -> pl.DataFrame:
        key = ("raw", self.id, self.raw_path.stat().st_mtime)
        if key not in _cache:
            _cache[key] = pl.read_parquet(self.raw_path)
        return _cache[key]

    def data(self, mode: str = "train") -> pl.DataFrame:
        """Raw data with the feature steps applied (the modeling dataset)."""
        key = ("data", self.id, self.raw_path.stat().st_mtime, json.dumps(self.feature_steps, default=str), mode)
        if key not in _cache:
            if len(_cache) > 32:
                _cache.clear()
            _cache[key] = apply_steps(self.raw(), self.feature_steps, mode=mode)
        return _cache[key]

    def feature_columns(self) -> list[str]:
        excluded = set(self.strategy.get("ignore_features", []))
        return [c for c in self.data().columns if c != self.target and c not in excluded]

    # ---------- state changes (always logged) ----------
    def log(self, step: str, action: str, rationale: str = "", payload: dict | None = None, actor: str = "user") -> None:
        tracking.log_decision(self.id, step, action, rationale, payload, actor)

    def set_target(self, target: str | None, task: str, rationale: str = "", actor: str = "user",
                   positive_class: Any = None) -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        if task != "clustering":
            if not target:
                raise ValueError("A target column is required for supervised tasks")
            if target not in self.raw().columns:
                raise ValueError(f"Column '{target}' not in dataset")
        else:
            target = None
        self.target, self.task, self.positive_class = target, task, positive_class
        self.save()
        self.log("objetivo", "set_target", rationale, {"target": target, "task": task,
                                                       "positive_class": positive_class}, actor)

    def set_goal(self, goal: str, actor: str = "user") -> None:
        self.goal = goal
        self.save()
        self.log("objetivo", "set_goal", goal, {}, actor)

    def add_feature_step(self, step: dict, rationale: str = "", actor: str = "user") -> pl.DataFrame:
        validate_step(step)
        if self.target and self.target in _target_reads(step):
            raise ValueError("Feature steps cannot modify, drop or read the current value of the target column")
        candidate = self.feature_steps + [step]
        out = apply_steps(self.raw(), candidate)  # raises if the step is invalid on this data
        if self.target and self.target not in out.columns:
            raise ValueError("This step would remove the target column")
        self.feature_steps = candidate
        self.save()
        self.log("features", "add_feature_step", rationale or describe_step(step), {"step": step}, actor)
        return out

    # ---------- analysis board ----------
    def add_analysis(self, module: dict, actor: str = "user") -> dict:
        """Pin an analysis module ({"kind", "params", "title", "note", "step"}) to a step's board."""
        mod = {"id": uuid.uuid4().hex[:8], "step": module.get("step") or self.current_step, "kind": module["kind"],
               "params": module.get("params") or {}, "title": module.get("title") or module["kind"],
               "note": module.get("note", ""), "created_by": actor,
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.analyses.append(mod)
        self.save()
        self.log(mod["step"], "add_analysis", f"{mod['title']}" + (f": {mod['note']}" if mod["note"] else ""),
                 {"module": mod}, actor)
        return mod

    def remove_analysis(self, module_id: str, actor: str = "user") -> None:
        mod = next((m for m in self.analyses if m["id"] == module_id), None)
        if mod is None:
            raise ValueError(f"Análisis '{module_id}' no existe")
        self.analyses.remove(mod)
        self.save()
        self.log(mod["step"], "remove_analysis", mod["title"], {"module": mod}, actor)

    # ---------- cleaning decisions (validated by the user: yes / no) ----------
    def decide_cleaning(self, rec: dict, accept: bool, reason: str = "", option: int = 0,
                        actor: str = "user") -> None:
        """Record the user's yes/no on a cleaning recommendation; on yes apply its steps.
        option 0 = the recommended action, n >= 1 = alternative n."""
        steps = rec["steps"] if option == 0 else rec["alternatives"][option - 1]["steps"]
        label = rec["action_label"] if option == 0 else rec["alternatives"][option - 1]["label"]
        if accept:
            for s in steps:
                self.add_feature_step(s, f"Limpieza aceptada: {rec['title']} → {label}", actor=actor)
        self.cleaning[rec["id"]] = {"accepted": accept, "option": option, "label": label, "title": rec["title"],
                                    "reason": reason, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.save()
        self.log("eda", "cleaning_accept" if accept else "cleaning_reject",
                 f"{rec['title']} → {'SÍ' if accept else 'NO'}: {label}" + (f". Motivo: {reason}" if reason else ""),
                 {"recommendation": rec["id"], "option": option, "steps": steps, "evidence": rec.get("evidence")},
                 actor)

    def reopen_cleaning(self, rec_id: str, actor: str = "user") -> None:
        if self.cleaning.pop(rec_id, None) is not None:
            self.save()
            self.log("eda", "cleaning_reopen", f"Recomendación '{rec_id}' vuelve a estar pendiente", {}, actor)

    def remove_feature_step(self, index: int, actor: str = "user") -> None:
        step = self.feature_steps.pop(index)
        try:
            apply_steps(self.raw(), self.feature_steps)
        except Exception:
            self.feature_steps.insert(index, step)
            raise ValueError("Other steps depend on this one; remove them first")
        self.save()
        self.log("features", "remove_feature_step", describe_step(step), {"step": step}, actor)

    def set_strategy(self, strategy: dict, rationale: str = "", actor: str = "user") -> None:
        self.strategy = strategy
        self.save()
        self.log("estrategia", "set_strategy", rationale, {"strategy": strategy}, actor)

    def set_step(self, step: str) -> None:
        if step != self.current_step:
            self.current_step = step
            self.save()

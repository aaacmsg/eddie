"""Traceability agent: SQLite decision log and training-run registry."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from eddie.config import workspace_dir

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    step TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    rationale TEXT,
    payload TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    engine TEXT NOT NULL,
    task TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    primary_metric TEXT,
    cv_score REAL,
    holdout_score REAL,
    metrics TEXT,
    spec TEXT,
    artifact TEXT
);
CREATE INDEX IF NOT EXISTS ix_dec_project ON decisions(project_id);
CREATE INDEX IF NOT EXISTS ix_runs_project ON runs(project_id);
"""


def db_path() -> Path:
    return workspace_dir() / "eddie.db"


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(db_path())
    con.row_factory = sqlite3.Row
    try:
        con.executescript(_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def log_decision(
    project_id: str,
    step: str,
    action: str,
    rationale: str = "",
    payload: dict | None = None,
    actor: str = "user",
) -> int:
    """Record a decision. actor is one of: user, eddie (automatic rule), llm."""
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO decisions(project_id, ts, step, action, actor, rationale, payload)"
            " VALUES (?,?,?,?,?,?,?)",
            (project_id, _now(), step, action, actor, rationale, _dumps(payload or {})),
        )
        return int(cur.lastrowid)


def list_decisions(project_id: str, limit: int | None = None) -> list[dict]:
    q = "SELECT * FROM decisions WHERE project_id=? ORDER BY id DESC"
    if limit:
        q += f" LIMIT {int(limit)}"
    with _conn() as con:
        rows = [dict(r) for r in con.execute(q, (project_id,))]
    for r in rows:
        r["payload"] = json.loads(r["payload"] or "{}")
    return rows


def save_run(record: dict) -> None:
    cols = [
        "run_id", "project_id", "ts", "engine", "task", "model_key", "model_name",
        "primary_metric", "cv_score", "holdout_score", "metrics", "spec", "artifact",
    ]
    rec = dict(record)
    rec.setdefault("ts", _now())
    for k in ("metrics", "spec"):
        rec[k] = _dumps(rec.get(k) or {})
    with _conn() as con:
        con.execute(
            f"INSERT OR REPLACE INTO runs({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [rec.get(c) for c in cols],
        )


def list_runs(project_id: str) -> list[dict]:
    with _conn() as con:
        rows = [dict(r) for r in con.execute(
            "SELECT * FROM runs WHERE project_id=? ORDER BY ts DESC", (project_id,))]
    for r in rows:
        r["metrics"] = json.loads(r["metrics"] or "{}")
        r["spec"] = json.loads(r["spec"] or "{}")
    return rows


def get_run(run_id: str) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if not row:
        return None
    r = dict(row)
    r["metrics"] = json.loads(r["metrics"] or "{}")
    r["spec"] = json.loads(r["spec"] or "{}")
    return r

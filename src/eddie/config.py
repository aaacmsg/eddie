"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def workspace_dir() -> Path:
    """Folder where projects, models and the decision DB live."""
    p = Path(_env("EDDIE_HOME", str(Path.cwd() / "workspace"))).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


LLM_MODEL = _env("EDDIE_LLM_MODEL", "qwen2.5:3b")
OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
RANDOM_STATE = int(_env("EDDIE_RANDOM_STATE", "42"))
# Rows used for expensive statistics (normality tests, isolation forest, SHAP).
SAMPLE_ROWS = int(_env("EDDIE_SAMPLE_ROWS", "20000"))

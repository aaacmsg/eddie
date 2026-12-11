"""Ingestion agent: files (CSV / Parquet / Excel / JSON) and SQL databases into Polars."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import polars as pl

NULL_TOKENS = ["", "NA", "N/A", "n/a", "na", "null", "NULL", "None", "nan", "NaN", "?", "-"]
SUPPORTED = (".csv", ".tsv", ".txt", ".parquet", ".pq", ".xlsx", ".xls", ".json", ".ndjson")


def _clean_columns(df: pl.DataFrame) -> pl.DataFrame:
    seen: dict[str, int] = {}
    names = []
    for c in df.columns:
        n = str(c).strip() or "column"
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        else:
            seen[n] = 0
        names.append(n)
    return df.rename(dict(zip(df.columns, names))) if names != df.columns else df


def _parse_string_dates(df: pl.DataFrame) -> pl.DataFrame:
    """Convert string columns that look like ISO dates/datetimes."""
    for c, dt in df.schema.items():
        if dt != pl.String:
            continue
        sample = df[c].drop_nulls().head(200)
        if sample.len() == 0:
            continue
        if not sample.str.contains(r"^\d{4}-\d{2}-\d{2}").all():
            continue
        parsed = df[c].str.to_datetime(strict=False)
        if parsed.null_count() <= df[c].null_count():
            df = df.with_columns(parsed.alias(c))
    return df


def load_file(source: str | Path | BinaryIO | bytes, filename: str | None = None,
              sheet_name: str | None = None) -> pl.DataFrame:
    """Load a tabular file. `source` may be a path, raw bytes or a file-like object."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "data.csv")
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED)}")
    if isinstance(source, bytes):
        source = io.BytesIO(source)

    if ext in (".csv", ".tsv", ".txt"):
        sep = "\t" if ext == ".tsv" else ","
        if ext != ".tsv":
            # sniff separator from the first line
            head = source.read(4096) if hasattr(source, "read") else Path(source).read_bytes()[:4096]
            if hasattr(source, "seek"):
                source.seek(0)
            first = head.decode("utf-8", errors="ignore").splitlines()[0] if head else ""
            counts = {s: first.count(s) for s in [",", ";", "\t", "|"]}
            sep = max(counts, key=counts.get) if max(counts.values()) > 0 else ","
        df = pl.read_csv(source, separator=sep, infer_schema_length=10000, try_parse_dates=True,
                         null_values=NULL_TOKENS, encoding="utf8-lossy", ignore_errors=True,
                         truncate_ragged_lines=True)
    elif ext in (".parquet", ".pq"):
        df = pl.read_parquet(source)
    elif ext in (".xlsx", ".xls"):
        df = pl.read_excel(source, sheet_name=sheet_name) if sheet_name else pl.read_excel(source)
    else:
        try:
            df = pl.read_json(source)
        except Exception:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pl.read_ndjson(source)
    df = _clean_columns(df)
    return _parse_string_dates(df)


# ---------------------------------------------------------------- SQL
def _engine(url: str):
    from sqlalchemy import create_engine

    return create_engine(url)


def list_tables(url: str) -> list[str]:
    """List tables and views of a database given a SQLAlchemy URL."""
    from sqlalchemy import inspect

    insp = inspect(_engine(url))
    names = list(insp.get_table_names())
    try:
        names += [f"{v} (view)" for v in insp.get_view_names()]
    except Exception:
        pass
    return names


def load_sql(url: str, table: str | None = None, query: str | None = None,
             limit: int | None = None) -> pl.DataFrame:
    """Load a table or a read-only query from a database into Polars."""
    from sqlalchemy import text

    if not (table or query):
        raise ValueError("Provide a table or a query")
    if query:
        q = query.strip().rstrip(";")
        if not q.lower().startswith(("select", "with")):
            raise ValueError("Only SELECT / WITH queries are allowed")
    else:
        t = table.replace(" (view)", "")
        if not all(part.replace("_", "").isalnum() for part in t.split(".")):
            raise ValueError(f"Invalid table name '{t}'")
        q = f"SELECT * FROM {t}"
    if limit:
        q = f"SELECT * FROM ({q}) AS eddie_q LIMIT {int(limit)}"
    eng = _engine(url)
    with eng.connect() as con:
        df = pl.read_database(text(q), connection=con, infer_schema_length=10000)
    return _parse_string_dates(_clean_columns(df))


def redact_url(url: str) -> str:
    """Hide the password of a SQLAlchemy URL before logging it."""
    try:
        from sqlalchemy.engine import make_url

        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "<database>"

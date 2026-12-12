"""Shared helpers for the MCP servers: DB/doc locations from the environment, ID normalisation."""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "erp.db"
_DEFAULT_DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"


def db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or _DEFAULT_DB)


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or _DEFAULT_DOCS)


def connect() -> sqlite3.Connection:
    p = db_path()
    if not p.exists():
        raise FileNotFoundError(f"DATA_DB not found: {p}")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def rows(con: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def norm_id(raw: str | None) -> str:
    """Normalise an ID copied from a scan: trim, uppercase, drop inner spaces,
    and fix letter O read in place of zero inside digit runs (PO-2O26-0012 -> PO-2026-0012)."""
    if raw is None:
        return ""
    s = re.sub(r"\s+", "", str(raw)).upper().strip(".,;:'\"|~")
    s = re.sub(r"(?<=\d)O|O(?=\d)", "0", s)
    return s


def loose(s: str | None) -> str:
    """Comparison key for free-text identifiers such as invoice numbers."""
    return re.sub(r"[^0-9A-Z]", "", norm_id(s))

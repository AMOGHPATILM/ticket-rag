"""
Shared SQLite connection and path-resolution utilities.
"""
from contextlib import contextmanager
import os
import sqlite3
from typing import Iterator

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "tickets.db")
DEFAULT_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "tickets.csv")


class DatabaseNotFoundError(FileNotFoundError):
    """Raised when the SQLite database file does not exist or is uninitialized."""


def resolve_db_path(db_path: str | None = None) -> str:
    """Resolve database path dynamically without early-bound defaults."""
    if db_path is not None:
        return os.path.abspath(db_path)
    return os.path.abspath(os.environ.get("TICKET_RAG_DB", DEFAULT_DB_PATH))


def resolve_csv_path(csv_path: str | None = None) -> str:
    """Resolve CSV path dynamically without early-bound defaults."""
    if csv_path is not None:
        return os.path.abspath(csv_path)
    return os.path.abspath(os.environ.get("TICKET_RAG_CSV", DEFAULT_CSV_PATH))


@contextmanager
def get_connection(db_path: str | None = None, *, require_initialized: bool = True) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row_factory set and guarantee closure.

    When require_initialized=True (the default for all read/query paths),
    refuses to create a blank 0-byte database file if `db_path` is missing or
    lacks the `tickets` table.
    """
    resolved = resolve_db_path(db_path)
    if require_initialized and not os.path.exists(resolved):
        raise DatabaseNotFoundError(
            f"Database not found at '{resolved}'. Run 'python -m src.ingest' first."
        )

    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if require_initialized:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tickets'"
            ).fetchone()
            if row is None:
                raise DatabaseNotFoundError(
                    f"Database at '{resolved}' is missing required tables. "
                    "Run 'python -m src.ingest' to rebuild it."
                )
        yield conn
    finally:
        conn.close()

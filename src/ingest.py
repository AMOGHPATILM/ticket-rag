"""
Ingestion step: load raw tickets/reviews into SQLite and build an FTS5
full-text index. This is the 'vectorless' retrieval backbone -- no
embeddings, no vector DB. SQLite's FTS5 module does BM25-style ranking
internally, which is exactly what a vector index would otherwise be used for.
"""
import argparse
import csv
import hashlib
import os
import sqlite3
import tempfile

from .db import DEFAULT_CSV_PATH, DEFAULT_DB_PATH, resolve_csv_path, resolve_db_path

DB_PATH = DEFAULT_DB_PATH
CSV_PATH = DEFAULT_CSV_PATH
REQUIRED_COLUMNS = ("ticket_id", "date", "channel", "text")


def _text_hash(text: str) -> str:
    """Return SHA-256 hex digest matching semantic_retriever.compute_text_hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_reusable_embeddings(
    existing_db_path: str,
    rows: list[tuple[int, str, str, str]],
) -> list[tuple[int, str, str, int, bytes, str]]:
    """Read embeddings from an existing DB for tickets whose text is unchanged."""
    if not os.path.exists(existing_db_path):
        return []

    expected_hashes = {tid: _text_hash(text) for tid, _date, _channel, text in rows}
    reusable: list[tuple[int, str, str, int, bytes, str]] = []
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(existing_db_path)
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ticket_embeddings'"
        ).fetchone()
        if has_table is None:
            return []

        existing_rows = conn.execute(
            """
            SELECT ticket_id, model_name, text_hash, dim, embedding, updated_at
            FROM ticket_embeddings
            """
        ).fetchall()
        for tid, model_name, text_hash, dim, embedding, updated_at in existing_rows:
            if expected_hashes.get(tid) == text_hash:
                reusable.append((tid, model_name, text_hash, dim, embedding, updated_at))
    except sqlite3.Error:
        # If the old DB is unreadable/corrupt, rebuild cleanly without embeddings.
        return []
    finally:
        if conn is not None:
            conn.close()
    return reusable


def _load_csv_rows(csv_path: str) -> list[tuple[int, str, str, str]]:
    """Read and validate CSV ticket rows before modifying any database."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: '{csv_path}'")

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{csv_path}' is empty or missing a header row.")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV file '{csv_path}' is missing required columns: {', '.join(missing)}"
            )

        rows: list[tuple[int, str, str, str]] = []
        seen_ids: set[int] = set()
        for line_num, raw in enumerate(reader, start=2):
            try:
                ticket_id = int((raw.get("ticket_id") or "").strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid ticket_id on line {line_num} of '{csv_path}': {raw.get('ticket_id')!r}"
                ) from exc

            if ticket_id in seen_ids:
                raise ValueError(
                    f"Duplicate ticket_id {ticket_id} on line {line_num} of '{csv_path}'"
                )
            seen_ids.add(ticket_id)

            date = (raw.get("date") or "").strip()
            channel = (raw.get("channel") or "").strip()
            text = (raw.get("text") or "").strip()
            if not text:
                raise ValueError(f"Empty ticket text on line {line_num} (ticket_id={ticket_id})")

            rows.append((ticket_id, date, channel, text))

    if not rows:
        raise ValueError(f"CSV file '{csv_path}' contains no ticket rows.")
    return rows


def build_database(
    db_path: str | None = None,
    csv_path: str | None = None,
    *,
    preserve_embeddings: bool = True,
) -> int:
    """Validate CSV input and atomically build/replace the SQLite + FTS5 database.

    When `preserve_embeddings=True` (default), carries over existing
    `ticket_embeddings` rows whose `ticket_id` and SHA-256 `text_hash` still
    match the newly ingested tickets so re-ingestion doesn't discard valid vectors.
    """
    resolved_db = resolve_db_path(db_path)
    resolved_csv = resolve_csv_path(csv_path)

    # Validate CSV completely before creating or replacing any database file.
    rows = _load_csv_rows(resolved_csv)
    reusable_embeddings = (
        _load_reusable_embeddings(resolved_db, rows) if preserve_embeddings else []
    )

    db_dir = os.path.dirname(resolved_db)
    os.makedirs(db_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        dir=db_dir, prefix=".tickets_ingest_", suffix=".db.tmp"
    )
    os.close(fd)

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(tmp_path)
        conn.execute("PRAGMA foreign_keys = ON")
        cur = conn.cursor()

        # Base table -- normal relational storage, queryable with plain SQL.
        cur.execute("""
            CREATE TABLE tickets (
                ticket_id INTEGER PRIMARY KEY,
                date TEXT,
                channel TEXT,
                text TEXT
            )
        """)

        # FTS5 virtual table -- this IS the retrieval index. Content is mirrored
        # from `tickets` via the `content` option so we don't store text twice.
        cur.execute("""
            CREATE VIRTUAL TABLE tickets_fts USING fts5(
                text,
                content='tickets',
                content_rowid='ticket_id',
                tokenize='porter'
            )
        """)

        cur.executemany(
            "INSERT INTO tickets (ticket_id, date, channel, text) VALUES (?, ?, ?, ?)",
            rows,
        )
        cur.executemany(
            "INSERT INTO tickets_fts (rowid, text) VALUES (?, ?)",
            [(r[0], r[3]) for r in rows],
        )

        if reusable_embeddings:
            cur.execute("""
                CREATE TABLE ticket_embeddings (
                    ticket_id   INTEGER NOT NULL,
                    model_name  TEXT    NOT NULL,
                    text_hash   TEXT    NOT NULL,
                    dim         INTEGER NOT NULL,
                    embedding   BLOB    NOT NULL,
                    updated_at  TEXT    NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (ticket_id, model_name),
                    FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE CASCADE
                )
            """)
            cur.execute("""
                CREATE INDEX idx_ticket_embeddings_model
                ON ticket_embeddings (model_name)
            """)
            cur.executemany(
                """
                INSERT INTO ticket_embeddings (ticket_id, model_name, text_hash, dim, embedding, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                reusable_embeddings,
            )

        conn.commit()
        conn.close()
        conn = None

        os.replace(tmp_path, resolved_db)
    except Exception:
        if conn is not None:
            conn.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    extra = f" (preserved {len(reusable_embeddings)} embeddings)" if reusable_embeddings else ""
    print(f"Ingested {len(rows)} tickets into {resolved_db}{extra}")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest support tickets/reviews CSV into SQLite + FTS5."
    )
    parser.add_argument("--csv", default=None, help="Path to input CSV file")
    parser.add_argument("--db", default=None, help="Path to output SQLite DB file")
    args = parser.parse_args(argv)
    build_database(db_path=args.db, csv_path=args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

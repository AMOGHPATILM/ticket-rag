"""
Semantic retrieval layer using sentence-transformers embeddings stored in SQLite.

Phase 2A design:
- Keeps `tickets` and `tickets_fts` untouched in a separate `ticket_embeddings` table.
- Lazy-loads `numpy` and `sentence-transformers` so BM25 paths incur zero ML overhead.
- Stores L2-normalized float32 embeddings with SHA-256 `text_hash` for incremental sync.
"""
import argparse
import hashlib
import os
import sys
from typing import Any, Callable

from .db import get_connection

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

_MODEL_CACHE: dict[str, Any] = {}


class MissingDependencyError(RuntimeError):
    """Raised when optional semantic search packages are not installed."""


class SemanticModelError(RuntimeError):
    """Raised when the embedding model fails to load or encode."""


class EmbeddingsNotFoundError(RuntimeError):
    """Raised when semantic search is requested before embeddings are built."""


def _get_numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:
        raise MissingDependencyError(
            "NumPy is required for semantic search. "
            "Install optional dependencies with: pip install -e \".[semantic]\""
        ) from exc


def _get_model(model_name: str):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    # Avoid unnecessary TensorFlow probing in environments where both torch & tf exist.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise MissingDependencyError(
            "sentence-transformers is required for semantic search. "
            "Install optional dependencies with: pip install -e \".[semantic]\""
        ) from exc

    try:
        model = SentenceTransformer(model_name)
    except Exception as exc:
        raise SemanticModelError(
            f"Failed to load embedding model '{model_name}'. "
            "Ensure internet access for first-time download or verify local model cache."
        ) from exc

    _MODEL_CACHE[model_name] = model
    return model


def compute_text_hash(text: str) -> str:
    """Return SHA-256 hex digest of ticket text for change detection."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _encode_texts(
    texts: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    embed_fn: Callable[[list[str]], Any] | None = None,
):
    """Encode texts into L2-normalized float32 NumPy vectors of shape (N, dim)."""
    np = _get_numpy()
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    if embed_fn is not None:
        raw = embed_fn(texts)
    else:
        model = _get_model(model_name)
        raw = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1 and len(texts) == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] <= 0:
        raise ValueError(
            f"Invalid embedding shape {arr.shape} for {len(texts)} input texts."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Generated embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("Generated embeddings contain a zero-norm vector.")

    return (arr / norms).astype(np.float32, copy=False)


def _serialize_embedding(vec, np) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _deserialize_embedding(blob: bytes, expected_dim: int, np):
    """Deserialize and validate a float32 embedding BLOB; return None if invalid."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or expected_dim <= 0:
        return None
    if len(blob) != expected_dim * 4:
        return None
    vec = np.frombuffer(blob, dtype=np.float32)
    if vec.shape != (expected_dim,) or not np.isfinite(vec).all():
        return None
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        return None
    return (vec / norm).astype(np.float32, copy=False)


def ensure_embeddings_table(conn) -> None:
    """Create the ticket_embeddings table and index if absent."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ticket_embeddings (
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
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ticket_embeddings_model
        ON ticket_embeddings (model_name)
    """)


def sync_embeddings(
    db_path: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    embed_fn: Callable[[list[str]], Any] | None = None,
    batch_size: int = 64,
) -> dict[str, int]:
    """Incrementally build or refresh embeddings in `ticket_embeddings`.

    Reuses valid embeddings whose `text_hash` matches, regenerates missing,
    modified, or corrupt/invalid-dimension rows, and prunes orphaned ticket IDs.
    """
    np = _get_numpy()

    with get_connection(db_path) as conn:
        ensure_embeddings_table(conn)

        tickets = conn.execute(
            "SELECT ticket_id, text FROM tickets ORDER BY ticket_id"
        ).fetchall()
        existing_rows = conn.execute(
            """
            SELECT ticket_id, text_hash, dim, embedding
            FROM ticket_embeddings
            WHERE model_name = ?
            """,
            (model_name,),
        ).fetchall()

        ticket_ids = {row["ticket_id"] for row in tickets}
        existing_by_id = {row["ticket_id"]: row for row in existing_rows}
        orphan_ids = [tid for tid in existing_by_id if tid not in ticket_ids]

        valid_dims: dict[int, int] = {}
        for tid, row in existing_by_id.items():
            if tid not in ticket_ids:
                continue
            vec = _deserialize_embedding(row["embedding"], row["dim"], np)
            if vec is not None:
                valid_dims[tid] = int(row["dim"])

        # Determine canonical embedding dimension if valid embeddings already exist.
        canonical_dim: int | None = None
        if valid_dims:
            counts: dict[int, int] = {}
            for dim_val in valid_dims.values():
                counts[dim_val] = counts.get(dim_val, 0) + 1
            canonical_dim = max(counts, key=lambda d: (counts[d], d))

        to_encode: list[tuple[int, str, str]] = []
        for row in tickets:
            tid = row["ticket_id"]
            text = row["text"]
            text_hash = compute_text_hash(text)
            existing = existing_by_id.get(tid)

            is_valid_reuse = (
                existing is not None
                and existing["text_hash"] == text_hash
                and tid in valid_dims
                and (canonical_dim is None or valid_dims[tid] == canonical_dim)
            )
            if not is_valid_reuse:
                to_encode.append((tid, text, text_hash))

        encoded_rows: list[tuple[int, str, str, int, bytes]] = []
        actual_dim: int | None = canonical_dim
        if to_encode:
            step = max(1, batch_size)
            for start in range(0, len(to_encode), step):
                chunk = to_encode[start : start + step]
                vectors = _encode_texts(
                    [item[1] for item in chunk],
                    model_name=model_name,
                    embed_fn=embed_fn,
                )
                actual_dim = int(vectors.shape[1])
                for (tid, _text, text_hash), vec in zip(chunk, vectors):
                    encoded_rows.append(
                        (tid, model_name, text_hash, actual_dim, _serialize_embedding(vec, np))
                    )

            # If existing rows had a different dimension than the active model, re-encode them too.
            if canonical_dim is not None and actual_dim is not None and actual_dim != canonical_dim:
                already_queued = {tid for tid, _, _ in to_encode}
                mismatched = [
                    (row["ticket_id"], row["text"], compute_text_hash(row["text"]))
                    for row in tickets
                    if row["ticket_id"] not in already_queued
                    and valid_dims.get(row["ticket_id"]) != actual_dim
                ]
                for start in range(0, len(mismatched), step):
                    chunk = mismatched[start : start + step]
                    vectors = _encode_texts(
                        [item[1] for item in chunk],
                        model_name=model_name,
                        embed_fn=embed_fn,
                    )
                    for (tid, _text, text_hash), vec in zip(chunk, vectors):
                        encoded_rows.append(
                            (tid, model_name, text_hash, int(vectors.shape[1]), _serialize_embedding(vec, np))
                        )

        # Atomic transaction for pruning orphans and upserting updated embeddings.
        with conn:
            if orphan_ids:
                conn.executemany(
                    "DELETE FROM ticket_embeddings WHERE ticket_id = ? AND model_name = ?",
                    [(tid, model_name) for tid in orphan_ids],
                )
            if encoded_rows:
                conn.executemany(
                    """
                    INSERT INTO ticket_embeddings (ticket_id, model_name, text_hash, dim, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(ticket_id, model_name) DO UPDATE SET
                        text_hash  = excluded.text_hash,
                        dim        = excluded.dim,
                        embedding  = excluded.embedding,
                        updated_at = datetime('now')
                    """,
                    encoded_rows,
                )

    return {
        "total_tickets": len(tickets),
        "encoded": len(encoded_rows),
        "reused": len(tickets) - len(encoded_rows),
        "removed": len(orphan_ids),
    }


def semantic_search(
    query: str,
    top_k: int = 5,
    db_path: str | None = None,
    channel: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    embed_fn: Callable[[list[str]], Any] | None = None,
    *,
    since: str | None = None,
    until: str | None = None,
    sentiment: str | None = None,
) -> list[dict]:
    """Rank tickets by cosine similarity between query and persisted embeddings."""
    if top_k <= 0 or not query or not query.strip():
        return []

    norm_sentiment: str | None = None
    if sentiment is not None:
        norm_sentiment = sentiment.strip().lower()
        if norm_sentiment not in {"positive", "negative", "neutral"}:
            raise ValueError(
                f"Invalid sentiment {sentiment!r}. Expected one of: negative, neutral, positive."
            )

    np = _get_numpy()

    with get_connection(db_path) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ticket_embeddings'"
        ).fetchone()
        if has_table is None:
            raise EmbeddingsNotFoundError(
                "Embeddings table not found. Run 'python -m src.semantic_retriever --build' first."
            )

        total_for_model = conn.execute(
            "SELECT COUNT(*) FROM ticket_embeddings WHERE model_name = ?",
            (model_name,),
        ).fetchone()[0]
        if total_for_model == 0:
            raise EmbeddingsNotFoundError(
                f"No embeddings found for model '{model_name}'. "
                "Run 'python -m src.semantic_retriever --build' first."
            )

        sql = """
            SELECT t.ticket_id, t.date, t.channel, t.text,
                   e.dim, e.embedding
            FROM ticket_embeddings e
            JOIN tickets t ON t.ticket_id = e.ticket_id
            WHERE e.model_name = ?
        """
        params: list[object] = [model_name]
        if channel:
            sql += " AND t.channel = ?"
            params.append(channel)
        if since:
            sql += " AND t.date >= ?"
            params.append(since)
        if until:
            sql += " AND t.date <= ?"
            params.append(until)
        sql += " ORDER BY t.ticket_id"

        rows = conn.execute(sql, params).fetchall()

    if norm_sentiment is not None and rows:
        from .theme_grouper import classify_sentiment

        rows = [r for r in rows if classify_sentiment(r["text"]) == norm_sentiment]

    if not rows:
        return []

    query_vec = _encode_texts([query], model_name=model_name, embed_fn=embed_fn)[0]
    query_dim = int(query_vec.shape[0])

    valid_rows: list[dict] = []
    vectors: list[Any] = []
    for row in rows:
        if row["dim"] != query_dim:
            continue
        vec = _deserialize_embedding(row["embedding"], row["dim"], np)
        if vec is None:
            continue
        valid_rows.append(
            {
                "ticket_id": row["ticket_id"],
                "date": row["date"],
                "channel": row["channel"],
                "text": row["text"],
            }
        )
        vectors.append(vec)

    if not valid_rows:
        return []

    matrix = np.vstack(vectors)
    scores = matrix @ query_vec

    ranked = sorted(
        zip(scores.tolist(), valid_rows),
        key=lambda item: (-float(item[0]), item[1]["ticket_id"]),
    )

    results: list[dict] = []
    for score, item in ranked[:top_k]:
        results.append({**item, "score": float(score)})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.semantic_retriever",
        description="Build or query persistent semantic embeddings for tickets.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build or incrementally sync ticket embeddings in SQLite.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Run a semantic similarity search query.",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite DB file")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"SentenceTransformer model name (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--channel", default=None, help="Filter by channel")
    parser.add_argument("--top-k", type=int, default=5, help="Max results to return")
    args = parser.parse_args(argv)

    if not args.build and args.query is None:
        parser.error("Specify --build and/or --query.")

    try:
        if args.build:
            stats = sync_embeddings(db_path=args.db, model_name=args.model)
            print(
                f"Embeddings synced for '{args.model}': "
                f"encoded={stats['encoded']}, reused={stats['reused']}, "
                f"removed={stats['removed']}, total={stats['total_tickets']}"
            )
        if args.query is not None:
            results = semantic_search(
                query=args.query,
                top_k=args.top_k,
                db_path=args.db,
                channel=args.channel,
                model_name=args.model,
            )
            if not results:
                print("No relevant tickets found.")
            else:
                for r in results:
                    print(
                        f"[cos {r['score']:.4f}] #{r['ticket_id']} "
                        f"({r['channel']}): {r['text']}"
                    )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

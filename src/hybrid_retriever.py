"""
Hybrid retrieval layer combining BM25 (SQLite FTS5) and semantic search
(sentence-transformers) via Reciprocal Rank Fusion (RRF).

RRF formula:
    RRF(d) = sum(1 / (k + rank(d)))

where `k` defaults to 60 and `rank(d)` is the 1-based position of document `d`
in each independent ranked list. Documents appearing in only one list receive
a single term; documents appearing in both lists accumulate both terms.
"""
from typing import Any, Callable

from .retriever import search
from .semantic_retriever import DEFAULT_MODEL_NAME, semantic_search

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    semantic_results: list[dict],
    k: int = DEFAULT_RRF_K,
    top_k: int = 5,
    *,
    bm25_weight: float = 1.0,
    semantic_weight: float = 1.0,
    tie_break: str = "semantic",
) -> list[dict]:
    """Merge independent BM25 and semantic ranked lists using (weighted) RRF.

    Deduplicates repeated ticket_ids within each input list (keeping the best
    rank) and returns deterministic top_k records containing:
    ticket_id, date, channel, text, bm25_rank, semantic_rank, rrf_score.
    """
    if k < 0:
        raise ValueError("RRF parameter 'k' must be non-negative.")
    if bm25_weight < 0 or semantic_weight < 0:
        raise ValueError("RRF weights must be non-negative.")
    if tie_break not in ("semantic", "bm25"):
        raise ValueError("tie_break must be 'semantic' or 'bm25'.")
    if top_k <= 0:
        return []

    fused: dict[int, dict[str, Any]] = {}

    seen_bm25: set[int] = set()
    bm25_pos = 0
    for row in bm25_results:
        tid = int(row["ticket_id"])
        if tid in seen_bm25:
            continue
        seen_bm25.add(tid)
        bm25_pos += 1
        entry = fused.setdefault(
            tid,
            {
                "ticket_id": tid,
                "date": row["date"],
                "channel": row["channel"],
                "text": row["text"],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_rank"] = bm25_pos
        entry["rrf_score"] += bm25_weight / (k + bm25_pos)

    seen_semantic: set[int] = set()
    sem_pos = 0
    for row in semantic_results:
        tid = int(row["ticket_id"])
        if tid in seen_semantic:
            continue
        seen_semantic.add(tid)
        sem_pos += 1
        entry = fused.setdefault(
            tid,
            {
                "ticket_id": tid,
                "date": row["date"],
                "channel": row["channel"],
                "text": row["text"],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["semantic_rank"] = sem_pos
        entry["rrf_score"] += semantic_weight / (k + sem_pos)

    def _sort_key(item: dict[str, Any]) -> tuple[float, int, int, int]:
        ranks = [r for r in (item["bm25_rank"], item["semantic_rank"]) if r is not None]
        best_rank = min(ranks) if ranks else sys_maxint()
        if tie_break == "bm25":
            secondary = 1 if (item["bm25_rank"] is None and item["semantic_rank"] is not None) else 0
        else:
            # On exact RRF ties between single-list matches, prefer semantic-only over BM25-only.
            secondary = 1 if (item["semantic_rank"] is None and item["bm25_rank"] is not None) else 0
        return (-round(float(item["rrf_score"]), 12), best_rank, secondary, int(item["ticket_id"]))

    ranked = sorted(fused.values(), key=_sort_key)
    return ranked[:top_k]


def sys_maxint() -> int:
    return 10**9


def hybrid_search(
    query: str,
    top_k: int = 5,
    db_path: str | None = None,
    channel: str | None = None,
    k: int = DEFAULT_RRF_K,
    candidate_k: int | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    embed_fn: Callable[[list[str]], Any] | None = None,
    *,
    since: str | None = None,
    until: str | None = None,
    sentiment: str | None = None,
    bm25_mode: str = "or",
    bm25_weight: float = 1.0,
    semantic_weight: float = 1.0,
    tie_break: str = "semantic",
) -> list[dict]:
    """Retrieve candidates independently from BM25 and semantic search, then fuse with RRF."""
    if k < 0:
        raise ValueError("RRF parameter 'k' must be non-negative.")
    if top_k <= 0 or not query or not query.strip():
        return []

    fetch_k = candidate_k if candidate_k is not None else max(top_k * 3, 20)

    bm25_results = search(
        query,
        top_k=fetch_k,
        db_path=db_path,
        channel=channel,
        since=since,
        until=until,
        sentiment=sentiment,
        query_mode=bm25_mode,
    )
    semantic_results = semantic_search(
        query,
        top_k=fetch_k,
        db_path=db_path,
        channel=channel,
        model_name=model_name,
        embed_fn=embed_fn,
        since=since,
        until=until,
        sentiment=sentiment,
    )

    return reciprocal_rank_fusion(
        bm25_results=bm25_results,
        semantic_results=semantic_results,
        k=k,
        top_k=top_k,
        bm25_weight=bm25_weight,
        semantic_weight=semantic_weight,
        tie_break=tie_break,
    )

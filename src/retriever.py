"""
Retrieval layer -- pure SQL, no vector embeddings.

SQLite's FTS5 module exposes a bm25() ranking function directly in SQL,
so 'semantic-ish' retrieval can be done with a plain query instead of an
embedding model + vector index. This trades some recall on paraphrased
queries for: zero embedding cost, full interpretability (you can see
exactly which keywords matched), and no external vector DB dependency.
"""
import re

from .db import DEFAULT_DB_PATH, get_connection
from .text_utils import STOPWORDS, extract_alnum_terms
from .theme_grouper import classify_sentiment

DB_PATH = DEFAULT_DB_PATH
VALID_SENTIMENTS = frozenset({"positive", "negative", "neutral"})
VALID_QUERY_MODES = frozenset({"or", "and_fallback"})
_CODE_OR_TERM_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z0-9]+")


def _extract_query_terms(query: str) -> list[str]:
    if not query or not query.strip():
        return []
    raw_terms = _CODE_OR_TERM_RE.findall(query)
    if not raw_terms:
        return []
    # Only keep hyphenated tokens that look like identifiers (contain at least one digit);
    # split plain hyphenated prose (e.g. "well-built") via extract_alnum_terms.
    tokens: list[str] = []
    for term in raw_terms:
        if "-" in term:
            if any(ch.isdigit() for ch in term):
                tokens.append(term)
            else:
                tokens.extend(extract_alnum_terms(term))
        else:
            tokens.append(term)
    meaningful = [t for t in tokens if t.lower() not in STOPWORDS]
    return meaningful if meaningful else tokens


def _to_or_query(query: str) -> str:
    """Convert natural-language query into a safe OR-joined FTS5 MATCH string.

    FTS5's default MATCH syntax ANDs space-separated terms and treats
    punctuation specially. Extracting plain alphanumeric tokens avoids FTS5
    syntax errors, dropping common stopwords reduces irrelevant OR matches,
    and returning "" on empty/punctuation-only input lets callers skip querying.
    """
    selected = _extract_query_terms(query)
    if not selected:
        return ""
    return " OR ".join(f'"{t}"' for t in selected)


def _to_and_query(query: str) -> str:
    """Convert natural-language query into a safe AND-joined FTS5 MATCH string."""
    selected = _extract_query_terms(query)
    if not selected:
        return ""
    return " AND ".join(f'"{t}"' for t in selected)


def _validate_sentiment(sentiment: str | None) -> str | None:
    if sentiment is None:
        return None
    normalized = sentiment.strip().lower()
    if normalized not in VALID_SENTIMENTS:
        raise ValueError(
            f"Invalid sentiment {sentiment!r}. Expected one of: {', '.join(sorted(VALID_SENTIMENTS))}."
        )
    return normalized


def _run_fts_query(
    conn,
    fts_query: str,
    limit: int | None,
    channel: str | None,
    since: str | None,
    until: str | None,
) -> list[dict]:
    sql = """
        SELECT t.ticket_id, t.date, t.channel, t.text,
               bm25(tickets_fts) AS score
        FROM tickets_fts
        JOIN tickets t ON t.ticket_id = tickets_fts.rowid
        WHERE tickets_fts MATCH ?
    """
    params: list[object] = [fts_query]

    if channel:
        sql += " AND t.channel = ?"
        params.append(channel)
    if since:
        sql += " AND t.date >= ?"
        params.append(since)
    if until:
        sql += " AND t.date <= ?"
        params.append(until)

    # bm25(tickets_fts) is negative / lower = more relevant, so sort ascending.
    sql += " ORDER BY score, t.ticket_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def search(
    query: str,
    top_k: int = 5,
    db_path: str | None = None,
    channel: str | None = None,
    *,
    since: str | None = None,
    until: str | None = None,
    sentiment: str | None = None,
    query_mode: str = "or",
) -> list[dict]:
    """Return up to `top_k` tickets ranked by BM25 relevance to `query`.

    Optional filters:
      - ``channel``: exact channel match (e.g. ``"review"``, ``"support_ticket"``)
      - ``since`` / ``until``: inclusive ISO date bounds (``YYYY-MM-DD``)
      - ``sentiment``: post-filter via rule classifier (``"positive"``, ``"negative"``, ``"neutral"``)
      - ``query_mode``: ``"or"`` (default) or ``"and_fallback"`` (strict AND first,
        backfilling remaining slots from OR matches ranked by BM25)
    """
    if top_k <= 0:
        return []
    if query_mode not in VALID_QUERY_MODES:
        raise ValueError(
            f"Invalid query_mode {query_mode!r}. Expected one of: {', '.join(sorted(VALID_QUERY_MODES))}."
        )
    norm_sentiment = _validate_sentiment(sentiment)

    or_query = _to_or_query(query)
    if not or_query:
        return []

    sql_limit = None if norm_sentiment is not None else top_k

    with get_connection(db_path) as conn:
        if query_mode == "and_fallback":
            and_query = _to_and_query(query)
            and_rows = _run_fts_query(conn, and_query, sql_limit, channel, since, until)
            if norm_sentiment is not None:
                and_rows = [
                    r for r in and_rows if classify_sentiment(r["text"]) == norm_sentiment
                ]
            if len(and_rows) >= top_k:
                return and_rows[:top_k]

            seen_ids = {r["ticket_id"] for r in and_rows}
            or_limit = None if norm_sentiment is not None else (top_k + len(seen_ids))
            or_rows = _run_fts_query(conn, or_query, or_limit, channel, since, until)
            for row in or_rows:
                if row["ticket_id"] in seen_ids:
                    continue
                if norm_sentiment is not None and classify_sentiment(row["text"]) != norm_sentiment:
                    continue
                and_rows.append(row)
                seen_ids.add(row["ticket_id"])
                if len(and_rows) >= top_k:
                    break
            return and_rows[:top_k]

        rows = _run_fts_query(conn, or_query, sql_limit, channel, since, until)
        if norm_sentiment is not None:
            rows = [r for r in rows if classify_sentiment(r["text"]) == norm_sentiment]
        return rows[:top_k]


if __name__ == "__main__":
    for r in search("refund charged twice", top_k=5):
        print(f"[{r['score']:.3f}] #{r['ticket_id']} ({r['channel']}): {r['text'][:80]}")

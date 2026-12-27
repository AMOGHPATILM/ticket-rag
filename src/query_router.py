"""
Lightweight deterministic query-constraint parser (stdlib only).

Extracts explicit structured filters (channel, sentiment, date bounds) from
natural-language queries so retrieval can apply hard MUST constraints before
ranking -- preventing e.g. positive praise tickets from ranking above negative
complaints on queries like "negative reviews about overheating".
"""
import re
from typing import Any

_DATE_AFTER_RE = re.compile(
    r"\b(?:after|since|from)\s+(\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_DATE_BEFORE_RE = re.compile(
    r"\b(?:before|until|through|by)\s+(\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_DATE_BETWEEN_RE = re.compile(
    r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)

_CHANNEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("support_ticket", re.compile(r"\b(?:support\s+tickets?|tickets?)\b", re.IGNORECASE)),
    ("review", re.compile(r"\breviews?\b", re.IGNORECASE)),
]

_SENTIMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("negative", re.compile(r"\b(?:negative|complaints?|complaining|unhappy|angry|frustrated)\b", re.IGNORECASE)),
    ("positive", re.compile(r"\b(?:positive|praise|happy|satisfied)\b", re.IGNORECASE)),
    ("neutral", re.compile(r"\bneutral\b", re.IGNORECASE)),
]

# Strip connector phrasing left over when constraint words are removed.
_FILLER_CLEANUP_RE = re.compile(
    r"\b(?:about|regarding|for|show|find|list|me|all|the|in|on|from)\b",
    re.IGNORECASE,
)


def parse_constraints(query: str) -> dict[str, Any]:
    """Parse explicit MUST filters from a natural-language query string.

    Returns a dictionary containing:
      - ``query``: cleaned search query (falls back to original if stripping empties it)
      - ``original_query``: unmodified input string
      - ``channel``: ``"review"`` | ``"support_ticket"`` | ``None``
      - ``sentiment``: ``"negative"`` | ``"positive"`` | ``"neutral"`` | ``None``
      - ``since``: ISO date ``YYYY-MM-DD`` | ``None``
      - ``until``: ISO date ``YYYY-MM-DD`` | ``None``
      - ``extracted``: dict of only the constraints that were actually detected
    """
    original = (query or "").strip()
    remaining = original
    channel: str | None = None
    sentiment: str | None = None
    since: str | None = None
    until: str | None = None

    between = _DATE_BETWEEN_RE.search(remaining)
    if between:
        since, until = between.group(1), between.group(2)
        remaining = _DATE_BETWEEN_RE.sub(" ", remaining)
    else:
        after = _DATE_AFTER_RE.search(remaining)
        if after:
            since = after.group(1)
            remaining = _DATE_AFTER_RE.sub(" ", remaining)
        before = _DATE_BEFORE_RE.search(remaining)
        if before:
            until = before.group(1)
            remaining = _DATE_BEFORE_RE.sub(" ", remaining)

    for value, pattern in _CHANNEL_PATTERNS:
        if pattern.search(remaining):
            channel = value
            remaining = pattern.sub(" ", remaining)
            break

    for value, pattern in _SENTIMENT_PATTERNS:
        if pattern.search(remaining):
            sentiment = value
            remaining = pattern.sub(" ", remaining)
            break

    cleaned = remaining
    if channel or sentiment or since or until:
        cleaned = _FILLER_CLEANUP_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:!?-")
    if not cleaned:
        cleaned = original

    extracted: dict[str, str] = {}
    if channel:
        extracted["channel"] = channel
    if sentiment:
        extracted["sentiment"] = sentiment
    if since:
        extracted["since"] = since
    if until:
        extracted["until"] = until

    return {
        "query": cleaned,
        "original_query": original,
        "channel": channel,
        "sentiment": sentiment,
        "since": since,
        "until": until,
        "extracted": extracted,
    }


# Map broad single-topic query phrases to their canonical theme bucket.
_TOPIC_ALIASES: dict[str, str] = {
    "billing": "billing",
    "bill": "billing",
    "refund": "billing",
    "refunds": "billing",
    "delivery": "delivery",
    "shipping": "delivery",
    "defect": "product_defect",
    "defects": "product_defect",
    "defective": "product_defect",
    "product defect": "product_defect",
    "wrong item": "wrong_item",
    "wrong product": "wrong_item",
    "support": "support",
}


_EXPAND_STOPWORDS = frozenset({
    "not", "the", "and", "for", "does", "customer", "team", "item",
    "product", "label", "match", "description", "double", "missing",
})


def expand_topic_query(query: str) -> tuple[str, str | None]:
    """Expand a broad single-topic query using theme_grouper.THEMES synonyms.

    Only triggers when the normalized query matches a known topic alias (so
    exact SKU/ERR/ORD/INV needles and multi-detail queries are never diluted).
    Returns ``(expanded_query, matched_theme_or_None)``.
    """
    from .theme_grouper import THEMES

    norm = re.sub(r"\s+", " ", (query or "").strip().lower())
    theme = _TOPIC_ALIASES.get(norm)
    if theme is None:
        return query, None
    keywords = THEMES.get(theme, [])
    if not keywords:
        return query, None
    # Keep distinctive single-word alphanumeric terms so FTS5 OR matching stays focused.
    terms: list[str] = []
    seen: set[str] = set()
    for kw in keywords:
        for tok in re.findall(r"[A-Za-z0-9]+", kw.lower()):
            if len(tok) >= 3 and tok not in seen and tok not in _EXPAND_STOPWORDS:
                seen.add(tok)
                terms.append(tok)
    return (" ".join(terms), theme) if terms else (query, None)


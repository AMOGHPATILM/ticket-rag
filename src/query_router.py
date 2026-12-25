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

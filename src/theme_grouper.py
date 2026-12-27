"""
Theme and sentiment grouping -- deliberately rule-based rather than an LLM call.

Why: themes here are a small, stable set (billing, delivery, product defect,
wrong item, support). A word-boundary rule classifier is transparent (you can
show a PM exactly why a ticket landed in a bucket), free to run, and separates
topic categorization from sentiment so positive feedback never pollutes negative
complaint summaries.
"""
import re

from .db import DEFAULT_DB_PATH, get_connection

DB_PATH = DEFAULT_DB_PATH

THEMES: dict[str, list[str]] = {
    "billing": [
        "charged", "charge", "charges", "invoice", "invoices", "refund",
        "refunded", "refunds", "billed", "billing", "subscription",
        "subscriptions", "fee", "fees", "double bill", "double billed",
        "currency", "bank",
    ],
    "delivery": [
        "delivery", "delivered", "shipped", "shipping", "tracking", "package",
        "packages", "courier", "arrive", "arrived", "delayed", "delay",
        "customs", "shipment", "shipping label", "stuck in 'processing'",
    ],
    "product_defect": [
        "defective", "defect", "defects", "stopped working", "broken",
        "cracked", "loose", "overheats", "overheating", "doesn't power on",
        "faulty", "damaged", "failed", "missing a pin", "missing pin",
        "doesn't fit",
    ],
    "wrong_item": [
        "doesn't match the description", "does not match the description",
        "different model", "wrong item", "wrong product", "not as described",
    ],
    "support": [
        "customer support", "support team", "support",
    ],
}

POSITIVE_KEYWORDS: list[str] = [
    "great", "excellent", "happy", "responsive", "resolved", "promptly",
    "solid build", "fast shipping", "no issues", "no hassle",
    "works exactly as described", "arrived a day early",
]

NEGATIVE_KEYWORDS: list[str] = [
    "frustrating", "disappointed", "stopped working", "broken", "cracked",
    "loose", "overheats", "overheating", "faulty", "damaged", "failed",
    "thermal shutdown", "missing a pin", "missing pin", "doesn't fit",
    "doesn't click", "doesn't power on", "doesn't match", "different model",
    "instead of", "never received", "wrong building", "stuck in 'processing'",
    "delayed", "held in customs", "late fee", "overdraft", "unexpected",
    "extra charge", "extra bank fees", "double billed", "billed twice",
    "charged twice", "cancelled", "hasn't shown up", "never signed up",
    "never updated", "zero reply", "soaked", "defective", "refund", "refunded",
    "no clear update", "no tracking update", "not as described",
]


def _compile_patterns(keywords: list[str]) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for kw in keywords:
        escaped = re.escape(kw)
        prefix = r"\b" if kw[0].isalnum() else ""
        suffix = r"\b" if kw[-1].isalnum() else ""
        patterns.append(re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE))
    return patterns


_THEME_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    theme: _compile_patterns(keywords) for theme, keywords in THEMES.items()
}
_POSITIVE_PATTERNS = _compile_patterns(POSITIVE_KEYWORDS)
_NEGATIVE_PATTERNS = _compile_patterns(NEGATIVE_KEYWORDS)

# Phrases indicating a previously defective/broken issue was resolved positively.
_RESOLUTION_PRAISE_RE = re.compile(
    r"\b(great|excellent|happy|responsive|resolved|no hassle|quickly)\b",
    re.IGNORECASE,
)


def classify(text: str) -> list[str]:
    """Return every topic theme whose word-boundary patterns match `text`."""
    matched = [
        theme
        for theme, patterns in _THEME_PATTERNS.items()
        if any(p.search(text) for p in patterns)
    ]
    return matched or ["uncategorized"]


def classify_sentiment(text: str) -> str:
    """Classify ticket sentiment as 'positive', 'negative', or 'neutral'."""
    pos_hits = sum(1 for p in _POSITIVE_PATTERNS if p.search(text))
    neg_hits = sum(1 for p in _NEGATIVE_PATTERNS if p.search(text))

    if pos_hits > 0 and neg_hits == 0:
        return "positive"
    if pos_hits > 0 and neg_hits > 0:
        # Praise about fast resolution/replacement (e.g. "Great support team,
        # they replaced my defective unit with no hassle") is positive feedback.
        if _RESOLUTION_PRAISE_RE.search(text) and pos_hits >= neg_hits:
            return "positive"
        return "negative"
    if neg_hits > 0:
        return "negative"
    return "neutral"


def tag_all_tickets(
    db_path: str | None = None,
    sentiment: str | None = None,
    channel: str | None = None,
) -> list[dict]:
    """Load tickets from SQLite and attach topic themes and sentiment."""
    sql = "SELECT ticket_id, date, channel, text FROM tickets"
    params: list[object] = []
    if channel:
        sql += " WHERE channel = ?"
        params.append(channel)
    sql += " ORDER BY ticket_id"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    tagged: list[dict] = []
    for row in rows:
        item_sentiment = classify_sentiment(row["text"])
        if sentiment and item_sentiment != sentiment:
            continue
        tagged.append({
            "ticket_id": row["ticket_id"],
            "date": row["date"],
            "channel": row["channel"],
            "text": row["text"],
            "themes": classify(row["text"]),
            "sentiment": item_sentiment,
        })
    return tagged


def theme_counts(
    db_path: str | None = None,
    sentiment: str | None = None,
    channel: str | None = None,
    tagged: list[dict] | None = None,
) -> dict[str, int]:
    """Count topic occurrences across tickets (reusing `tagged` if provided)."""
    items = tagged if tagged is not None else tag_all_tickets(
        db_path=db_path, sentiment=sentiment, channel=channel
    )
    counts: dict[str, int] = {}
    for item in items:
        for theme in item["themes"]:
            counts[theme] = counts.get(theme, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


if __name__ == "__main__":
    for theme, count in theme_counts().items():
        print(f"{theme}: {count}")

"""
Shared text tokenization and stopword utilities.
"""
import re

STOPWORDS = frozenset({
    "a", "also", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "during", "for", "from", "get", "gets", "getting", "got", "had", "has",
    "have", "i", "in", "is", "it", "its", "just", "my", "no", "not", "of",
    "on", "or", "really", "so", "that", "the", "their", "there", "they",
    "this", "to", "too", "very", "was", "were", "while", "with", "you", "your",
})

_WORD_RE = re.compile(r"[a-z0-9']+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize_words(text: str) -> list[str]:
    """Return lowercase word/number tokens (preserving internal apostrophes)."""
    return _WORD_RE.findall(text.lower())


def content_words(text: str, extra_stopwords: frozenset[str] = frozenset()) -> set[str]:
    """Return unique non-stopword lowercase tokens (including numbers)."""
    ignored = STOPWORDS | extra_stopwords
    return {w for w in tokenize_words(text) if w not in ignored}


def extract_alnum_terms(text: str) -> list[str]:
    """Return plain alphanumeric terms safe for FTS5 token quoting."""
    return _ALNUM_RE.findall(text)

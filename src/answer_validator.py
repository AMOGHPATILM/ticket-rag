"""
Validation layer for LLM-generated answers.

Explicitly distinguishes citation existence from factual evidence support:
- Citation existence checks only verify that cited ticket IDs were present in
  the retrieved context; a valid citation ID alone does NOT prove a claim is
  supported.
- Vocabulary overlap is a diagnostic heuristic only and never proves factual
  correctness.

Separates hard validation failures from soft diagnostic warnings:
- Hard failures: empty answer, cited ticket IDs absent from retrieved context,
  missing citations on non-refusal answers, numeric claims absent from retrieved
  tickets, and contradictory answers that pair substantive claims with a blanket
  refusal.
- Soft warnings: speculative/causal inference patterns not present in cited
  tickets, per-sentence citation-support mismatches, and unsupported vocabulary
  ratio diagnostics.
"""
import re
from typing import Any

from .text_utils import content_words

# Matches [#9], [#9, #17], #9, Ticket #9, Ticket 9, Tickets #9 and #17
_BRACKET_CITE_RE = re.compile(r"\[([^\]]*#\d+[^\]]*)\]")
_HASH_ID_RE = re.compile(r"#(\d+)\b")
_TICKET_WORD_ID_RE = re.compile(r"\btickets?\s+#?(\d+)\b", re.IGNORECASE)
_CITATION_STRIP_RE = re.compile(
    r"\[[^\]]*#\d+[^\]]*\]|\btickets?\s+#?\d+\b|#\d+\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_BLANKET_REFUSAL_PHRASES = (
    "not enough information in the retrieved tickets to answer",
    "not enough information to answer",
    "insufficient information to answer",
    "insufficient evidence to answer",
    "cannot answer this question from the retrieved",
    "cannot be answered from the retrieved",
    "cannot determine from the retrieved",
    "not enough information",
)

_PARTIAL_GAP_RE = re.compile(
    r"\b(?:do(?:es)?\s+not|doesn't|did\s+not|didn't)\s+"
    r"(?:state|specify|explain|mention|indicate|provide|establish)\b",
    re.IGNORECASE,
)

# Causal, diagnostic, and speculative phrases that often introduce unsupported
# inferences or unverified defect/technical claims.
_CAUSAL_SPECULATIVE_RE = re.compile(
    r"\b(?:"
    r"due\s+to|caused\s+by|because\s+of|resulting\s+from|leads?\s+to|"
    r"suggest(?:s|ing)?(?:\s+(?:a\s+defect|that))?|indicat(?:e|es|ing)(?:\s+that)?|"
    r"impl(?:y|ies|ying)|seems?(?:\s+like)?(?:\s+a)?\s+defect(?:ive)?|"
    r"seem(?:s|ed)?\s+defective|appears?\s+defective|"
    r"inherent(?:\s+defect)?|root\s+cause|cooling\s+defect|"
    r"internal\s+component(?:\s+(?:(?:is|was)\s+)?defective|\s+defect)?|"
    r"may\s+be|might\s+be|probably|likely\s+caused(?:\s+by)?"
    r")\b",
    re.IGNORECASE,
)

# Unverified technical/defect labels when not grounded verbatim in cited tickets.
_DIAGNOSIS_NOUN_RE = re.compile(
    r"\b(?:cooling\s+defect|internal\s+component|hardware\s+defect|design\s+flaw)\b",
    re.IGNORECASE,
)

# Explicit attribution of a customer's opinion/suspicion (not asserted as technical fact).
_ATTRIBUTED_OPINION_RE = re.compile(
    r"\b(?:customer|reviewer|user|ticket)\s+(?:suspected|thought|felt|believed|claimed|suggested)\b",
    re.IGNORECASE,
)

# Common answer-framing words ignored only in the soft vocabulary diagnostic.
_ANSWER_CONNECTOR_WORDS = frozenset({
    "answer", "based", "believed", "claim", "claimed", "claims", "customer",
    "customers", "details", "evidence", "felt", "following", "however",
    "indicated", "indicates", "issue", "issues", "mentioned", "mentions",
    "one", "provided", "reported", "reports", "retrieved", "review", "reviews",
    "several", "stated", "states", "suggested", "summary", "support",
    "suspected", "thought", "ticket", "tickets", "two", "user", "users",
})


def extract_citations(answer: str) -> list[int]:
    """Extract unique cited ticket IDs in order of first appearance."""
    seen: set[int] = set()
    ordered: list[int] = []

    candidates: list[tuple[int, str]] = []
    for match in _BRACKET_CITE_RE.finditer(answer):
        for inner in _HASH_ID_RE.finditer(match.group(1)):
            candidates.append((match.start() + inner.start(), inner.group(1)))
    for match in _HASH_ID_RE.finditer(answer):
        candidates.append((match.start(), match.group(1)))
    for match in _TICKET_WORD_ID_RE.finditer(answer):
        candidates.append((match.start(), match.group(1)))

    for _, raw_id in sorted(candidates, key=lambda item: item[0]):
        tid = int(raw_id)
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    return ordered


def _has_blanket_refusal(text: str) -> bool:
    lowered = text.strip().lower()
    return any(phrase in lowered for phrase in _BLANKET_REFUSAL_PHRASES)


def is_insufficient_evidence_answer(answer: str) -> bool:
    """Return True if the answer is a pure insufficient-evidence refusal."""
    cleaned = answer.strip()
    if not cleaned or not _has_blanket_refusal(cleaned):
        return False
    # A pure refusal does not combine cited factual sentences with a blanket refusal.
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    non_refusal_sentences = [s for s in sentences if not _has_blanket_refusal(s)]
    return len(non_refusal_sentences) == 0


def _extract_non_citation_numbers(text: str) -> list[str]:
    """Extract numeric quantities after removing ticket citation markers."""
    without_cites = _CITATION_STRIP_RE.sub(" ", text)
    seen: set[str] = set()
    numbers: list[str] = []
    for num in _NUMBER_RE.findall(without_cites):
        if num not in seen:
            seen.add(num)
            numbers.append(num)
    return numbers


def _stems_or_words(text: str, extra_stopwords: frozenset[str] = frozenset()) -> set[str]:
    words = content_words(text, extra_stopwords=extra_stopwords)
    expanded = set(words)
    for w in words:
        if len(w) > 4 and w.endswith(("ing", "ers")):
            expanded.add(w[:-3])
        elif len(w) > 3 and w.endswith(("ed", "es")):
            expanded.add(w[:-2])
        elif len(w) > 3 and w.endswith("s"):
            expanded.add(w[:-1])
    return expanded


def validate_answer(answer: str, retrieved_tickets: list[dict]) -> dict[str, Any]:
    """Validate citations, refusal consistency, numeric grounding, and speculative claims."""
    cleaned = (answer or "").strip()
    tickets_by_id = {int(t["ticket_id"]): t for t in retrieved_tickets}
    retrieved_ids = set(tickets_by_id)

    if not cleaned:
        return {
            "status": "FAILED",
            "is_valid": False,
            "is_insufficient": False,
            "is_partial": False,
            "contradictory_refusal": False,
            "citations_exist": False,
            "cited_ids": [],
            "invalid_citations": [],
            "missing_citations": True,
            "unsupported_numbers": [],
            "speculative_inferences": [],
            "unsupported_cited_claims": [],
            "unsupported_terms": [],
            "unsupported_ratio": 1.0,
            "failures": ["Answer is empty."],
            "warnings": [],
        }

    cited_ids = extract_citations(cleaned)
    invalid_citations = [tid for tid in cited_ids if tid not in retrieved_ids]
    citations_exist = len(invalid_citations) == 0
    valid_citations = [tid for tid in cited_ids if tid in retrieved_ids]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    refusal_sentences = [s for s in sentences if _has_blanket_refusal(s)]
    non_refusal_sentences = [s for s in sentences if not _has_blanket_refusal(s)]

    has_refusal = len(refusal_sentences) > 0
    is_insufficient = has_refusal and len(non_refusal_sentences) == 0
    contradictory_refusal = has_refusal and (
        len(non_refusal_sentences) > 0 or len(valid_citations) > 0
    )
    is_partial = (not has_refusal) and bool(_PARTIAL_GAP_RE.search(cleaned)) and len(valid_citations) > 0
    missing_citations = (not has_refusal) and (len(valid_citations) == 0)

    # Numeric grounding check (only for non-refusal claims).
    source_numbers: set[str] = set()
    source_words: set[str] = set()
    for t in retrieved_tickets:
        text_part = str(t.get("text") or "")
        date_part = str(t.get("date") or "")
        source_numbers.update(_NUMBER_RE.findall(f"{text_part} {date_part}"))
        source_words |= content_words(text_part)

    answer_numbers = [] if is_insufficient else _extract_non_citation_numbers(cleaned)
    unsupported_numbers = [n for n in answer_numbers if n not in source_numbers]

    # Sentence-level diagnostic checks for speculative inferences and citation-claim alignment.
    speculative_inferences: list[str] = []
    unsupported_cited_claims: list[dict[str, Any]] = []
    for sent in non_refusal_sentences:
        sent_cites = [cid for cid in extract_citations(sent) if cid in tickets_by_id]
        sent_clean = _CITATION_STRIP_RE.sub(" ", sent)
        causal_match = _CAUSAL_SPECULATIVE_RE.search(sent_clean)

        is_attributed = bool(_ATTRIBUTED_OPINION_RE.search(sent_clean))
        if causal_match and not _PARTIAL_GAP_RE.search(sent_clean) and not is_attributed:
            speculative_inferences.append(sent)
        elif (
            _DIAGNOSIS_NOUN_RE.search(sent_clean)
            and not _PARTIAL_GAP_RE.search(sent_clean)
            and not is_attributed
        ):
            diag = _DIAGNOSIS_NOUN_RE.search(sent_clean).group(0).lower()
            cited_texts = " ".join(str(tickets_by_id[cid].get("text", "")) for cid in sent_cites).lower()
            if not sent_cites or diag not in cited_texts:
                speculative_inferences.append(sent)

        if sent_cites and not _PARTIAL_GAP_RE.search(sent_clean):
            sent_tokens = _stems_or_words(sent_clean, extra_stopwords=_ANSWER_CONNECTOR_WORDS)
            if sent_tokens:
                for cid in sent_cites:
                    ticket_tokens = _stems_or_words(str(tickets_by_id[cid].get("text", "")))
                    overlap = sent_tokens & ticket_tokens
                    if not overlap:
                        unsupported_cited_claims.append({"ticket_id": cid, "sentence": sent})

    # Soft diagnostic: unsupported vocabulary ratio (non-citation text only).
    text_for_vocab = _CITATION_STRIP_RE.sub(" ", cleaned)
    answer_words = content_words(text_for_vocab, extra_stopwords=_ANSWER_CONNECTOR_WORDS)
    if is_insufficient:
        unsupported_terms = []
        unsupported_ratio = 0.0
    else:
        unsupported_terms = sorted(answer_words - source_words)
        unsupported_ratio = len(unsupported_terms) / max(len(answer_words), 1)

    failures: list[str] = []
    if invalid_citations:
        failures.append(
            f"Cited ticket ID(s) not in retrieved context: {invalid_citations}"
        )
    if missing_citations:
        failures.append("Answer lacks any valid ticket citation (e.g., [#ID]).")
    if contradictory_refusal:
        failures.append(
            "Answer contradicts itself by appending a blanket refusal after making substantive claims."
        )
    if unsupported_numbers:
        failures.append(
            f"Numeric claim(s) not found in retrieved tickets: {unsupported_numbers}"
        )

    warnings: list[str] = []
    for sent in speculative_inferences:
        warnings.append(
            f"Potential unsupported causal/speculative inference (check against cited ticket): {sent}"
        )
    for item in unsupported_cited_claims:
        warnings.append(
            f"Citation #{item['ticket_id']} has no content-word overlap with sentence: {item['sentence']}"
        )
    if unsupported_terms:
        warnings.append(
            f"Diagnostic vocabulary check (not factual proof): {len(unsupported_terms)}/{max(len(answer_words), 1)} "
            f"content word(s) not verbatim in retrieved tickets ({', '.join(unsupported_terms[:8])})"
        )

    if failures:
        status = "FAILED"
    elif warnings:
        status = "WARNINGS"
    else:
        status = "OK"

    return {
        "status": status,
        "is_valid": len(failures) == 0,
        "is_insufficient": is_insufficient,
        "is_partial": is_partial,
        "contradictory_refusal": contradictory_refusal,
        "citations_exist": citations_exist,
        "cited_ids": cited_ids,
        "invalid_citations": invalid_citations,
        "missing_citations": missing_citations,
        "unsupported_numbers": unsupported_numbers,
        "speculative_inferences": speculative_inferences,
        "unsupported_cited_claims": unsupported_cited_claims,
        "unsupported_terms": unsupported_terms,
        "unsupported_ratio": unsupported_ratio,
        "failures": failures,
        "warnings": warnings,
    }

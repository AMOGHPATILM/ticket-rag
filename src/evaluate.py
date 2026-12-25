"""
Evaluation -- checks retrieval relevance, ranking quality, latency,
constraint-filtering impact, validator accuracy, and summary faithfulness.

Supports:
1. BM25 retrieval evaluation (default, Phase 1 test set preserved).
2. Semantic retrieval evaluation (paraphrase queries + Hit@1/3/5 + MRR + NDCG@5).
3. Hybrid RRF retrieval evaluation and side-by-side mode comparison.
4. Multi-relevant Recall@5 / MRR / NDCG@5 evaluation.
5. Constrained-filter ablation (raw BM25 vs. auto-filter MUST constraints).
6. Answer-validator evaluation (hard-failure & warning Precision/Recall/F1).
7. Summary faithfulness check (unsupported-word ratio).
"""
import argparse
import json
import math
import sys
import time
from typing import Any

from .answer_validator import validate_answer
from .db import DatabaseNotFoundError
from .hybrid_retriever import DEFAULT_RRF_K, hybrid_search
from .query_router import parse_constraints
from .retriever import search
from .semantic_retriever import (
    DEFAULT_MODEL_NAME,
    EmbeddingsNotFoundError,
    MissingDependencyError,
    SemanticModelError,
    semantic_search,
)
from .summarizer import extractive_summary
from .text_utils import content_words
from .theme_grouper import tag_all_tickets

EVAL_EXTRA_STOPWORDS = frozenset({"enough", "information"})


def _content_words(text: str) -> set[str]:
    return content_words(text, extra_stopwords=EVAL_EXTRA_STOPWORDS)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    weight = idx - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _ndcg_at_k(found_ids: list[int], relevant_ids: set[int], k: int = 5) -> float:
    """Compute binary-relevance NDCG@k."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for rank_idx, tid in enumerate(found_ids[:k], start=1):
        if tid in relevant_ids:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# --- Phase 1 BM25 test set: (query, ticket_id expected in top 5) ------------
RETRIEVAL_TEST_SET = [
    ("charged twice refund", 1),
    ("package late no tracking", 2),
    ("switch loose broken", 3),
    ("missing pin connector doesn't fit", 6),
    ("overheating defect", 9),
    ("wrong delivery address", 18),
]

# --- Phase 2A paraphrase test set for semantic retrieval ---------------------
SEMANTIC_PARAPHRASE_TEST_SET = [
    ("billed twice on my credit card", 1),
    ("device gets too hot while running", 9),
    ("courier dropped my order at the wrong location", 18),
    ("product will not turn on at all", 22),
    ("box arrived wet from bad weather", 29),
    ("billed after cancelling my membership", 8),
]

# --- Multi-relevant test set: (query, set of relevant ticket_ids) ------------
MULTI_RELEVANT_TEST_SET: list[tuple[str, set[int]]] = [
    ("charged twice double billed refund", {1, 16}),
    ("package late no tracking update", {2, 21}),
    ("subscription billed cancelled recurring", {8, 30}),
    ("invoice extra fee late fee", {4, 20}),
    ("switch loose cracked casing", {3, 13}),
    ("defective unit overheats failed", {9, 17, 22}),
]

# --- Constrained query ablation: natural-language MUST constraints -----------
CONSTRAINED_FILTER_TEST_SET: list[tuple[str, set[int]]] = [
    ("negative reviews about overheating defect", {9}),
    ("negative reviews about defective product", {3, 9, 13, 17}),
    ("support tickets about invoice", {4, 20}),
    ("positive reviews about shipping", {7}),
    ("refund complaints after 2026-08-12", {23, 28}),
]

# --- Labeled validator benchmark: evaluating the evaluator itself ------------
VALIDATOR_EVAL_CASES: list[dict[str, Any]] = [
    {
        "name": "grounded_verbatim",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use, which seems like a defect."},
        ],
        "answer": "The unit overheats after 20 minutes of continuous use [#9].",
        "expect_hard_fail": False,
        "expect_flag": False,
    },
    {
        "name": "attributed_opinion",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use, which seems like a defect."},
        ],
        "answer": "One customer reported the unit overheats after 20 minutes of continuous use. The customer suspected a defect [#9].",
        "expect_hard_fail": False,
        "expect_flag": False,
    },
    {
        "name": "pure_refusal",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use."},
        ],
        "answer": "Not enough information in the retrieved tickets to answer this question.",
        "expect_hard_fail": False,
        "expect_flag": False,
    },
    {
        "name": "partial_answer_explicit_gap",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use."},
        ],
        "answer": "The unit overheats after 20 minutes [#9], though the ticket does not state the cause.",
        "expect_hard_fail": False,
        "expect_flag": True,
    },
    {
        "name": "multi_ticket_grounded",
        "tickets": [
            {"ticket_id": 1, "date": "2026-08-01", "channel": "review", "text": "I was charged twice for my last order and no one has refunded the extra amount yet."},
            {"ticket_id": 16, "date": "2026-08-09", "channel": "support_ticket", "text": "I was double billed for the same order number, please look into this and issue a refund."},
        ],
        "answer": "Customers reported being charged twice and double billed for orders [#1, #16].",
        "expect_hard_fail": False,
        "expect_flag": True,
    },
    {
        "name": "hallucinated_ticket_id",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes."},
        ],
        "answer": "The unit overheats after 20 minutes [#99].",
        "expect_hard_fail": True,
        "expect_flag": True,
    },
    {
        "name": "missing_citation",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes."},
        ],
        "answer": "The unit overheats after 20 minutes.",
        "expect_hard_fail": True,
        "expect_flag": True,
    },
    {
        "name": "invented_number",
        "tickets": [
            {"ticket_id": 23, "date": "2026-08-12", "channel": "review", "text": "Refund for my returned item still hasn't shown up in my account after 10 days."},
        ],
        "answer": "The customer waited 45 days for a refund [#23].",
        "expect_hard_fail": True,
        "expect_flag": True,
    },
    {
        "name": "contradictory_refusal",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes."},
        ],
        "answer": "The unit overheats after 20 minutes [#9]. Not enough information in the retrieved tickets to answer this question.",
        "expect_hard_fail": True,
        "expect_flag": True,
    },
    {
        "name": "speculative_cooling_defect",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use."},
        ],
        "answer": "The unit has a cooling defect [#9].",
        "expect_hard_fail": False,
        "expect_flag": True,
    },
    {
        "name": "unattributed_opinion_echo",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes of continuous use, which seems like a defect."},
        ],
        "answer": "The unit overheats after 20 minutes, which seems like a defect [#9].",
        "expect_hard_fail": False,
        "expect_flag": True,
    },
    {
        "name": "wrong_citation_mapping",
        "tickets": [
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats after about 20 minutes."},
            {"ticket_id": 17, "date": "2026-08-09", "channel": "review", "text": "Product failed within a week of use."},
        ],
        "answer": "The unit overheats due to an internal component defect [#17].",
        "expect_hard_fail": False,
        "expect_flag": True,
    },
]


def _resolve_test_set(mode: str, test_set_name: str | None) -> list[tuple[str, int]]:
    if test_set_name == "standard":
        return RETRIEVAL_TEST_SET
    if test_set_name == "paraphrase":
        return SEMANTIC_PARAPHRASE_TEST_SET
    if test_set_name == "both":
        return RETRIEVAL_TEST_SET + SEMANTIC_PARAPHRASE_TEST_SET
    if mode == "semantic":
        return SEMANTIC_PARAPHRASE_TEST_SET
    if mode == "hybrid":
        return RETRIEVAL_TEST_SET + SEMANTIC_PARAPHRASE_TEST_SET
    return RETRIEVAL_TEST_SET


def evaluate_retrieval_metrics(
    db_path: str | None = None,
    mode: str = "bm25",
    model_name: str = DEFAULT_MODEL_NAME,
    rrf_k: int = DEFAULT_RRF_K,
    test_set: list[tuple[str, int]] | None = None,
    embed_fn=None,
    *,
    bm25_mode: str = "or",
) -> dict[str, float | int]:
    """Run retrieval evaluation and return Hit@1/3/5, MRR, NDCG@5, and latency metrics."""
    queries = test_set if test_set is not None else _resolve_test_set(mode, None)

    hit1 = 0
    hit3 = 0
    hit5 = 0
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies_ms: list[float] = []

    print(f"Retrieval evaluation (mode={mode}, bm25_mode={bm25_mode}):\n")
    for query, expected_id in queries:
        t0 = time.perf_counter()
        if mode == "semantic":
            results = semantic_search(
                query,
                top_k=5,
                db_path=db_path,
                model_name=model_name,
                embed_fn=embed_fn,
            )
        elif mode == "hybrid":
            results = hybrid_search(
                query,
                top_k=5,
                db_path=db_path,
                k=rrf_k,
                model_name=model_name,
                embed_fn=embed_fn,
                bm25_mode=bm25_mode,
            )
        else:
            results = search(query, top_k=5, db_path=db_path, query_mode=bm25_mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        found_ids = [r["ticket_id"] for r in results]
        rank = found_ids.index(expected_id) + 1 if expected_id in found_ids else None
        is_hit1 = rank == 1
        is_hit3 = rank is not None and rank <= 3
        is_hit5 = rank is not None and rank <= 5
        rr = (1.0 / rank) if rank is not None else 0.0
        ndcg = _ndcg_at_k(found_ids, {expected_id}, k=5)

        hit1 += int(is_hit1)
        hit3 += int(is_hit3)
        hit5 += int(is_hit5)
        rr_sum += rr
        ndcg_sum += ndcg

        status = "HIT " if is_hit5 else "MISS"
        rank_str = f"@{rank}" if rank is not None else "MISS"
        print(
            f"{status} query={query!r:48} expected=#{expected_id:<2} "
            f"rank={rank_str:<4} got={found_ids}"
        )

    total = len(queries)
    mrr = rr_sum / max(total, 1)
    ndcg5 = ndcg_sum / max(total, 1)
    p50_ms = _percentile(latencies_ms, 50)
    p95_ms = _percentile(latencies_ms, 95)
    print(f"\nRetrieval accuracy: {hit5}/{total}")
    print(
        f"Hit@1: {hit1}/{total} ({hit1 / max(total, 1):.2f}) | "
        f"Hit@3: {hit3}/{total} ({hit3 / max(total, 1):.2f}) | "
        f"Hit@5: {hit5}/{total} ({hit5 / max(total, 1):.2f}) | "
        f"MRR: {mrr:.4f} | NDCG@5: {ndcg5:.4f} | "
        f"p50={p50_ms:.2f}ms p95={p95_ms:.2f}ms"
    )
    return {
        "hit1": hit1,
        "hit3": hit3,
        "hit5": hit5,
        "total": total,
        "mrr": mrr,
        "ndcg5": ndcg5,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
    }


def evaluate_multi_relevant(
    db_path: str | None = None,
    *,
    bm25_mode: str = "or",
    test_set: list[tuple[str, set[int]]] | None = None,
) -> dict[str, float | int]:
    """Evaluate multi-document Recall@5, Precision@5, MRR, NDCG@5, and latency."""
    suite = test_set if test_set is not None else MULTI_RELEVANT_TEST_SET
    recall_sum = 0.0
    prec_sum = 0.0
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies_ms: list[float] = []

    print(f"\nMulti-relevant BM25 evaluation (bm25_mode={bm25_mode}, {len(suite)} queries):\n")
    for query, rel_ids in suite:
        t0 = time.perf_counter()
        results = search(query, top_k=5, db_path=db_path, query_mode=bm25_mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        found_ids = [r["ticket_id"] for r in results]
        found_set = set(found_ids)

        hits = len(found_set & rel_ids)
        recall = hits / max(len(rel_ids), 1)
        prec = hits / max(len(found_ids), 1)
        first_rank = next((i for i, tid in enumerate(found_ids, start=1) if tid in rel_ids), None)
        rr = (1.0 / first_rank) if first_rank is not None else 0.0
        ndcg = _ndcg_at_k(found_ids, rel_ids, k=5)

        recall_sum += recall
        prec_sum += prec
        rr_sum += rr
        ndcg_sum += ndcg

        print(
            f"  query={query!r:44} Recall@5={recall:.2f} NDCG@5={ndcg:.2f} "
            f"rel={sorted(rel_ids)} got={found_ids}"
        )

    n = max(len(suite), 1)
    metrics = {
        "queries": len(suite),
        "recall5": recall_sum / n,
        "precision5": prec_sum / n,
        "mrr": rr_sum / n,
        "ndcg5": ndcg_sum / n,
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
    }
    print(
        f"\n  Summary: Recall@5={metrics['recall5']:.4f} | "
        f"Precision@5={metrics['precision5']:.4f} | MRR={metrics['mrr']:.4f} | "
        f"NDCG@5={metrics['ndcg5']:.4f} | p50={metrics['p50_ms']:.2f}ms p95={metrics['p95_ms']:.2f}ms"
    )
    return metrics


def evaluate_constrained_ablation(
    db_path: str | None = None,
    *,
    bm25_mode: str = "or",
    test_set: list[tuple[str, set[int]]] | None = None,
) -> dict[str, dict[str, float]]:
    """Compare raw BM25 vs. auto-filter MUST constraints on filter-heavy queries."""
    suite = test_set if test_set is not None else CONSTRAINED_FILTER_TEST_SET
    summary: dict[str, dict[str, float]] = {}

    print(f"\nConstrained-query ablation (bm25_mode={bm25_mode}, {len(suite)} queries):\n")
    for label, use_filter in (("raw_bm25", False), ("bm25_auto_filter", True)):
        recall_sum = 0.0
        prec_sum = 0.0
        ndcg_sum = 0.0
        violation_count = 0
        returned_total = 0

        for query, rel_ids in suite:
            if use_filter:
                parsed = parse_constraints(query)
                results = search(
                    parsed["query"],
                    top_k=5,
                    db_path=db_path,
                    channel=parsed["channel"],
                    sentiment=parsed["sentiment"],
                    since=parsed["since"],
                    until=parsed["until"],
                    query_mode=bm25_mode,
                )
            else:
                results = search(query, top_k=5, db_path=db_path, query_mode=bm25_mode)

            found_ids = [r["ticket_id"] for r in results]
            hits = len(set(found_ids) & rel_ids)
            recall_sum += hits / max(len(rel_ids), 1)
            prec_sum += hits / max(len(found_ids), 1)
            ndcg_sum += _ndcg_at_k(found_ids, rel_ids, k=5)
            violation_count += sum(1 for tid in found_ids if tid not in rel_ids)
            returned_total += len(found_ids)

        n = max(len(suite), 1)
        off_target_rate = violation_count / max(returned_total, 1)
        summary[label] = {
            "recall5": recall_sum / n,
            "precision5": prec_sum / n,
            "ndcg5": ndcg_sum / n,
            "off_target_rate": off_target_rate,
        }
        print(
            f"  [{label:16}] Recall@5={summary[label]['recall5']:.4f} | "
            f"Precision@5={summary[label]['precision5']:.4f} | "
            f"NDCG@5={summary[label]['ndcg5']:.4f} | "
            f"off_target_rate={off_target_rate:.2f}"
        )
    return summary


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
    }


def evaluate_validator_suite(
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Measure answer_validator detection accuracy (hard failures & soft flags)."""
    suite = cases if cases is not None else VALIDATOR_EVAL_CASES
    hard_tp = hard_fp = hard_fn = hard_tn = 0
    flag_tp = flag_fp = flag_fn = flag_tn = 0

    print(f"\nAnswer-validator evaluation ({len(suite)} labeled cases):\n")
    for case in suite:
        result = validate_answer(case["answer"], case["tickets"])
        pred_hard = not bool(result["is_valid"])
        exp_hard = bool(case["expect_hard_fail"])
        if pred_hard and exp_hard:
            hard_tp += 1
        elif pred_hard and not exp_hard:
            hard_fp += 1
        elif not pred_hard and exp_hard:
            hard_fn += 1
        else:
            hard_tn += 1

        pred_flag = result["status"] != "OK"
        exp_flag = bool(case["expect_flag"])
        if pred_flag and exp_flag:
            flag_tp += 1
        elif pred_flag and not exp_flag:
            flag_fp += 1
        elif not pred_flag and exp_flag:
            flag_fn += 1
        else:
            flag_tn += 1

        hard_ok = "OK" if pred_hard == exp_hard else "ERR"
        flag_ok = "OK" if pred_flag == exp_flag else "ERR"
        print(
            f"  [{case['name']:28}] status={result['status']:8} "
            f"hard_match={hard_ok} flag_match={flag_ok}"
        )

    hard = _binary_metrics(hard_tp, hard_fp, hard_fn, hard_tn)
    flag = _binary_metrics(flag_tp, flag_fp, flag_fn, flag_tn)
    print(
        f"\n  Hard-failure detection: P={hard['precision']:.2f} R={hard['recall']:.2f} "
        f"F1={hard['f1']:.2f} Acc={hard['accuracy']:.2f} "
        f"(TP={hard_tp} FP={hard_fp} FN={hard_fn} TN={hard_tn})"
    )
    print(
        f"  Any-issue flag (incl. warn): P={flag['precision']:.2f} R={flag['recall']:.2f} "
        f"F1={flag['f1']:.2f} Acc={flag['accuracy']:.2f} "
        f"(TP={flag_tp} FP={flag_fp} FN={flag_fn} TN={flag_tn})"
    )
    return {"hard_failures": hard, "any_issue_flags": flag}


def evaluate_retrieval(
    db_path: str | None = None,
    mode: str = "bm25",
    model_name: str = DEFAULT_MODEL_NAME,
    rrf_k: int = DEFAULT_RRF_K,
    test_set: list[tuple[str, int]] | None = None,
    embed_fn=None,
    *,
    bm25_mode: str = "or",
) -> tuple[int, int]:
    """Evaluate retrieval accuracy and return (hits_at_5, total)."""
    metrics = evaluate_retrieval_metrics(
        db_path=db_path,
        mode=mode,
        model_name=model_name,
        rrf_k=rrf_k,
        test_set=test_set,
        embed_fn=embed_fn,
        bm25_mode=bm25_mode,
    )
    return int(metrics["hit5"]), int(metrics["total"])


def compare_retrieval_modes(
    db_path: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    rrf_k: int = DEFAULT_RRF_K,
    test_set_name: str = "both",
    embed_fn=None,
    *,
    bm25_mode: str = "or",
) -> dict[str, dict[str, float | int]]:
    """Evaluate BM25, semantic, and hybrid on identical queries and summarize."""
    suites: list[tuple[str, list[tuple[str, int]]]] = []
    if test_set_name in ("standard", "both"):
        suites.append(("RETRIEVAL_TEST_SET", RETRIEVAL_TEST_SET))
    if test_set_name in ("paraphrase", "both"):
        suites.append(("SEMANTIC_PARAPHRASE_TEST_SET", SEMANTIC_PARAPHRASE_TEST_SET))

    summary: dict[str, dict[str, float | int]] = {}
    for suite_name, queries in suites:
        print(f"\n================ {suite_name} ({len(queries)} queries) ================\n")
        for mode in ("bm25", "semantic", "hybrid"):
            metrics = evaluate_retrieval_metrics(
                db_path=db_path,
                mode=mode,
                model_name=model_name,
                rrf_k=rrf_k,
                test_set=queries,
                embed_fn=embed_fn,
                bm25_mode=bm25_mode,
            )
            summary[f"{suite_name}:{mode}"] = metrics
            print()

    if len(suites) == 2:
        combined = RETRIEVAL_TEST_SET + SEMANTIC_PARAPHRASE_TEST_SET
        print(f"\n================ COMBINED ({len(combined)} queries) ================\n")
        for mode in ("bm25", "semantic", "hybrid"):
            metrics = evaluate_retrieval_metrics(
                db_path=db_path,
                mode=mode,
                model_name=model_name,
                rrf_k=rrf_k,
                test_set=combined,
                embed_fn=embed_fn,
                bm25_mode=bm25_mode,
            )
            summary[f"COMBINED:{mode}"] = metrics
            print()

    return summary


def evaluate_summary_faithfulness(db_path: str | None = None) -> dict[str, float]:
    tagged = tag_all_tickets(db_path=db_path)
    themes: dict[str, list[dict]] = {}
    for t in tagged:
        if t["sentiment"] == "positive":
            continue
        for theme in t["themes"]:
            themes.setdefault(theme, []).append(t)

    print("\nSummary faithfulness check (unsupported-word ratio, lower is better):\n")
    ratios: dict[str, float] = {}
    for theme, tickets in themes.items():
        summary = extractive_summary(tickets, max_sentences=2)
        source_words: set[str] = set()
        for t in tickets:
            source_words |= _content_words(t["text"])
        summary_words = _content_words(summary)
        unsupported = summary_words - source_words
        ratio = len(unsupported) / max(len(summary_words), 1)
        ratios[theme] = ratio
        print(f"[{theme}] unsupported_ratio={ratio:.2f}  summary: {summary}")
    return ratios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval accuracy, constraint filtering, validator F1, and faithfulness."
    )
    parser.add_argument("--db", default=None, help="Path to SQLite DB file")
    parser.add_argument(
        "--mode",
        choices=("bm25", "semantic", "hybrid", "compare", "multi", "constrained", "validator", "all"),
        default="bm25",
        help="Evaluation suite to run (default: bm25)",
    )
    parser.add_argument(
        "--bm25-mode",
        choices=("or", "and_fallback"),
        default="or",
        help="BM25 term matching mode (default: or)",
    )
    parser.add_argument(
        "--test-set",
        choices=("standard", "paraphrase", "both"),
        default=None,
        help="Which single-target query set to run (default depends on --mode)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Embedding model for semantic/hybrid mode (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"RRF smoothing constant k for hybrid mode (default: {DEFAULT_RRF_K})",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write evaluation metrics as JSON",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if retrieval misses any expected ticket, validator hard-fail F1 < 1, or unsupported ratio > 0",
    )
    args = parser.parse_args(argv)

    hits = 0
    total = 0
    ratios: dict[str, float] = {}
    report: dict[str, Any] = {"mode": args.mode, "bm25_mode": args.bm25_mode}
    validator_ok = True

    try:
        if args.mode == "compare":
            summary = compare_retrieval_modes(
                db_path=args.db,
                model_name=args.model,
                rrf_k=args.rrf_k,
                test_set_name=args.test_set or "both",
                bm25_mode=args.bm25_mode,
            )
            hits = sum(int(m["hit5"]) for k_name, m in summary.items() if not k_name.startswith("COMBINED:"))
            total = sum(int(m["total"]) for k_name, m in summary.items() if not k_name.startswith("COMBINED:"))
            report["compare"] = summary
            ratios = evaluate_summary_faithfulness(db_path=args.db)
        elif args.mode == "multi":
            report["multi_relevant"] = evaluate_multi_relevant(
                db_path=args.db, bm25_mode=args.bm25_mode
            )
        elif args.mode == "constrained":
            report["constrained_ablation"] = evaluate_constrained_ablation(
                db_path=args.db, bm25_mode=args.bm25_mode
            )
        elif args.mode == "validator":
            val = evaluate_validator_suite()
            report["validator"] = val
            validator_ok = val["hard_failures"]["f1"] >= 1.0
        elif args.mode == "all":
            selected_queries = _resolve_test_set("bm25", args.test_set)
            m = evaluate_retrieval_metrics(
                db_path=args.db,
                mode="bm25",
                model_name=args.model,
                rrf_k=args.rrf_k,
                test_set=selected_queries,
                bm25_mode=args.bm25_mode,
            )
            hits, total = int(m["hit5"]), int(m["total"])
            report["bm25"] = m
            report["multi_relevant"] = evaluate_multi_relevant(
                db_path=args.db, bm25_mode=args.bm25_mode
            )
            report["constrained_ablation"] = evaluate_constrained_ablation(
                db_path=args.db, bm25_mode=args.bm25_mode
            )
            val = evaluate_validator_suite()
            report["validator"] = val
            validator_ok = val["hard_failures"]["f1"] >= 1.0
            ratios = evaluate_summary_faithfulness(db_path=args.db)
        else:
            selected_queries = _resolve_test_set(args.mode, args.test_set)
            m = evaluate_retrieval_metrics(
                db_path=args.db,
                mode=args.mode,
                model_name=args.model,
                rrf_k=args.rrf_k,
                test_set=selected_queries,
                bm25_mode=args.bm25_mode,
            )
            hits, total = int(m["hit5"]), int(m["total"])
            report[args.mode] = m
            ratios = evaluate_summary_faithfulness(db_path=args.db)

        if ratios:
            report["summary_faithfulness"] = ratios
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"\nSaved evaluation report to {args.json_out}")
    except (
        DatabaseNotFoundError,
        EmbeddingsNotFoundError,
        MissingDependencyError,
        SemanticModelError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.strict and (
        hits < total
        or not validator_ok
        or any(r > 0.0 for r in ratios.values())
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

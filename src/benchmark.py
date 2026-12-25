"""
Scaled 200-ticket benchmark runner with slice-level error analysis.

Compares three pure-stdlib retrieval configurations on identical queries:
  1. bm25_or            -- OR-joined FTS5 BM25 (baseline)
  2. bm25_and_fallback  -- strict AND first, backfilling with OR
  3. bm25_auto_filter   -- MUST-constraint extraction (query_router) + and_fallback

Usage:
    python3 -m src.benchmark
    python3 -m src.benchmark --json-out data/benchmark_report.json
"""
import argparse
import json
import os
import tempfile
import time
from typing import Any

from .db import PROJECT_ROOT
from .evaluate import _ndcg_at_k, _percentile
from .ingest import build_database
from .query_router import parse_constraints
from .retriever import search

DEFAULT_BENCH_CSV = os.path.join(PROJECT_ROOT, "data", "benchmark_tickets.csv")
DEFAULT_BENCH_QUERIES = os.path.join(PROJECT_ROOT, "data", "benchmark_queries.json")

CONFIGS: list[tuple[str, str, bool]] = [
    ("bm25_or", "or", False),
    ("bm25_and_fallback", "and_fallback", False),
    ("bm25_auto_filter", "and_fallback", True),
]


def _score_predictions(
    found_ids: list[int],
    rel_ids: set[int],
    top_k: int = 5,
) -> dict[str, float]:
    capped = found_ids[:top_k]
    hits = len(set(capped) & rel_ids)
    denom_recall = min(len(rel_ids), top_k)
    recall = hits / max(denom_recall, 1)
    precision = hits / max(len(capped), 1)
    first_rank = next((i for i, tid in enumerate(capped, start=1) if tid in rel_ids), None)
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0
    hit1 = 1.0 if (capped and capped[0] in rel_ids) else 0.0
    ndcg = _ndcg_at_k(capped, rel_ids, k=top_k)
    off_target = sum(1 for tid in capped if tid not in rel_ids) / max(len(capped), 1)
    return {
        "hit1": hit1,
        "recall5": recall,
        "precision5": precision,
        "mrr": mrr,
        "ndcg5": ndcg,
        "off_target": off_target,
    }


def _aggregate(rows: list[dict[str, float]], latencies: list[float]) -> dict[str, float]:
    n = max(len(rows), 1)
    return {
        "queries": len(rows),
        "hit1": sum(r["hit1"] for r in rows) / n,
        "recall5": sum(r["recall5"] for r in rows) / n,
        "precision5": sum(r["precision5"] for r in rows) / n,
        "mrr": sum(r["mrr"] for r in rows) / n,
        "ndcg5": sum(r["ndcg5"] for r in rows) / n,
        "off_target_rate": sum(r["off_target"] for r in rows) / n,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
    }


def run_benchmark(
    csv_path: str = DEFAULT_BENCH_CSV,
    queries_path: str = DEFAULT_BENCH_QUERIES,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Benchmark CSV not found at '{csv_path}'. Run 'python3 scripts/generate_benchmark.py' first."
        )
    if not os.path.exists(queries_path):
        raise FileNotFoundError(
            f"Benchmark queries not found at '{queries_path}'. Run 'python3 scripts/generate_benchmark.py' first."
        )

    with open(queries_path, encoding="utf-8") as f:
        queries: list[dict[str, Any]] = json.load(f)

    report: dict[str, Any] = {"corpus": csv_path, "total_queries": len(queries), "configs": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "benchmark.db")
        count = build_database(db_path=db_path, csv_path=csv_path, preserve_embeddings=False)
        report["total_tickets"] = count

        print(f"\n=== 200-ticket benchmark ({count} tickets, {len(queries)} queries, top_k={top_k}) ===\n")
        for label, bm25_mode, use_filter in CONFIGS:
            all_rows: list[dict[str, float]] = []
            all_latencies: list[float] = []
            by_slice_rows: dict[str, list[dict[str, float]]] = {}
            by_slice_lat: dict[str, list[float]] = {}

            for item in queries:
                q_text = item["query"]
                rel_ids = {int(tid) for tid in item["relevant_ids"]}
                slc = item["slice"]

                t0 = time.perf_counter()
                if use_filter:
                    parsed = parse_constraints(q_text)
                    results = search(
                        parsed["query"],
                        top_k=top_k,
                        db_path=db_path,
                        channel=parsed["channel"],
                        sentiment=parsed["sentiment"],
                        since=parsed["since"],
                        until=parsed["until"],
                        query_mode=bm25_mode,
                    )
                else:
                    results = search(q_text, top_k=top_k, db_path=db_path, query_mode=bm25_mode)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                scores = _score_predictions([r["ticket_id"] for r in results], rel_ids, top_k=top_k)
                all_rows.append(scores)
                all_latencies.append(elapsed_ms)
                by_slice_rows.setdefault(slc, []).append(scores)
                by_slice_lat.setdefault(slc, []).append(elapsed_ms)

            overall = _aggregate(all_rows, all_latencies)
            slices = {
                slc: _aggregate(rows, by_slice_lat[slc])
                for slc, rows in sorted(by_slice_rows.items())
            }
            report["configs"][label] = {"overall": overall, "slices": slices}

            print(
                f"[{label:18}] Hit@1={overall['hit1']:.3f} | Recall@5={overall['recall5']:.3f} | "
                f"Prec@5={overall['precision5']:.3f} | MRR={overall['mrr']:.3f} | "
                f"NDCG@5={overall['ndcg5']:.3f} | off_target={overall['off_target_rate']:.3f} | "
                f"p50={overall['p50_ms']:.2f}ms p95={overall['p95_ms']:.2f}ms"
            )
            for slc, m in slices.items():
                print(
                    f"    - {slc:15} (n={m['queries']:2d}): Hit@1={m['hit1']:.3f} "
                    f"Recall@5={m['recall5']:.3f} Prec@5={m['precision5']:.3f} "
                    f"NDCG@5={m['ndcg5']:.3f} off_target={m['off_target_rate']:.3f}"
                )
            print()

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 200-ticket slice-level BM25 & constraint-filtering benchmark."
    )
    parser.add_argument("--csv", default=DEFAULT_BENCH_CSV, help="Path to benchmark CSV")
    parser.add_argument("--queries", default=DEFAULT_BENCH_QUERIES, help="Path to labeled queries JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff (default: 5)")
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    report = run_benchmark(csv_path=args.csv, queries_path=args.queries, top_k=args.top_k)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Scaled benchmark runner with slice-level error analysis and corpus-scaling sweep.

Compares four pure-stdlib retrieval configurations on identical queries:
  1. bm25_or            -- OR-joined FTS5 BM25 (baseline)
  2. bm25_and_fallback  -- strict AND first, backfilling with OR
  3. bm25_auto_filter   -- MUST-constraint extraction (query_router) + and_fallback
  4. bm25_filter_expand -- MUST constraints + theme-alias query expansion (OR on expanded)

Tracks answerable slices separately from the `unanswerable` slice (which reports
abstention_rate / false_hit_rate), plus ingest time, SQLite DB size, and p50/p95/p99
query latency.

Usage:
    python3 -m src.benchmark
    python3 -m src.benchmark --scaling
    python3 -m src.benchmark --json-out data/benchmark_report.json
"""
import argparse
import csv
import json
import os
import tempfile
import time
from typing import Any

from .db import PROJECT_ROOT
from .evaluate import _ndcg_at_k, _percentile
from .ingest import build_database
from .query_router import expand_topic_query, parse_constraints
from .retriever import search

DEFAULT_BENCH_CSV = os.path.join(PROJECT_ROOT, "data", "benchmark_tickets.csv")
DEFAULT_BENCH_QUERIES = os.path.join(PROJECT_ROOT, "data", "benchmark_queries.json")

# (label, bm25_mode, use_filter, use_expand)
CONFIGS: list[tuple[str, str, bool, bool]] = [
    ("bm25_or", "or", False, False),
    ("bm25_and_fallback", "and_fallback", False, False),
    ("bm25_auto_filter", "and_fallback", True, False),
    ("bm25_filter_expand", "and_fallback", True, True),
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
        "p99_ms": _percentile(latencies, 99),
    }


def _subset_csv(src_csv: str, dst_csv: str, max_rows: int) -> int:
    count = 0
    with open(src_csv, newline="", encoding="utf-8") as fin, open(
        dst_csv, "w", newline="", encoding="utf-8"
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader, None)
        if header is not None:
            writer.writerow(header)
        for row in reader:
            if count >= max_rows:
                break
            writer.writerow(row)
            count += 1
    return count


def _run_on_db(
    db_path: str,
    queries: list[dict[str, Any]],
    *,
    top_k: int = 5,
    valid_ids: set[int] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    results_by_cfg: dict[str, Any] = {}
    for label, bm25_mode, use_filter, use_expand in CONFIGS:
        all_rows: list[dict[str, float]] = []
        all_latencies: list[float] = []
        by_slice_rows: dict[str, list[dict[str, float]]] = {}
        by_slice_lat: dict[str, list[float]] = {}
        unans_total = 0
        unans_abstained = 0
        unans_avg_returned = 0.0

        for item in queries:
            q_text = item["query"]
            slc = item["slice"]
            rel_ids = {int(tid) for tid in item["relevant_ids"]}
            if valid_ids is not None and slc == "category_multi":
                rel_ids &= valid_ids
                if not rel_ids:
                    continue

            t0 = time.perf_counter()
            if use_filter:
                parsed = parse_constraints(q_text)
                effective_q = parsed["query"]
                effective_mode = bm25_mode
                if use_expand:
                    expanded_q, matched_theme = expand_topic_query(effective_q)
                    if matched_theme is not None:
                        effective_q = expanded_q
                        # Expanded synonyms must OR rather than AND together.
                        effective_mode = "or"
                results = search(
                    effective_q,
                    top_k=top_k,
                    db_path=db_path,
                    channel=parsed["channel"],
                    sentiment=parsed["sentiment"],
                    since=parsed["since"],
                    until=parsed["until"],
                    query_mode=effective_mode,
                )
            else:
                results = search(q_text, top_k=top_k, db_path=db_path, query_mode=bm25_mode)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            found_ids = [r["ticket_id"] for r in results]
            if slc == "unanswerable":
                unans_total += 1
                if not found_ids:
                    unans_abstained += 1
                unans_avg_returned += len(found_ids)
                by_slice_lat.setdefault(slc, []).append(elapsed_ms)
                continue

            scores = _score_predictions(found_ids, rel_ids, top_k=top_k)
            all_rows.append(scores)
            all_latencies.append(elapsed_ms)
            by_slice_rows.setdefault(slc, []).append(scores)
            by_slice_lat.setdefault(slc, []).append(elapsed_ms)

        overall = _aggregate(all_rows, all_latencies)
        slices = {
            slc: _aggregate(rows, by_slice_lat[slc])
            for slc, rows in sorted(by_slice_rows.items())
        }
        unanswerable = {
            "queries": unans_total,
            "abstention_rate": unans_abstained / max(unans_total, 1),
            "avg_false_results": unans_avg_returned / max(unans_total, 1),
            "p50_ms": _percentile(by_slice_lat.get("unanswerable", []), 50),
        }
        results_by_cfg[label] = {
            "overall": overall,
            "slices": slices,
            "unanswerable": unanswerable,
        }

        if verbose:
            print(
                f"[{label:18}] Hit@1={overall['hit1']:.3f} | Recall@5={overall['recall5']:.3f} | "
                f"Prec@5={overall['precision5']:.3f} | MRR={overall['mrr']:.3f} | "
                f"NDCG@5={overall['ndcg5']:.3f} | off_target={overall['off_target_rate']:.3f} | "
                f"p50={overall['p50_ms']:.2f}ms p95={overall['p95_ms']:.2f}ms p99={overall['p99_ms']:.2f}ms"
            )
            for slc, m in slices.items():
                print(
                    f"    - {slc:15} (n={m['queries']:2d}): Hit@1={m['hit1']:.3f} "
                    f"Recall@5={m['recall5']:.3f} Prec@5={m['precision5']:.3f} "
                    f"NDCG@5={m['ndcg5']:.3f} off_target={m['off_target_rate']:.3f}"
                )
            if unans_total:
                print(
                    f"    - {'unanswerable':15} (n={unans_total:2d}): "
                    f"abstention={unanswerable['abstention_rate']:.3f} "
                    f"avg_false_hits={unanswerable['avg_false_results']:.2f}"
                )
            print()

    return results_by_cfg


def run_benchmark(
    csv_path: str = DEFAULT_BENCH_CSV,
    queries_path: str = DEFAULT_BENCH_QUERIES,
    *,
    top_k: int = 5,
    verbose: bool = True,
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

    report: dict[str, Any] = {"corpus": csv_path, "total_queries": len(queries)}

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "benchmark.db")
        t_ing = time.perf_counter()
        count = build_database(db_path=db_path, csv_path=csv_path, preserve_embeddings=False)
        ingest_ms = (time.perf_counter() - t_ing) * 1000.0
        db_kb = os.path.getsize(db_path) / 1024.0

        report["total_tickets"] = count
        report["ingest_ms"] = ingest_ms
        report["db_kb"] = db_kb

        if verbose:
            print(
                f"\n=== Scaled benchmark ({count} tickets, {len(queries)} queries, "
                f"ingest={ingest_ms:.1f}ms, db={db_kb:.1f}KB, top_k={top_k}) ===\n"
            )
        report["configs"] = _run_on_db(db_path, queries, top_k=top_k, verbose=verbose)

    return report


def run_scaling_sweep(
    csv_path: str = DEFAULT_BENCH_CSV,
    queries_path: str = DEFAULT_BENCH_QUERIES,
    sizes: tuple[int, ...] = (200, 1000, 5000),
    top_k: int = 5,
) -> list[dict[str, Any]]:
    with open(queries_path, encoding="utf-8") as f:
        queries: list[dict[str, Any]] = json.load(f)

    print(f"\n=== Corpus-scaling sweep (sizes={list(sizes)}, {len(queries)} queries) ===\n")
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for size in sizes:
            sub_csv = os.path.join(tmpdir, f"bench_{size}.csv")
            sub_db = os.path.join(tmpdir, f"bench_{size}.db")
            actual = _subset_csv(csv_path, sub_csv, size)
            t0 = time.perf_counter()
            build_database(db_path=sub_db, csv_path=sub_csv, preserve_embeddings=False)
            ingest_ms = (time.perf_counter() - t0) * 1000.0
            db_kb = os.path.getsize(sub_db) / 1024.0
            valid_ids = set(range(1, actual + 1))

            cfg_res = _run_on_db(
                sub_db, queries, top_k=top_k, valid_ids=valid_ids, verbose=False
            )
            entry = {
                "size": actual,
                "ingest_ms": ingest_ms,
                "db_kb": db_kb,
                "bm25_or": cfg_res["bm25_or"]["overall"],
                "bm25_and_fallback": cfg_res["bm25_and_fallback"]["overall"],
                "bm25_auto_filter": cfg_res["bm25_auto_filter"]["overall"],
                "bm25_filter_expand": cfg_res["bm25_filter_expand"]["overall"],
            }
            rows.append(entry)
            exp = entry["bm25_filter_expand"]
            raw = entry["bm25_or"]
            print(
                f"  N={actual:5d} | ingest={ingest_ms:6.1f}ms | db={db_kb:6.1f}KB | "
                f"bm25_or(NDCG@5={raw['ndcg5']:.3f}, p50={raw['p50_ms']:.2f}ms) | "
                f"filter_expand(NDCG@5={exp['ndcg5']:.3f}, Recall@5={exp['recall5']:.3f}, "
                f"p50={exp['p50_ms']:.2f}ms, p95={exp['p95_ms']:.2f}ms)"
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the scaled slice-level BM25, filtering & query-expansion benchmark."
    )
    parser.add_argument("--csv", default=DEFAULT_BENCH_CSV, help="Path to benchmark CSV")
    parser.add_argument("--queries", default=DEFAULT_BENCH_QUERIES, help="Path to labeled queries JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff (default: 5)")
    parser.add_argument("--scaling", action="store_true", help="Also run N=200/1000/5000 scaling sweep")
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    report = run_benchmark(csv_path=args.csv, queries_path=args.queries, top_k=args.top_k)
    if args.scaling:
        report["scaling"] = run_scaling_sweep(
            csv_path=args.csv, queries_path=args.queries, top_k=args.top_k
        )
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

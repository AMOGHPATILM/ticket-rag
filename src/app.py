"""
Main entrypoint. Two modes:

  python -m src.app themes                -> negative complaint theme breakdown
  python -m src.app ask "some question"   -> retrieval + grounded answer/summary
"""
import argparse
import json
import sys

from .answer_validator import validate_answer
from .context_builder import build_context
from .db import DatabaseNotFoundError
from .hybrid_retriever import DEFAULT_RRF_K, hybrid_search
from .llm_generator import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT_SECONDS,
    OllamaConnectionError,
    OllamaModelError,
    generate_answer,
)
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
from .theme_grouper import tag_all_tickets, theme_counts


def report_themes(
    db_path: str | None = None,
    max_sentences: int = 2,
    channel: str | None = None,
    show_positive: bool = False,
    since: str | None = None,
    until: str | None = None,
) -> None:
    print("=== What are customers complaining about? (theme breakdown) ===\n")
    tagged = tag_all_tickets(db_path=db_path, channel=channel)
    if since:
        tagged = [t for t in tagged if (t.get("date") or "") >= since]
    if until:
        tagged = [t for t in tagged if (t.get("date") or "") <= until]
    complaints = [t for t in tagged if t["sentiment"] != "positive"]
    positives = [t for t in tagged if t["sentiment"] == "positive"]
    counts = theme_counts(tagged=complaints)

    printed = 0
    for theme, count in counts.items():
        if theme == "uncategorized":
            continue
        theme_tickets = [t for t in complaints if theme in t["themes"]]
        summary = extractive_summary(theme_tickets, max_sentences=max_sentences)
        print(f"--- {theme.upper()} ({count} mentions) ---")
        print(f"Summary: {summary}\n")
        printed += 1

    if printed == 0:
        print("No categorized complaint themes found.\n")

    if show_positive and positives:
        pos_summary = extractive_summary(positives, max_sentences=max_sentences)
        print(f"--- POSITIVE FEEDBACK ({len(positives)} tickets, excluded above) ---")
        print(f"Summary: {pos_summary}\n")


def ask(
    question: str,
    top_k: int = 5,
    max_sentences: int = 2,
    db_path: str | None = None,
    channel: str | None = None,
    mode: str = "bm25",
    model_name: str = DEFAULT_MODEL_NAME,
    rrf_k: int = DEFAULT_RRF_K,
    embed_fn=None,
    answer_mode: str = "extractive",
    llm_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport_fn=None,
    *,
    since: str | None = None,
    until: str | None = None,
    sentiment: str | None = None,
    bm25_mode: str = "or",
    bm25_weight: float = 1.0,
    semantic_weight: float = 1.0,
    auto_filter: bool = False,
    json_output: bool = False,
) -> None:
    effective_query = question
    extracted_constraints: dict[str, str] = {}
    if auto_filter:
        parsed = parse_constraints(question)
        effective_query = parsed["query"]
        extracted_constraints = parsed["extracted"]
        channel = channel or parsed["channel"]
        sentiment = sentiment or parsed["sentiment"]
        since = since or parsed["since"]
        until = until or parsed["until"]

    if mode == "semantic":
        results = semantic_search(
            effective_query,
            top_k=top_k,
            db_path=db_path,
            channel=channel,
            model_name=model_name,
            embed_fn=embed_fn,
            since=since,
            until=until,
            sentiment=sentiment,
        )
    elif mode == "hybrid":
        results = hybrid_search(
            effective_query,
            top_k=top_k,
            db_path=db_path,
            channel=channel,
            k=rrf_k,
            model_name=model_name,
            embed_fn=embed_fn,
            since=since,
            until=until,
            sentiment=sentiment,
            bm25_mode=bm25_mode,
            bm25_weight=bm25_weight,
            semantic_weight=semantic_weight,
        )
    else:
        results = search(
            effective_query,
            top_k=top_k,
            db_path=db_path,
            channel=channel,
            since=since,
            until=until,
            sentiment=sentiment,
            query_mode=bm25_mode,
        )

    active_filters = {
        k: v
        for k, v in (
            ("channel", channel),
            ("sentiment", sentiment),
            ("since", since),
            ("until", until),
        )
        if v is not None
    }

    if json_output:
        payload: dict = {
            "question": question,
            "effective_query": effective_query,
            "mode": mode,
            "bm25_mode": bm25_mode if mode in ("bm25", "hybrid") else None,
            "answer_mode": answer_mode,
            "filters": active_filters,
            "auto_extracted_filters": extracted_constraints,
            "results": results,
        }
        if not results:
            payload["answer"] = None
            payload["validation"] = None
        elif answer_mode == "llm":
            context = build_context(results, max_tickets=max(top_k, 1))
            generated = generate_answer(
                question,
                context,
                model=llm_model,
                base_url=ollama_url,
                timeout=timeout,
                transport_fn=transport_fn,
            )
            payload["answer"] = generated["answer"]
            payload["model"] = generated["model"]
            payload["validation"] = validate_answer(generated["answer"], context["tickets_used"])
        else:
            payload["answer"] = extractive_summary(results, max_sentences=max_sentences)
            payload["validation"] = None
        print(json.dumps(payload, indent=2))
        return

    print(f"=== Query ({mode}, answer={answer_mode}): {question!r} ===\n")
    if active_filters:
        filter_str = ", ".join(f"{k}={v}" for k, v in active_filters.items())
        source = " (auto-extracted)" if extracted_constraints else ""
        print(f"Filters{source}: {filter_str}\n")

    if not results:
        print("No relevant tickets found.")
        return

    print("Top retrieved tickets:")
    for r in results:
        if mode == "semantic":
            score_info = f"cosine={r['score']:.4f}"
        elif mode == "hybrid":
            bm25_r = r["bm25_rank"] if r["bm25_rank"] is not None else "-"
            sem_r = r["semantic_rank"] if r["semantic_rank"] is not None else "-"
            score_info = f"rrf={r['rrf_score']:.4f} | bm25_rank={bm25_r} | semantic_rank={sem_r}"
        else:
            score_info = f"bm25={r['score']:.2f}"
        print(f"  [{score_info}] #{r['ticket_id']} ({r['channel']}): {r['text']}")

    if answer_mode == "llm":
        context = build_context(results, max_tickets=max(top_k, 1))
        generated = generate_answer(
            question,
            context,
            model=llm_model,
            base_url=ollama_url,
            timeout=timeout,
            transport_fn=transport_fn,
        )
        validation = validate_answer(generated["answer"], context["tickets_used"])

        print(f"\nGenerated answer ({generated['model']}):\n  {generated['answer']}")
        cites = ", ".join(f"#{tid}" for tid in validation["cited_ids"]) or "none"
        cites_ok = "yes" if validation["citations_exist"] else "no"
        print(f"\nCitations: {cites} (exist in retrieved context: {cites_ok})")
        print(
            f"Heuristic checks: {validation['status']} "
            "(structural/heuristic checks only; does NOT verify factual grounding)"
        )
        for failure in validation["failures"]:
            print(f"  - Failure: {failure}")
        for warning in validation["warnings"]:
            print(f"  - Warning: {warning}")
    else:
        summary = extractive_summary(results, max_sentences=max_sentences)
        print(f"\nGrounded summary: {summary}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.app",
        description="Customer support ticket & review retriever and summarizer.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    themes_parser = subparsers.add_parser(
        "themes", help="Print negative complaint theme breakdown and summaries."
    )
    themes_parser.add_argument("--db", default=None, help="Path to SQLite DB file")
    themes_parser.add_argument(
        "--channel", default=None, help="Filter by channel (e.g. review, support_ticket)"
    )
    themes_parser.add_argument(
        "--since", default=None, help="Inclusive start date (YYYY-MM-DD)"
    )
    themes_parser.add_argument(
        "--until", default=None, help="Inclusive end date (YYYY-MM-DD)"
    )
    themes_parser.add_argument(
        "--max-sentences", type=int, default=2, help="Max sentences per theme summary"
    )
    themes_parser.add_argument(
        "--show-positive",
        action="store_true",
        help="Also print a separate summary of positive feedback tickets",
    )

    ask_parser = subparsers.add_parser(
        "ask", help="Search tickets and generate a grounded summary or LLM answer."
    )
    ask_parser.add_argument(
        "question", nargs="+", help="Natural-language search query"
    )
    ask_parser.add_argument("--db", default=None, help="Path to SQLite DB file")
    ask_parser.add_argument(
        "--channel", default=None, help="Filter by channel (e.g. review, support_ticket)"
    )
    ask_parser.add_argument(
        "--sentiment",
        choices=("negative", "positive", "neutral"),
        default=None,
        help="Filter by rule-based sentiment",
    )
    ask_parser.add_argument(
        "--since", default=None, help="Inclusive start date (YYYY-MM-DD)"
    )
    ask_parser.add_argument(
        "--until", default=None, help="Inclusive end date (YYYY-MM-DD)"
    )
    ask_parser.add_argument(
        "--auto-filter",
        action="store_true",
        help="Extract explicit channel/sentiment/date MUST constraints from the query",
    )
    ask_parser.add_argument(
        "--top-k", type=int, default=5, help="Number of tickets to retrieve"
    )
    ask_parser.add_argument(
        "--max-sentences", type=int, default=2, help="Max sentences in extractive summary"
    )
    ask_parser.add_argument(
        "--mode",
        choices=("bm25", "semantic", "hybrid"),
        default="bm25",
        help="Retrieval backend: 'bm25' (default), 'semantic', or 'hybrid'",
    )
    ask_parser.add_argument(
        "--bm25-mode",
        choices=("or", "and_fallback"),
        default="or",
        help="BM25 term matching mode: 'or' (default) or 'and_fallback'",
    )
    ask_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Embedding model for semantic/hybrid mode (default: {DEFAULT_MODEL_NAME})",
    )
    ask_parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"RRF smoothing constant k for hybrid mode (default: {DEFAULT_RRF_K})",
    )
    ask_parser.add_argument(
        "--bm25-weight",
        type=float,
        default=1.0,
        help="Weight for BM25 contribution in hybrid RRF (default: 1.0)",
    )
    ask_parser.add_argument(
        "--semantic-weight",
        type=float,
        default=1.0,
        help="Weight for semantic contribution in hybrid RRF (default: 1.0)",
    )
    ask_parser.add_argument(
        "--answer-mode",
        choices=("extractive", "llm"),
        default="extractive",
        help="Answer generation mode: 'extractive' (default) or 'llm' (local Ollama)",
    )
    ask_parser.add_argument(
        "--llm-model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Ollama model name when --answer-mode llm (default: {DEFAULT_OLLAMA_MODEL})",
    )
    ask_parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama base URL when --answer-mode llm (default: {DEFAULT_OLLAMA_URL})",
    )
    ask_parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Ollama request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output instead of formatted text",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "themes":
            report_themes(
                db_path=args.db,
                max_sentences=args.max_sentences,
                channel=args.channel,
                show_positive=args.show_positive,
                since=args.since,
                until=args.until,
            )
        elif args.command == "ask":
            ask(
                question=" ".join(args.question),
                top_k=args.top_k,
                max_sentences=args.max_sentences,
                db_path=args.db,
                channel=args.channel,
                mode=args.mode,
                model_name=args.model,
                rrf_k=args.rrf_k,
                answer_mode=args.answer_mode,
                llm_model=args.llm_model,
                ollama_url=args.ollama_url,
                timeout=args.timeout,
                since=args.since,
                until=args.until,
                sentiment=args.sentiment,
                bm25_mode=args.bm25_mode,
                bm25_weight=args.bm25_weight,
                semantic_weight=args.semantic_weight,
                auto_filter=args.auto_filter,
                json_output=args.json,
            )
    except (
        DatabaseNotFoundError,
        EmbeddingsNotFoundError,
        MissingDependencyError,
        SemanticModelError,
        OllamaConnectionError,
        OllamaModelError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

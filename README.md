# Customer Support Ticket & Review RAG (`ticket-rag`)

A lightweight, **stdlib-first** Retrieval-Augmented Generation pipeline built on **SQLite FTS5 BM25**, with optional **persistent local semantic embeddings (`all-MiniLM-L6-v2`)**, **weighted Reciprocal Rank Fusion (RRF)**, **deterministic MUST-constraint query filtering**, **prompt-injection-hardened local LLM generation (Ollama)**, and an **automated evaluation harness** (NDCG@5, Recall@5, latency, filter ablation, and validator F1).

## Why start vectorless (BM25) + optional hybrid?

- **Zero mandatory dependencies** — core BM25 search, rule-based theme/sentiment tagging, query constraint parsing, extractive summarization, Ollama HTTP generation, and evaluation all run on Python's standard library.
- **Interpretable & fast** — SQLite FTS5 BM25 gives sub-millisecond exact keyword retrieval (`p50 ~0.6 ms` on the sample corpus); optional MiniLM embeddings handle paraphrases; hybrid RRF fuses both inside a single SQLite file (`data/tickets.db`).
- **Production-style reliability** — atomic CSV ingestion (preserving unchanged SHA-256-matched embeddings), foreign-key enforcement, XML boundary escaping for untrusted ticket text, explicit error reporting, and a measured validator benchmark.

---

## Architecture

```text
data/tickets.csv (30 sample tickets & reviews, Aug 1-14, 2026)
        |
src/ingest.py            Validates CSV -> atomically builds tickets + tickets_fts
                         (preserves unchanged ticket_embeddings via SHA-256 text_hash)
        |
src/db.py                Dynamic path resolution (TICKET_RAG_DB/CSV), PRAGMA foreign_keys=ON
        |
src/query_router.py      Optional --auto-filter MUST constraint parser (channel/sentiment/date)
        |
        +--> src/retriever.py           SQLite FTS5 BM25 (OR or and_fallback) + filters
        +--> src/semantic_retriever.py  Optional all-MiniLM-L6-v2 BLOB embeddings + filters
        +--> src/hybrid_retriever.py    Weighted RRF over BM25 + semantic + filters
        |
        +--> themes mode --> src/theme_grouper.py -> src/summarizer.py (extractive)
        +--> ask mode    --> extractive: src/summarizer.py
                         --> llm:        src/context_builder.py (XML escape + budget)
                                      -> src/llm_generator.py   (Ollama /api/chat)
                                      -> src/answer_validator.py (hard fails vs. soft warnings)
        |
src/evaluate.py          Hit@1/3/5, MRR, NDCG@5, Recall@5, p50/p95 latency,
                         filter ablation, validator P/R/F1, JSON export
src/app.py               CLI: themes | ask (--mode, --auto-filter, --answer-mode, --json)
```

---

## Measured Benchmark Results (Current Sample Corpus)

All figures below were produced by running `python3 -m src.evaluate --mode all --bm25-mode or` directly on `data/tickets.db` (30 tickets, SQLite FTS5 BM25, stdlib-only environment):

### 1. Single-Target BM25 Retrieval (`RETRIEVAL_TEST_SET`, 6 queries)
| Hit@1 | Hit@3 | Hit@5 | MRR | NDCG@5 | p50 Latency | p95 Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4/6 (0.67) | 6/6 (1.00) | 6/6 (1.00) | 0.8056 | 0.8552 | 0.58 ms | 5.99 ms |

*Failure insight:* On `"overheating defect"`, unfiltered BM25 ranked **#24** (a *positive* praise ticket mentioning a replaced defective unit) ahead of **#9** (the actual overheating complaint).

### 2. Multi-Relevant Retrieval (`MULTI_RELEVANT_TEST_SET`, 6 queries)
| Recall@5 | Precision@5 | MRR | NDCG@5 | p50 Latency | p95 Latency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1.0000 | 0.5500 | 1.0000 | 0.9707 | 0.56 ms | 0.66 ms |

### 3. Structured MUST-Constraint Ablation (`CONSTRAINED_FILTER_TEST_SET`, 5 queries)
Inspired by production hybrid search systems that enforce hard filters before ranking:

| Configuration | Recall@5 | Precision@5 | NDCG@5 | Off-Target Rate |
| :--- | :---: | :---: | :---: | :---: |
| `raw_bm25` | 0.8500 | 0.3200 | 0.7450 | 0.68 |
| `bm25_auto_filter` | **0.9500** | **0.7500** | **0.9507** | **0.25** |

Applying `--auto-filter` (`src/query_router.py`) improved **Precision@5 by +0.43**, **NDCG@5 by +0.2057**, and cut off-target results from **68% → 25%**.

### 4. Answer Validator Evaluation (`VALIDATOR_EVAL_CASES`, 12 labeled cases)
| Metric Scope | Precision | Recall | F1 | Accuracy | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hard failures (`is_valid=False`) | 1.00 | 1.00 | 1.00 | 1.00 | TP=4, FP=0, FN=0, TN=8 |
| Any-issue flag (incl. soft warnings) | 1.00 | 1.00 | 1.00 | 1.00 | TP=9, FP=0, FN=0, TN=3 |

*Fix note:* Initial evaluation caught a false-positive soft warning on `attributed_opinion` (`F1=0.95`) caused by attribution framing words (`"one"`, `"suspected"`) being absent verbatim in the source ticket. Adding standard attribution/cardinal framing words to `_ANSWER_CONNECTOR_WORDS` eliminated that false positive (`F1=1.00`).

### 5. Scaled 200-Ticket Slice Benchmark (`python3 -m src.benchmark`)
Generated deterministically via `scripts/generate_benchmark.py` (stored separately in `data/benchmark_tickets.csv` and `data/benchmark_queries.json` so the 30-row demo dataset and existing tests stay intact).

| Config | Hit@1 | Recall@5 | Precision@5 | MRR | NDCG@5 | Off-Target | p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_or` | 0.762 | 0.762 | 0.152 | 0.762 | 0.762 | 0.848 | 0.68 / 0.80 ms |
| `bm25_and_fallback` | 0.762 | 0.762 | 0.152 | 0.762 | 0.762 | 0.848 | 1.02 / 1.25 ms |
| `bm25_auto_filter` | **1.000** | **0.933** | **0.359** | **1.000** | **0.947** | **0.641** | 1.07 / 2.07 ms |

**Slice-level insight (`bm25_auto_filter`):**
- `exact_code` (n=7, SKU/ERR/ORD/INV): **Hit@1 = 1.000**, **NDCG@5 = 1.000** (BM25's sweet spot).
- `constrained` (n=6, channel/sentiment/date): jumped from `bm25_or` **Hit@1 = 0.500 → 1.000**, **Precision@5 = 0.100 → 0.489**, **NDCG@5 = 0.500 → 1.000**.
- `category_multi` (n=2): jumped from **Hit@1 = 0.000 → 1.000** and **Precision@5 = 0.000 → 1.000** (`off_target = 0.000`), while **Recall@5 = 0.300** honestly exposes pure BM25's lexical gap when a user asks `"about billing"` and tickets say `"invoice"`, `"charged"`, or `"refund"` — motivating query expansion / hybrid semantic retrieval.

---

## Quickstart

### 1. Core BM25 Path (Python stdlib only)

```bash
python3 -m src.ingest                                              # build SQLite + FTS5 (preserves unchanged embeddings)
python3 -m src.app themes --show-positive                          # complaint breakdown + optional praise section
python3 -m src.app themes --since 2026-08-08 --until 2026-08-14    # date-bounded themes
python3 -m src.app ask "package arrived late"                      # default BM25 + extractive summary
python3 -m src.app ask "negative reviews about overheating defect" --auto-filter --json
python3 -m src.evaluate --mode all --strict --json-out eval.json   # full 30-row eval + JSON report
python3 scripts/generate_benchmark.py && python3 -m src.benchmark  # 200-ticket slice benchmark
```

Useful CLI flags on `ask`:
- `--channel review|support_ticket`
- `--sentiment negative|positive|neutral`
- `--since YYYY-MM-DD` / `--until YYYY-MM-DD`
- `--auto-filter` — parse explicit channel/sentiment/date MUST constraints from the query
- `--bm25-mode or|and_fallback` — try strict AND matches first before backfilling with OR
- `--mode bm25|semantic|hybrid`, `--rrf-k 60`, `--bm25-weight 1.0`, `--semantic-weight 1.0`
- `--answer-mode extractive|llm` (with `--llm-model phi3:latest`, `--ollama-url http://127.0.0.1:11434`)
- `--json` — machine-readable output

### 2. Optional Semantic & Hybrid RRF Paths

```bash
pip install -e ".[semantic]"
python3 -m src.semantic_retriever --build
python3 -m src.app ask "device gets too hot" --mode semantic
python3 -m src.app ask "device gets too hot" --mode hybrid --bm25-weight 1.0 --semantic-weight 1.0
python3 -m src.evaluate --mode compare
```

### 3. Optional Local LLM Answering (Ollama)

```bash
ollama pull phi3:latest
python3 -m src.app ask "Why does the unit overheat?" --mode hybrid --answer-mode llm
```

For Anthropic summarization via `src/summarizer.py::llm_summary()`, install `pip install -e ".[llm]"` and set `ANTHROPIC_API_KEY`. `llm_summary()` reuses `context_builder.build_context()` for XML boundary escaping and length budgeting.

---

## Running Tests & CI

```bash
python3 -m unittest discover -s tests -v
```

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs all stdlib unit tests, `python -m src.evaluate --mode all --strict`, and `python -m src.benchmark` on Python 3.10 and 3.12.
- *Note:* `tests/test_hybrid_retriever.py`, `tests/test_semantic_retriever.py`, and `tests/test_phase3_llm.py` import `numpy` and require `pip install -e ".[semantic]"`. All other test modules run purely on the Python standard library.

---

## Environment Variables & Limitations

- `TICKET_RAG_DB` / `TICKET_RAG_CSV` — override default SQLite DB and CSV paths dynamically.
- `OLLAMA_HOST` — override local Ollama endpoint (`http://127.0.0.1:11434`).
- `ANTHROPIC_API_KEY` — required only if calling `src.summarizer.llm_summary()`.
- **Known limitations:** The bundled dataset is a small 30-row demo corpus, so `and_fallback` and `or` produce identical rankings on the current test suite; sentiment/theme tagging is rule-based (high interpretability, lower recall on novel phrasing); and `answer_validator.py` combines structural hard checks with heuristic soft diagnostics rather than claiming full semantic fact verification.

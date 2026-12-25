import contextlib
import io
import math
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from src import app, evaluate, ingest
from src.db import DEFAULT_CSV_PATH, DatabaseNotFoundError, get_connection
from src.semantic_retriever import (
    DEFAULT_MODEL_NAME,
    EmbeddingsNotFoundError,
    MissingDependencyError,
    _MODEL_CACHE,
    semantic_search,
    sync_embeddings,
)


def _deterministic_mock_embed(texts: list[str]) -> np.ndarray:
    """Offline 4-D mock embedder mapping billing/delivery/defect/positive cues."""
    vectors = []
    for text in texts:
        t = text.lower()
        billing = 1.0 if any(w in t for w in ("refund", "charged", "billed", "invoice", "fee", "card")) else 0.0
        delivery = 1.0 if any(w in t for w in ("package", "delivery", "shipping", "tracking", "courier", "rain", "wet")) else 0.0
        defect = 1.0 if any(w in t for w in ("defect", "defective", "overheat", "hot", "broken", "power", "turn on", "loose")) else 0.0
        positive = 1.0 if any(w in t for w in ("great", "excellent", "happy", "responsive", "solid")) else 0.0
        vec = np.array([billing, delivery, defect, positive], dtype=np.float32)
        if np.linalg.norm(vec) == 0.0:
            vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        vec = vec / np.linalg.norm(vec)
        vectors.append(vec)
    return np.vstack(vectors)


class TestSemanticRetriever(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "tickets.db")
        self.csv_path = os.path.join(self._tmpdir.name, "tickets.csv")
        with open(self.csv_path, "w", encoding="utf-8") as f:
            f.write(
                "ticket_id,date,channel,text\n"
                "1,2026-08-01,review,Charged twice on my card and waiting for refund\n"
                "2,2026-08-02,support_ticket,Package arrived late with no tracking update\n"
                "3,2026-08-03,review,Device gets very hot and defective after use\n"
                "4,2026-08-04,support_ticket,Invoice billing fee looks wrong on my card\n"
            )
        ingest.build_database(db_path=self.db_path, csv_path=self.csv_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_similarity_ranking_and_exact_cosine_scores(self):
        # Craft exact orthogonal/angled 3-D vectors to verify cosine scores directly.
        mapping = {
            "Charged twice on my card and waiting for refund": [1.0, 0.0, 0.0],
            "Package arrived late with no tracking update": [0.0, 1.0, 0.0],
            "Device gets very hot and defective after use": [0.6, 0.8, 0.0],
            "Invoice billing fee looks wrong on my card": [0.8, 0.6, 0.0],
            "billing query": [1.0, 0.0, 0.0],
        }
        embed_fn = lambda texts: np.array([mapping[t] for t in texts], dtype=np.float32)

        sync_embeddings(db_path=self.db_path, embed_fn=embed_fn)
        results = semantic_search(
            "billing query", top_k=4, db_path=self.db_path, embed_fn=embed_fn
        )

        self.assertEqual([r["ticket_id"] for r in results], [1, 4, 3, 2])
        self.assertAlmostEqual(results[0]["score"], 1.0, places=5)
        self.assertAlmostEqual(results[1]["score"], 0.8, places=5)
        self.assertAlmostEqual(results[2]["score"], 0.6, places=5)
        self.assertAlmostEqual(results[3]["score"], 0.0, places=5)

    def test_top_k_and_channel_filtering(self):
        sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)

        top2 = semantic_search(
            "refund card", top_k=2, db_path=self.db_path, embed_fn=_deterministic_mock_embed
        )
        self.assertEqual(len(top2), 2)

        support_only = semantic_search(
            "refund card",
            top_k=5,
            db_path=self.db_path,
            channel="support_ticket",
            embed_fn=_deterministic_mock_embed,
        )
        self.assertTrue(len(support_only) > 0)
        self.assertTrue(all(r["channel"] == "support_ticket" for r in support_only))

        self.assertEqual(
            semantic_search("refund", top_k=0, db_path=self.db_path, embed_fn=_deterministic_mock_embed),
            [],
        )

    def test_empty_and_whitespace_queries_return_empty(self):
        sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)
        for q in ("", "   ", "\n\t"):
            self.assertEqual(
                semantic_search(q, db_path=self.db_path, embed_fn=_deterministic_mock_embed),
                [],
            )

    def test_incremental_indexing_reuses_unchanged_and_reembeds_modified(self):
        calls: list[list[str]] = []

        def tracked_embed(texts: list[str]) -> np.ndarray:
            calls.append(list(texts))
            return _deterministic_mock_embed(texts)

        stats1 = sync_embeddings(db_path=self.db_path, embed_fn=tracked_embed)
        self.assertEqual(stats1, {"total_tickets": 4, "encoded": 4, "reused": 0, "removed": 0})
        self.assertEqual(len(calls), 1)

        # Second build with unchanged tickets must NOT re-encode anything.
        stats2 = sync_embeddings(db_path=self.db_path, embed_fn=tracked_embed)
        self.assertEqual(stats2, {"total_tickets": 4, "encoded": 0, "reused": 4, "removed": 0})
        self.assertEqual(len(calls), 1)

        # Modify ticket #2 text, add ticket #5, delete ticket #4 directly to test incremental sync.
        with get_connection(self.db_path) as conn:
            with conn:
                conn.execute("UPDATE tickets SET text = ? WHERE ticket_id = 2", ("Updated defective switch",))
                conn.execute("DELETE FROM tickets WHERE ticket_id = 4")
                conn.execute(
                    "INSERT INTO tickets (ticket_id, date, channel, text) VALUES (?, ?, ?, ?)",
                    (5, "2026-08-05", "review", "New delivery delay issue"),
                )

        stats3 = sync_embeddings(db_path=self.db_path, embed_fn=tracked_embed)
        self.assertEqual(stats3, {"total_tickets": 4, "encoded": 2, "reused": 2, "removed": 1})
        self.assertEqual(len(calls), 2)
        self.assertEqual(set(calls[1]), {"Updated defective switch", "New delivery delay issue"})

    def test_corrupt_embedding_and_invalid_dimensions_recovery(self):
        sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)

        # Corrupt ticket #1 BLOB with wrong byte length, ticket #2 with NaN, ticket #3 with wrong dim.
        nan_blob = np.array([math.nan, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        wrong_dim_blob = np.array([1.0, 0.0], dtype=np.float32).tobytes()
        with get_connection(self.db_path) as conn:
            with conn:
                conn.execute(
                    "UPDATE ticket_embeddings SET embedding = ? WHERE ticket_id = 1",
                    (b"bad",),
                )
                conn.execute(
                    "UPDATE ticket_embeddings SET embedding = ? WHERE ticket_id = 2",
                    (nan_blob,),
                )
                conn.execute(
                    "UPDATE ticket_embeddings SET dim = 2, embedding = ? WHERE ticket_id = 3",
                    (wrong_dim_blob,),
                )

        # Querying before rebuild skips corrupt/mismatched rows without crashing or NaN scores.
        partial = semantic_search(
            "invoice card", top_k=5, db_path=self.db_path, embed_fn=_deterministic_mock_embed
        )
        self.assertEqual([r["ticket_id"] for r in partial], [4])
        self.assertTrue(math.isfinite(partial[0]["score"]))

        # Running sync_embeddings recovers the 3 damaged rows while reusing #4.
        stats = sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)
        self.assertEqual(stats["encoded"], 3)
        self.assertEqual(stats["reused"], 1)

        recovered = semantic_search(
            "refund card", top_k=5, db_path=self.db_path, embed_fn=_deterministic_mock_embed
        )
        self.assertEqual(len(recovered), 4)

    def test_missing_database_and_missing_embeddings_errors(self):
        missing = os.path.join(self._tmpdir.name, "missing.db")
        with self.assertRaises(DatabaseNotFoundError):
            semantic_search("refund", db_path=missing, embed_fn=_deterministic_mock_embed)
        self.assertFalse(os.path.exists(missing))

        # DB exists, but ticket_embeddings table not built yet.
        with self.assertRaises(EmbeddingsNotFoundError):
            semantic_search("refund", db_path=self.db_path, embed_fn=_deterministic_mock_embed)

    def test_missing_optional_dependencies_raise_clear_error(self):
        with mock.patch.dict(sys.modules, {"numpy": None}):
            with self.assertRaises(MissingDependencyError):
                semantic_search("refund", db_path=self.db_path)

        # Clear model cache to force sentence_transformers import path.
        _MODEL_CACHE.pop("__fake_missing_model__", None)
        with mock.patch.dict(sys.modules, {"sentence_transformers": None}):
            with self.assertRaises(MissingDependencyError):
                sync_embeddings(db_path=self.db_path, model_name="__fake_missing_model__")

    def test_transaction_safety_on_encoding_failure(self):
        sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)

        # Modify ticket #1 and trigger an encoder crash during sync.
        with get_connection(self.db_path) as conn:
            with conn:
                conn.execute("UPDATE tickets SET text = ? WHERE ticket_id = 1", ("New text",))

        def failing_embed(texts):
            raise RuntimeError("Simulated encoder crash")

        with self.assertRaises(RuntimeError):
            sync_embeddings(db_path=self.db_path, embed_fn=failing_embed)

        # Existing valid embeddings for other tickets remain intact in SQLite.
        with get_connection(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM ticket_embeddings").fetchone()[0]
        self.assertEqual(count, 4)

    def test_cli_semantic_mode_and_bm25_default_isolation(self):
        sync_embeddings(db_path=self.db_path, embed_fn=_deterministic_mock_embed)

        # Missing embeddings error cleanly in CLI when requesting unbuilt model.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_err = app.main(
                ["ask", "refund", "--mode", "semantic", "--model", "unbuilt-model", "--db", self.db_path]
            )
        self.assertEqual(rc_err, 1)
        self.assertIn("No embeddings found", err.getvalue())

        # Semantic ask via app.ask with mocked embed_fn prints cosine label (not bm25).
        out_sem = io.StringIO()
        with contextlib.redirect_stdout(out_sem):
            app.ask(
                "refund on card",
                db_path=self.db_path,
                mode="semantic",
                embed_fn=_deterministic_mock_embed,
            )
        self.assertIn("cosine=", out_sem.getvalue())
        self.assertNotIn("bm25=", out_sem.getvalue())

        # CLI --mode semantic via mocked semantic_search.
        with mock.patch("src.app.semantic_search", return_value=[
            {"ticket_id": 1, "date": "2026-08-01", "channel": "review", "text": "Charged twice", "score": 0.9123}
        ]):
            cli_out = io.StringIO()
            with contextlib.redirect_stdout(cli_out):
                rc_cli = app.main(["ask", "billed twice", "--mode", "semantic", "--db", self.db_path])
        self.assertEqual(rc_cli, 0)
        self.assertIn("[cosine=0.9123]", cli_out.getvalue())

        # Default BM25 CLI never invokes semantic_search and prints bm25 label.
        with mock.patch("src.app.semantic_search", side_effect=AssertionError("Should not run semantic")):
            out_bm25 = io.StringIO()
            with contextlib.redirect_stdout(out_bm25):
                rc_bm25 = app.main(["ask", "refund", "--db", self.db_path])
        self.assertEqual(rc_bm25, 0)
        self.assertIn("[bm25=", out_bm25.getvalue())

    def test_evaluate_semantic_mode_metrics_with_mock(self):
        full_db = os.path.join(self._tmpdir.name, "full.db")
        ingest.build_database(db_path=full_db, csv_path=DEFAULT_CSV_PATH)
        sync_embeddings(db_path=full_db, embed_fn=_deterministic_mock_embed)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hits, total = evaluate.evaluate_retrieval(
                db_path=full_db,
                mode="semantic",
                model_name=DEFAULT_MODEL_NAME,
                embed_fn=_deterministic_mock_embed,
            )
        text = out.getvalue()
        self.assertEqual(total, len(evaluate.SEMANTIC_PARAPHRASE_TEST_SET))
        self.assertGreaterEqual(hits, 0)
        self.assertIn("Hit@1:", text)
        self.assertIn("Hit@3:", text)
        self.assertIn("Hit@5:", text)
        self.assertIn("MRR:", text)


if __name__ == "__main__":
    unittest.main()

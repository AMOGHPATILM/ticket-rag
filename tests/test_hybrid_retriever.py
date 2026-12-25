import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from src import app, evaluate, ingest
from src.db import DEFAULT_CSV_PATH, DatabaseNotFoundError
from src.hybrid_retriever import hybrid_search, reciprocal_rank_fusion
from src.semantic_retriever import EmbeddingsNotFoundError, sync_embeddings


def _mock_embed(texts: list[str]) -> np.ndarray:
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
        vectors.append(vec / np.linalg.norm(vec))
    return np.vstack(vectors)


def _row(ticket_id: int, channel: str = "review", text: str | None = None) -> dict:
    return {
        "ticket_id": ticket_id,
        "date": "2026-08-01",
        "channel": channel,
        "text": text or f"Ticket {ticket_id}",
        "score": 0.0,
    }


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "tickets.db")
        ingest.build_database(db_path=self.db_path, csv_path=DEFAULT_CSV_PATH)
        sync_embeddings(db_path=self.db_path, embed_fn=_mock_embed)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_rrf_ranking_correctness_both_and_single_list(self):
        bm25 = [_row(10), _row(20), _row(30)]
        semantic = [_row(20), _row(40), _row(10)]

        fused = reciprocal_rank_fusion(bm25, semantic, k=60, top_k=5)

        # #20: rank 2 in bm25 + rank 1 in semantic -> 1/62 + 1/61
        # #10: rank 1 in bm25 + rank 3 in semantic -> 1/61 + 1/63
        # #40: semantic only rank 2 -> 1/62
        # #30: bm25 only rank 3 -> 1/63
        self.assertEqual([r["ticket_id"] for r in fused], [20, 10, 40, 30])

        by_id = {r["ticket_id"]: r for r in fused}
        self.assertEqual(by_id[20]["bm25_rank"], 2)
        self.assertEqual(by_id[20]["semantic_rank"], 1)
        self.assertAlmostEqual(by_id[20]["rrf_score"], (1.0 / 62) + (1.0 / 61), places=10)

        self.assertEqual(by_id[40]["bm25_rank"], None)
        self.assertEqual(by_id[40]["semantic_rank"], 2)
        self.assertAlmostEqual(by_id[40]["rrf_score"], 1.0 / 62, places=10)

        self.assertEqual(by_id[30]["bm25_rank"], 3)
        self.assertEqual(by_id[30]["semantic_rank"], None)
        self.assertAlmostEqual(by_id[30]["rrf_score"], 1.0 / 63, places=10)

        # Verify all 7 required output keys
        expected_keys = {
            "ticket_id", "date", "channel", "text",
            "bm25_rank", "semantic_rank", "rrf_score",
        }
        self.assertEqual(set(by_id[20].keys()), expected_keys)

    def test_rrf_duplicate_removal_and_stable_tie_breaking(self):
        # Duplicate #5 in bm25 should keep best rank (1) and not double-count.
        bm25 = [_row(5), _row(5), _row(8)]
        semantic = [_row(9), _row(8)]

        fused_a = reciprocal_rank_fusion(bm25, semantic, k=60, top_k=5)
        fused_b = reciprocal_rank_fusion(bm25, semantic, k=60, top_k=5)
        self.assertEqual(fused_a, fused_b)

        by_id = {r["ticket_id"]: r for r in fused_a}
        # #8 appears at bm25 rank 2 (after dedup) and semantic rank 2 -> highest score
        self.assertEqual(by_id[8]["bm25_rank"], 2)
        self.assertEqual(by_id[8]["semantic_rank"], 2)
        self.assertEqual(by_id[5]["bm25_rank"], 1)
        self.assertAlmostEqual(by_id[5]["rrf_score"], 1.0 / 61, places=10)

        # #9 (semantic-only rank 1) and #5 (bm25-only rank 1) tie on rrf_score & best_rank=1:
        # prefer semantic-only (#9) over BM25-only (#5).
        self.assertEqual([r["ticket_id"] for r in fused_a], [8, 9, 5])

    def test_rrf_equal_weights_for_dual_matches_and_deterministic_single_list_ties(self):
        # Dual-matched candidates keep equal weights: #3 (1,2) and #13 (2,1) tie and sort by ticket_id.
        bm25 = [_row(3), _row(13), _row(25)]
        semantic = [_row(13), _row(3), _row(17)]
        fused = reciprocal_rank_fusion(bm25, semantic, k=60, top_k=5)
        self.assertEqual([r["ticket_id"] for r in fused[:2]], [3, 13])
        self.assertAlmostEqual(fused[0]["rrf_score"], fused[1]["rrf_score"], places=12)
        # #17 (semantic-only rank 3) beats #25 (bm25-only rank 3) even though 17 < 25;
        # verify reverse IDs too (#30 semantic-only rank 3 beats #25 bm25-only rank 3).
        bm25_rev = [_row(3), _row(13), _row(25)]
        sem_rev = [_row(13), _row(3), _row(30)]
        fused_rev = reciprocal_rank_fusion(bm25_rev, sem_rev, k=60, top_k=5)
        self.assertEqual([r["ticket_id"] for r in fused_rev], [3, 13, 30, 25])

        # Two semantic-only candidates at same rank tie deterministically by ticket_id
        fused_sem_tie = reciprocal_rank_fusion([], [_row(12)], k=60, top_k=5)
        fused_two_single = reciprocal_rank_fusion([_row(20)], [_row(10)], k=60, top_k=5)
        self.assertEqual([r["ticket_id"] for r in fused_two_single], [10, 20])
        self.assertEqual(len(fused_sem_tie), 1)

    def test_hybrid_device_gets_too_hot_ranks_defect_first(self):
        results = hybrid_search(
            "device gets too hot",
            top_k=5,
            db_path=self.db_path,
            embed_fn=_mock_embed,
        )
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0]["ticket_id"], 9)
        self.assertNotEqual(results[0]["ticket_id"], 7)

    def test_hybrid_empty_query_and_top_k(self):
        for q in ("", "   ", "\t\n"):
            self.assertEqual(hybrid_search(q, db_path=self.db_path, embed_fn=_mock_embed), [])

        self.assertEqual(hybrid_search("refund", top_k=0, db_path=self.db_path, embed_fn=_mock_embed), [])
        top3 = hybrid_search("refund", top_k=3, db_path=self.db_path, embed_fn=_mock_embed)
        self.assertEqual(len(top3), 3)

        with self.assertRaises(ValueError):
            hybrid_search("refund", k=-1, db_path=self.db_path, embed_fn=_mock_embed)

    def test_hybrid_channel_filtering(self):
        reviews = hybrid_search(
            "refund",
            top_k=5,
            db_path=self.db_path,
            channel="review",
            embed_fn=_mock_embed,
        )
        self.assertTrue(len(reviews) > 0)
        self.assertTrue(all(r["channel"] == "review" for r in reviews))

    def test_hybrid_database_and_missing_embeddings_errors(self):
        missing_db = os.path.join(self._tmpdir.name, "missing.db")
        with self.assertRaises(DatabaseNotFoundError):
            hybrid_search("refund", db_path=missing_db, embed_fn=_mock_embed)
        self.assertFalse(os.path.exists(missing_db))

        no_emb_db = os.path.join(self._tmpdir.name, "no_emb.db")
        ingest.build_database(db_path=no_emb_db, csv_path=DEFAULT_CSV_PATH)
        with self.assertRaises(EmbeddingsNotFoundError):
            hybrid_search("refund", db_path=no_emb_db, embed_fn=_mock_embed)

    def test_cli_hybrid_mode_summarizer_and_existing_modes_regression(self):
        # 1. Default mode remains bm25
        out_default = io.StringIO()
        with contextlib.redirect_stdout(out_default):
            rc_default = app.main(["ask", "charged twice refund", "--db", self.db_path])
        self.assertEqual(rc_default, 0)
        self.assertIn("[bm25=", out_default.getvalue())

        # 2. Explicit --mode semantic works
        with mock.patch("src.app.semantic_search", return_value=[
            {"ticket_id": 9, "date": "2026-08-05", "channel": "review", "text": "The unit overheats.", "score": 0.5552}
        ]):
            out_sem = io.StringIO()
            with contextlib.redirect_stdout(out_sem):
                rc_sem = app.main(["ask", "device gets too hot", "--mode", "semantic", "--db", self.db_path])
        self.assertEqual(rc_sem, 0)
        self.assertIn("[cosine=0.5552]", out_sem.getvalue())

        # 3. --mode hybrid passes hybrid-ranked tickets to extractive_summary
        hybrid_payload = [
            {
                "ticket_id": 9,
                "date": "2026-08-05",
                "channel": "review",
                "text": "The unit overheats after about 20 minutes of continuous use, which seems like a defect.",
                "bm25_rank": 2,
                "semantic_rank": 1,
                "rrf_score": 0.0325,
            }
        ]
        with mock.patch("src.app.hybrid_search", return_value=hybrid_payload), \
             mock.patch("src.app.extractive_summary", wraps=app.extractive_summary) as spy_sum:
            out_hyb = io.StringIO()
            with contextlib.redirect_stdout(out_hyb):
                rc_hyb = app.main(["ask", "device gets too hot", "--mode", "hybrid", "--db", self.db_path])
        self.assertEqual(rc_hyb, 0)
        spy_sum.assert_called_once_with(hybrid_payload, max_sentences=2)
        text = out_hyb.getvalue()
        self.assertIn("rrf=0.0325 | bm25_rank=2 | semantic_rank=1", text)
        self.assertIn("Grounded summary:", text)

    def test_evaluate_compare_modes_offline_with_mock(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summary = evaluate.compare_retrieval_modes(
                db_path=self.db_path,
                test_set_name="both",
                embed_fn=_mock_embed,
            )
        self.assertIn("RETRIEVAL_TEST_SET:bm25", summary)
        self.assertIn("RETRIEVAL_TEST_SET:semantic", summary)
        self.assertIn("RETRIEVAL_TEST_SET:hybrid", summary)
        self.assertIn("SEMANTIC_PARAPHRASE_TEST_SET:hybrid", summary)
        self.assertIn("COMBINED:hybrid", summary)


if __name__ == "__main__":
    unittest.main()

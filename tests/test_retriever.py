import os
import tempfile
import unittest

from src.db import DEFAULT_CSV_PATH, DatabaseNotFoundError
from src.evaluate import RETRIEVAL_TEST_SET
from src.ingest import build_database
from src.retriever import _to_or_query, search


class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls._tmpdir.name, "tickets.db")
        build_database(db_path=cls.db_path, csv_path=DEFAULT_CSV_PATH)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_empty_whitespace_and_punctuation_queries_do_not_crash(self):
        for bad_query in ("", "   ", "\t\n", "???", "!!! --- ...", "''\"\""):
            self.assertEqual(_to_or_query(bad_query), "")
            self.assertEqual(search(bad_query, db_path=self.db_path), [])

    def test_stopword_filtering_and_fallback(self):
        # Stopwords stripped when meaningful terms exist
        self.assertEqual(_to_or_query("package no tracking"), '"package" OR "tracking"')
        # All-stopword query falls back to quoting the raw alphanumeric tokens safely
        self.assertEqual(_to_or_query("no not"), '"no" OR "not"')

    def test_targeted_stopwords_filtered_and_all_preserved(self):
        added_stopwords = (
            "too", "very", "just", "also", "really",
            "get", "gets", "getting", "got", "while", "during",
        )
        for sw in added_stopwords:
            self.assertEqual(
                _to_or_query(f"refund {sw}"),
                '"refund"',
                f"Expected stopword {sw!r} to be stripped",
            )
        # Preserve "all" as experiments showed stripping it hurts valid matches
        self.assertEqual(_to_or_query("power on at all"), '"power" OR "all"')

    def test_device_gets_too_hot_avoids_too_noise(self):
        self.assertEqual(_to_or_query("device gets too hot"), '"device" OR "hot"')
        results = search("device gets too hot", top_k=5, db_path=self.db_path)
        self.assertNotIn(7, [r["ticket_id"] for r in results])

    def test_fts5_reserved_words_safe(self):
        results = search("AND OR NOT", top_k=5, db_path=self.db_path)
        self.assertIsInstance(results, list)

    def test_retrieval_benchmark_queries(self):
        for query, expected_id in RETRIEVAL_TEST_SET:
            results = search(query, top_k=5, db_path=self.db_path)
            found_ids = [r["ticket_id"] for r in results]
            self.assertIn(expected_id, found_ids, f"Query {query!r} missed #{expected_id}")

    def test_channel_filter_and_top_k_bounds(self):
        reviews_only = search("refund", top_k=5, db_path=self.db_path, channel="review")
        self.assertTrue(all(r["channel"] == "review" for r in reviews_only))
        self.assertEqual(search("refund", top_k=0, db_path=self.db_path), [])

    def test_search_missing_db_raises_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "missing.db")
            with self.assertRaises(DatabaseNotFoundError):
                search("refund", db_path=missing)
            self.assertFalse(os.path.exists(missing))


if __name__ == "__main__":
    unittest.main()

import csv
import os
import tempfile
import unittest

from src.db import DEFAULT_CSV_PATH
from src.ingest import build_database
from src.theme_grouper import classify, classify_sentiment, tag_all_tickets, theme_counts


class TestThemeAndSentiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls._tmpdir.name, "tickets.db")
        build_database(db_path=cls.db_path, csv_path=DEFAULT_CSV_PATH)
        with open(DEFAULT_CSV_PATH, encoding="utf-8") as f:
            cls.rows = {int(r["ticket_id"]): r["text"] for r in csv.DictReader(f)}

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_no_substring_false_positive_for_fee_in_feels(self):
        # Ticket #3: "The switch inside feels loose and doesn't click properly."
        themes = classify(self.rows[3])
        self.assertNotIn("billing", themes)
        self.assertIn("product_defect", themes)

    def test_missing_product_defect_and_wrong_item_classified(self):
        # Ticket #6: missing pin and doesn't fit -> product_defect (not uncategorized)
        self.assertIn("product_defect", classify(self.rows[6]))
        # Ticket #17: failed / defective -> product_defect
        self.assertIn("product_defect", classify(self.rows[17]))
        # Ticket #28: refund + doesn't match description / different model
        themes_28 = classify(self.rows[28])
        self.assertIn("billing", themes_28)
        self.assertIn("wrong_item", themes_28)

    def test_sentiment_separated_from_topics(self):
        # Positive tickets including resolved defects & fast shipping
        for tid in (7, 11, 15, 19, 24, 27):
            self.assertEqual(
                classify_sentiment(self.rows[tid]),
                "positive",
                f"Expected ticket #{tid} to be positive: {self.rows[tid]!r}",
            )
        # Sample negative complaints across billing, delivery, defect, wrong_item
        for tid in (1, 2, 3, 6, 9, 10, 18, 22, 28, 30):
            self.assertEqual(
                classify_sentiment(self.rows[tid]),
                "negative",
                f"Expected ticket #{tid} to be negative: {self.rows[tid]!r}",
            )

    def test_positive_tickets_excluded_when_filtering_negative_complaints(self):
        complaints = tag_all_tickets(db_path=self.db_path, sentiment="negative")
        complaint_ids = {t["ticket_id"] for t in complaints}
        for positive_id in (7, 11, 15, 19, 24, 27):
            self.assertNotIn(positive_id, complaint_ids)

        counts = theme_counts(tagged=complaints)
        self.assertNotIn("positive_experience", counts)
        self.assertNotIn("uncategorized", counts)


if __name__ == "__main__":
    unittest.main()

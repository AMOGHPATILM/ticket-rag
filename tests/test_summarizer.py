import unittest

from src.summarizer import extractive_summary


class TestSummarizer(unittest.TestCase):
    def test_empty_input_and_zero_sentences(self):
        self.assertEqual(extractive_summary([]), "")
        self.assertEqual(extractive_summary([{"text": "Hello world."}], max_sentences=0), "")

    def test_deduplicates_identical_sentences(self):
        tickets = [
            {"ticket_id": 1, "text": "Refund delayed for 10 days. Refund delayed for 10 days."},
            {"ticket_id": 2, "text": "Refund delayed for 10 days."},
        ]
        summary = extractive_summary(tickets, max_sentences=3)
        self.assertEqual(summary, "Refund delayed for 10 days.")

    def test_prefers_ticket_diversity_and_substantive_sentences(self):
        tickets = [
            {
                "ticket_id": 1,
                "text": "My package was delayed at customs for 5 days. Tracking never updated once.",
            },
            {
                "ticket_id": 2,
                "text": "Great experience. Tracking showed delivered but package never arrived at my door.",
            },
        ]
        summary = extractive_summary(tickets, max_sentences=2)
        self.assertNotIn("Great experience.", summary)
        self.assertEqual(len(summary.split(". ")) if ". " in summary else 1, 2)


if __name__ == "__main__":
    unittest.main()

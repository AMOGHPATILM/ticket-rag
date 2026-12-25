import os
import tempfile
import unittest

from src.db import DEFAULT_CSV_PATH, DatabaseNotFoundError, get_connection
from src.ingest import build_database


class TestIngestAndDatabaseSafety(unittest.TestCase):
    def test_build_database_from_sample_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "tickets.db")
            count = build_database(db_path=db_path, csv_path=DEFAULT_CSV_PATH)
            self.assertEqual(count, 30)
            self.assertTrue(os.path.exists(db_path))

            with get_connection(db_path) as conn:
                total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
                fts_total = conn.execute("SELECT COUNT(*) FROM tickets_fts").fetchone()[0]
            self.assertEqual(total, 30)
            self.assertEqual(fts_total, 30)

    def test_failed_ingestion_preserves_existing_database(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "tickets.db")
            build_database(db_path=db_path, csv_path=DEFAULT_CSV_PATH)
            original_size = os.path.getsize(db_path)

            bad_csv = os.path.join(tmpdir, "bad.csv")
            with open(bad_csv, "w", encoding="utf-8") as f:
                f.write("ticket_id,date,channel,text\nnot_an_int,2026-08-01,review,Broken\n")

            with self.assertRaises(ValueError):
                build_database(db_path=db_path, csv_path=bad_csv)

            # Original database remains intact and valid.
            self.assertEqual(os.path.getsize(db_path), original_size)
            with get_connection(db_path) as conn:
                total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            self.assertEqual(total, 30)

            # No leftover .tmp files in directory.
            leftovers = [name for name in os.listdir(tmpdir) if name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_duplicate_ticket_id_fails_safely(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "tickets.db")
            dup_csv = os.path.join(tmpdir, "dup.csv")
            with open(dup_csv, "w", encoding="utf-8") as f:
                f.write(
                    "ticket_id,date,channel,text\n"
                    "1,2026-08-01,review,First row\n"
                    "1,2026-08-02,review,Duplicate row\n"
                )
            with self.assertRaises(ValueError):
                build_database(db_path=db_path, csv_path=dup_csv)
            self.assertFalse(os.path.exists(db_path))

    def test_missing_database_raises_without_creating_blank_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_db = os.path.join(tmpdir, "nonexistent.db")
            with self.assertRaises(DatabaseNotFoundError):
                with get_connection(missing_db):
                    pass
            self.assertFalse(os.path.exists(missing_db))

    def test_empty_file_raises_database_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_db = os.path.join(tmpdir, "empty.db")
            with open(empty_db, "wb"):
                pass
            with self.assertRaises(DatabaseNotFoundError):
                with get_connection(empty_db):
                    pass


if __name__ == "__main__":
    unittest.main()

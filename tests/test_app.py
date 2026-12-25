import contextlib
import io
import os
import tempfile
import unittest

from src import app, evaluate, ingest
from src.db import DEFAULT_CSV_PATH


class TestCLIAndEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls._tmpdir.name, "tickets.db")
        ingest.build_database(db_path=cls.db_path, csv_path=DEFAULT_CSV_PATH)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_cli_themes_excludes_positive_praise(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = app.main(["themes", "--db", self.db_path])
        output = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("BILLING", output)
        self.assertIn("DELIVERY", output)
        self.assertIn("PRODUCT_DEFECT", output)
        self.assertIn("WRONG_ITEM", output)
        self.assertNotIn("Great support team", output)
        self.assertNotIn("Fast shipping too", output)

    def test_cli_ask_normal_and_punctuation_queries(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = app.main(["ask", "charged twice refund", "--db", self.db_path])
        self.assertEqual(rc, 0)
        self.assertIn("#1", buf.getvalue())

        buf_punct = io.StringIO()
        with contextlib.redirect_stdout(buf_punct):
            rc_punct = app.main(["ask", "???", "--db", self.db_path])
        self.assertEqual(rc_punct, 0)
        self.assertIn("No relevant tickets found.", buf_punct.getvalue())

    def test_cli_missing_db_returns_nonzero_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "missing.db")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = app.main(["themes", "--db", missing])
            self.assertEqual(rc, 1)
            self.assertIn("Database not found", err.getvalue())
            self.assertFalse(os.path.exists(missing))

    def test_cli_unknown_command_exits_nonzero(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                app.main(["unknown_cmd"])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_evaluate_strict_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = evaluate.main(["--db", self.db_path, "--strict"])
        self.assertEqual(rc, 0)
        self.assertIn("Retrieval accuracy: 6/6", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

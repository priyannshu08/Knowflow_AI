import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from app.app import create_app, save_feedback


class AppTests(unittest.TestCase):
    def test_feedback_parameterization_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "feedback.db"
            save_feedback({"question": "O'Reilly token=secret", "answer": "test", "retrieved_sources": []}, 1, path)
            with closing(sqlite3.connect(path)) as connection:
                row = connection.execute("SELECT question,rating FROM feedback").fetchone()
            self.assertEqual(row, ("O'Reilly [REDACTED]", 1))

    def test_gradio_constructs_without_loading_weights(self) -> None:
        app = create_app(pipeline=object())
        self.assertTrue(app.config["components"])
        app.close()
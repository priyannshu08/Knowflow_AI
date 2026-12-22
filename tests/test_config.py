"""Configuration checks run before third-party dependencies are installed."""

import unittest

from src.config import ROOT, Settings


class ConfigurationTests(unittest.TestCase):
    def test_project_paths(self) -> None:
        self.assertEqual(Settings().processed, ROOT / "data" / "processed")

    def test_thresholds_have_independent_scales(self) -> None:
        settings = Settings(dense_threshold=0.7, reranker_threshold=4.2)
        self.assertEqual(settings.reranker_threshold, 4.2)
        with self.assertRaises(ValueError):
            Settings(dense_threshold=4.2)

    def test_invalid_limits(self) -> None:
        with self.assertRaises(ValueError):
            Settings(top_k=0)


if __name__ == "__main__":
    unittest.main()
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from itertools import combinations

from src.config import Settings
from src.retriever import HybridRetriever, PassageRanker, QUERY_PREFIX, reciprocal_rank_fusion
from training.retrieval_experiment import budget_measurement, measure, select_budgeted_chunks, summarize
from training.generate_dataset import prepare_answer_request
from src.api_client import request_token_bound


class RetrieverTests(unittest.TestCase):
    def test_sibling_search_scopes_to_seed_pages_and_reuses_passage_scores(self) -> None:
        chunks = [{"chunk_id": str(i), "source_url": "guide" if i < 9 else "elsewhere",
                   "page_title": "Clients", "heading_path": [], "section": "Client options",
                   "content": "Set client timeouts."} for i in range(11)]
        with patch("sentence_transformers.CrossEncoder"), patch("pathlib.Path.is_file", return_value=True):
            ranker = PassageRanker(chunks, Settings())
        ranker.model.predict.side_effect = lambda pairs, **kwargs: list(range(len(pairs)))
        pages = {"guide": chunks[:9], "elsewhere": chunks[9:]}
        # Use a term with positive BM25 weight in only the target sections.
        with patch.object(ranker.passage_index, "get_scores", return_value=list(range(11))) as scores:
            ranker.search("timeouts")
            result = ranker.sibling_sections("timeouts", pages, [chunks[8], chunks[7]])
            self.assertEqual(scores.call_count, 1)
            ranker.search("other question")
            self.assertEqual(scores.call_count, 2)
        self.assertEqual(len(result), 5)
        self.assertTrue(all(c["source_url"] == "guide" and int(c["chunk_id"]) < 7 for c in result))
        self.assertTrue(all("passage_score" not in c for c in chunks))

    def test_passage_search_recovers_parent_and_preserves_complete_example(self) -> None:
        chunks = [{"chunk_id": str(i), "page_title": "Guide", "section": f"Section {i}",
                   "heading_path": ["Timeouts" if i == 0 else "Other"],
                   "content": ("Intro " * 110 + "\n\nSet client_timeout here.\n\n```python\nclient_timeout = 10\n```"
                               if i == 0 else "Something unrelated.")} for i in range(4)]
        original = chunks[0]["content"]
        with patch("pathlib.Path.is_file", return_value=True), patch("sentence_transformers.CrossEncoder"):
            ranker = PassageRanker(chunks, Settings())
        rankings, passages = ranker.search("Timeouts client_timeout")
        self.assertEqual(rankings, [["0"], ["0"]])
        self.assertIn("client_timeout", passages["0"])
        self.assertNotIn("Intro " * 100, passages["0"])
        ranker.model.predict.return_value = [0.1, 3.0]
        parents = [chunks[1], chunks[0]]
        ranker.rerank("Timeouts client_timeout", parents, passages)
        self.assertEqual(parents[0]["content"], original)

    def test_rrf_deduplicates_and_is_one_based(self) -> None:
        scores = reciprocal_rank_fusion([["a", "a", "b"], ["b", "a"]])
        self.assertAlmostEqual(scores["a"], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(scores["a"], scores["b"])

    def test_bge_instruction(self) -> None:
        self.assertEqual(QUERY_PREFIX, "Represent this sentence for searching relevant passages: ")

    def test_experiment_checks_whole_top_five_without_source_injection(self) -> None:
        chunks = [{"chunk_id": str(index), "section_url": "https://example.com/other",
                   "page_title": "Other", "section": "Example", "dense_similarity": 0.8,
                   "content": "An example.\n\n```python\nprint('hello')\n```"} for index in range(5)]
        retriever = Mock()
        retriever.retrieve_top_k.return_value = chunks
        case = {"question": "Show an example", "source_section_url": "https://example.com/expected"}
        result = measure(retriever, case)
        self.assertTrue(result["fits"])
        self.assertFalse(result["source_found"])
        self.assertFalse(result["fits_and_source_python"])
        self.assertEqual([row["chunk_id"] for row in result["chunks"]], [str(index) for index in range(5)])
        retriever.retrieve_top_k.assert_called_once_with(case["question"], 5)
        chunks[0]["section_url"] = case["source_section_url"]
        chunks[1]["content"] = "oversized " * 1000
        result = measure(retriever, case)
        self.assertTrue(result["source_found"])
        self.assertFalse(result["fits"])
        self.assertFalse(result["fits_and_source_found"])
        self.assertEqual(summarize([result])["source_found"], 1)

    def test_candidate_pool_preserves_original_top_five(self) -> None:
        import numpy as np

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = SimpleNamespace(use_reranker=False)
        retriever.chunks = [{"chunk_id": str(index), "content": "example"} for index in range(30)]
        retriever.by_id = {chunk["chunk_id"]: chunk for chunk in retriever.chunks}
        retriever.collection = Mock()
        retriever.collection.get.return_value = {"ids": list(retriever.by_id)}
        retriever.collection.query.return_value = {"ids": [list(retriever.by_id)[:20]], "distances": [[0.1] * 20]}
        retriever._encoder = Mock()
        retriever._encoder.encode.return_value = np.array([[1.0, 0.0]])
        retriever.bm25 = Mock()
        retriever.bm25.get_scores.return_value = np.arange(30, 0, -1)
        candidates = retriever.retrieve_candidates("example")
        self.assertEqual(len(candidates), 20)
        self.assertEqual(retriever.retrieve_top_k("example"), candidates[:5])
        self.assertEqual(retriever.collection.query.call_args.kwargs["n_results"], 20)

    def test_budget_selector_matches_exhaustive_search_and_preserves_input(self) -> None:
        candidates = [{"chunk_id": str(index), "page_title": "Example", "section": "Details",
                       "section_url": f"https://example.com/{index}", "rrf_score": (10 - index) / 100,
                       "content": "\u00e9" * size + "\n```python\nprint('whole')\n```"}
                      for index, size in enumerate((2200, 1300, 800, 600, 400, 200, 150, 100))]
        before = [dict(chunk) for chunk in candidates]
        feasible = [list(group) for group in combinations(candidates, 5)
                    if prepare_answer_request("Example?", list(group), True, 7600) is not None]
        selected = select_budgeted_chunks("Example?", candidates)
        self.assertEqual(len(selected), 5)
        self.assertAlmostEqual(sum(chunk["rrf_score"] for chunk in selected),
                               max(sum(chunk["rrf_score"] for chunk in group) for group in feasible))
        self.assertEqual(candidates, before)
        self.assertTrue(all(any(chunk is original for original in candidates) for chunk in selected))
        prepared = prepare_answer_request("Example?", selected, True, 7600)
        assert prepared is not None
        bound = request_token_bound(*prepared)
        self.assertEqual(len(select_budgeted_chunks("Example?", selected, bound)), 5)
        self.assertEqual(select_budgeted_chunks("Example?", selected, bound - 1), [])
        self.assertEqual(select_budgeted_chunks("Example?", candidates[:4]), [])
        self.assertEqual(select_budgeted_chunks("Example?", [candidates[0]] * 5), [])
        with self.assertRaises(ValueError):
            select_budgeted_chunks("Example?", candidates, 7601)

    def test_budget_selector_keeps_ranked_five_when_they_fit(self) -> None:
        chunks = [{"chunk_id": str(index), "page_title": "Example", "section": "Details",
                   "section_url": f"https://example.com/{index}", "rrf_score": (10 - index) / 100,
                   "content": "A complete example.\n```python\nprint('hello')\n```"} for index in range(8)]
        self.assertEqual(select_budgeted_chunks("Example?", chunks), chunks[:5])
        self.assertEqual(select_budgeted_chunks("Example?", chunks[:2] + [chunks[0]] + chunks[2:]), chunks[:5])

    def test_budget_measurement_does_not_use_expected_source_for_selection(self) -> None:
        chunks = [{"chunk_id": str(index), "page_title": "Example", "section": "Details",
                   "section_url": f"https://example.com/{index}", "rrf_score": (10 - index) / 100,
                   "dense_similarity": 0.8, "content": "An example.\n```python\nprint('whole')\n```"}
                  for index in range(8)]
        retriever = Mock()
        retriever.retrieve_candidates.return_value = chunks
        first = budget_measurement(retriever, {"question": "Example?", "source_section_url": chunks[0]["section_url"]})
        second = budget_measurement(retriever, {"question": "Example?", "source_section_url": "https://example.com/absent"})
        self.assertEqual(first["selected_ids"], second["selected_ids"])
        self.assertEqual(first["request_bound"], second["request_bound"])
        self.assertTrue(first["source_found"])
        self.assertFalse(second["source_found"])
        self.assertFalse(second["candidate_source_found"])
        self.assertFalse(second["source_can_fit"])
        self.assertTrue(first["ordinary_top5"]["fits"])
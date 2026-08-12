import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from dsrag.reranker import (
    Reranker,
    CohereReranker,
    NoReranker,
    OpenAIReranker,
)


class TestReranker(unittest.TestCase):
    def test_rerank_search_results_cohere(self):
        query = "Hello, world!"
        search_results = [
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Hello, world!"
                }
            },
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Goodbye, world!"
                }
            }
        ]
        reranker = CohereReranker()
        reranked_search_results = reranker.rerank_search_results(query, search_results)
        self.assertEqual(len(reranked_search_results), 2)
        self.assertEqual(reranked_search_results[0]["metadata"]["chunk_text"], "Hello, world!")
        self.assertEqual(reranked_search_results[1]["metadata"]["chunk_text"], "Goodbye, world!")

    def test_save_and_load_from_dict(self):
        reranker = CohereReranker(model="embed-english-v3.0")
        config = reranker.to_dict()
        reranker_instance = Reranker.from_dict(config)
        self.assertEqual(reranker_instance.model, "embed-english-v3.0")

    def test_no_reranker(self):
        reranker = NoReranker()
        query = "Hello, world!"
        search_results = [
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Hello, world!"
                }
            },
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Goodbye, world!"
                }
            }
        ]
        reranked_search_results = reranker.rerank_search_results(query, search_results)
        self.assertEqual(len(reranked_search_results), 2)
        self.assertEqual(reranked_search_results[0]["metadata"]["chunk_text"], "Hello, world!")
        self.assertEqual(reranked_search_results[1]["metadata"]["chunk_text"], "Goodbye, world!")


    def test_openai_reranker(self):
        reranker = OpenAIReranker(
            model="bge-reranker-v2-m3",
            base_url="http://proxy:4000/v1",
            api_key="sk-test",
        )
        query = "Hello, world!"
        search_results = [
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Goodbye, world!",
                }
            },
            {
                "metadata": {
                    "chunk_header": "",
                    "chunk_text": "Hello, world!",
                }
            },
        ]

        fake_response = {
            "results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.9},
            ]
        }

        mock_read = MagicMock(
            return_value=json.dumps(fake_response).encode()
        )
        mock_resp = MagicMock()
        mock_resp.read = mock_read
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with patch.object(
                reranker, "transform", side_effect=lambda x: x
            ):
                result = reranker.rerank_search_results(
                    query, search_results
                )

        # Higher relevance_score (0.9, index 1 → "Hello") comes first.
        self.assertEqual(len(result), 2)
        self.assertEqual(
            result[0]["metadata"]["chunk_text"], "Hello, world!"
        )
        self.assertEqual(
            result[1]["metadata"]["chunk_text"], "Goodbye, world!"
        )
        self.assertAlmostEqual(result[0]["similarity"], 0.9)
        self.assertAlmostEqual(result[1]["similarity"], 0.1)

    def test_openai_reranker_empty_search_results(self):
        reranker = OpenAIReranker(
            base_url="http://proxy:4000/v1", api_key="sk-test"
        )
        result = reranker.rerank_search_results("query", [])
        self.assertEqual(result, [])

    def test_openai_reranker_to_dict(self):
        reranker = OpenAIReranker(model="bge-reranker-v2-m3")
        config = reranker.to_dict()
        self.assertEqual(config["model"], "bge-reranker-v2-m3")
        self.assertEqual(config["subclass_name"], "OpenAIReranker")

        restored = Reranker.from_dict(config)
        self.assertIsInstance(restored, OpenAIReranker)
        self.assertEqual(restored.model, "bge-reranker-v2-m3")


if __name__ == "__main__":
    unittest.main()
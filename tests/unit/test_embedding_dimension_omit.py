"""Regression test: OpenAIEmbedding must omit the `dimensions` request key
when no dimension is configured, instead of defaulting to 768.

ModelVerse rejects the `dimensions` parameter for bge-large-zh entirely
(and qwen3-embedding-8b only accepts 4096), so the hardcoded 768 default
made every index/query embedding call return 400 with an empty KB.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from dsrag.embedding import OpenAIEmbedding


class TestOpenAIEmbeddingDimensionOmit(unittest.TestCase):
    def setUp(self):
        os.environ["OPENAI_API_KEY"] = "test-key"
        os.environ["DSRAG_OPENAI_BASE_URL"] = "http://localhost:4000/v1"

    def _embedding(self, dimension):
        provider = OpenAIEmbedding(model="BAAI/bge-large-zh-v1.5", dimension=dimension)
        provider.client = mock.Mock()
        provider.client.embeddings.create.return_value = mock.Mock(
            data=[mock.Mock(embedding=[0.1, 0.2, 0.3])]
        )
        return provider

    def test__dimension_none_omits_dimensions_key(self):
        provider = self._embedding(None)
        provider.get_embeddings(["Hello, world!"])
        called_kwargs = provider.client.embeddings.create.call_args.kwargs
        self.assertNotIn("dimensions", called_kwargs)

    def test__dimension_set_sends_dimensions_key(self):
        provider = self._embedding(1024)
        provider.get_embeddings(["Hello, world!"])
        called_kwargs = provider.client.embeddings.create.call_args.kwargs
        self.assertEqual(called_kwargs["dimensions"], 1024)

    def test__default_constructor_omits_dimensions_key(self):
        # The constructor default is None: building a KB without
        # DSRAG_EMBEDDING_DIMENSIONS must not invent a 768 default.
        provider = OpenAIEmbedding(model="BAAI/bge-large-zh-v1.5")
        self.assertIsNone(provider.dimension)
        provider.client = mock.Mock()
        provider.client.embeddings.create.return_value = mock.Mock(
            data=[mock.Mock(embedding=[0.1, 0.2, 0.3])]
        )
        provider.get_embeddings(["Hello, world!"])
        called_kwargs = provider.client.embeddings.create.call_args.kwargs
        self.assertNotIn("dimensions", called_kwargs)


if __name__ == "__main__":
    unittest.main()

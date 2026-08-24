import logging
import os
import sys
import tempfile
import unittest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from dsrag.embedding import OpenAIEmbedding
from dsrag.knowledge_base import KnowledgeBase
from dsrag.llm import OpenAIChatAPI
from dsrag.reranker import NoReranker


class TestKnowledgeBaseReload(unittest.TestCase):
    def setUp(self):
        # OpenAIEmbedding reads the key at construction time; the client is
        # lazy so a dummy value is enough for metadata-only tests.
        os.environ.setdefault("OPENAI_API_KEY", "test-key")

    def _build(self, storage_directory, kb_id, language, embedding_model):
        return KnowledgeBase(
            kb_id=kb_id,
            storage_directory=storage_directory,
            language=language,
            embedding_model=embedding_model,
            reranker=NoReranker(),
            auto_context_model=OpenAIChatAPI(model="deepseek-v4-flash"),
        )

    def test__session_language_applies_on_reload(self):
        with tempfile.TemporaryDirectory() as storage:
            kb_id = "reload-test-1"
            self._build(
                storage, kb_id, "en", OpenAIEmbedding(model="text-embedding-3-large")
            )
            # A second instance hits the load path (KB exists on disk)
            reloaded = self._build(
                storage, kb_id, "zh", OpenAIEmbedding(model="text-embedding-3-large")
            )
            self.assertEqual(reloaded.kb_metadata["language"], "zh")

    def test__persisted_embedding_model_wins_on_reload_and_warns(self):
        with tempfile.TemporaryDirectory() as storage:
            kb_id = "reload-test-2"
            persisted = OpenAIEmbedding(model="text-embedding-3-large")
            self._build(storage, kb_id, "en", persisted)
            session = OpenAIEmbedding(model="text-embedding-3-small")
            with self.assertLogs(level="WARNING") as captured:
                reloaded = self._build(storage, kb_id, "en", session)
            self.assertEqual(
                reloaded.embedding_model.model, persisted.model,
                "persisted embedding model must win on reload",
            )
            self.assertTrue(
                any(
                    "Embedding model override ignored on KB reload" in line
                    for line in captured.output
                ),
                captured.output,
            )


if __name__ == "__main__":
    unittest.main()

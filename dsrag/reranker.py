import json
import os
import urllib.request
from abc import ABC, abstractmethod

from scipy.stats import beta

from dsrag.utils.imports import cohere, voyageai


class Reranker(ABC):
    subclasses = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.subclasses[cls.__name__] = cls

    def to_dict(self):
        return {
            'subclass_name': self.__class__.__name__,
        }

    @classmethod
    def from_dict(cls, config):
        subclass_name = config.pop('subclass_name', None)  # Remove subclass_name from config
        subclass = cls.subclasses.get(subclass_name)
        if subclass:
            return subclass(**config)  # Pass the modified config without subclass_name
        else:
            raise ValueError(f"Unknown subclass: {subclass_name}")

    @abstractmethod
    def rerank_search_results(self, query: str, search_results: list) -> list:
        pass

class CohereReranker(Reranker):
    def __init__(self, model: str = "rerank-english-v3.0"):
        self.model = model
        cohere_api_key = os.environ['CO_API_KEY']
        base_url = os.environ.get("DSRAG_COHERE_BASE_URL", None)
        if base_url is not None:
            self.client = cohere.Client(api_key=cohere_api_key)
        else:
            self.client = cohere.Client(api_key=cohere_api_key)

    def transform(self, x):
        """
        transformation function to map the absolute relevance value to a value that is more uniformly distributed between 0 and 1
        - this is critical for the new version of RSE to work properly, because it utilizes the absolute relevance values to calculate the similarity scores
        """
        a, b = 0.4, 0.4  # These can be adjusted to change the distribution shape
        return beta.cdf(x, a, b)

    def rerank_search_results(self, query: str, search_results: list) -> list:
        """
        Use Cohere Rerank API to rerank the search results
        """
        documents = []
        for result in search_results:
            documents.append(f"{result['metadata']['chunk_header']}\n\n{result['metadata']['chunk_text']}")

        reranked_results = self.client.rerank(model=self.model, query=query, documents=documents)
        results = reranked_results.results
        reranked_indices = [result.index for result in results]
        reranked_similarity_scores = [result.relevance_score for result in results]
        reranked_search_results = [search_results[i] for i in reranked_indices]
        for i, result in enumerate(reranked_search_results):
            result['similarity'] = self.transform(reranked_similarity_scores[i])
        return reranked_search_results
    
    def to_dict(self):
        base_dict = super().to_dict()
        base_dict.update({
            'model': self.model
        })
        return base_dict
    
class VoyageReranker(Reranker):
    def __init__(self, model: str = "rerank-2"):
        self.model = model
        voyage_api_key = os.environ['VOYAGE_API_KEY']
        self.client = voyageai.Client(api_key=voyage_api_key)

    def transform(self, x):
        """
        transformation function to map the absolute relevance value to a value that is more uniformly distributed between 0 and 1
        - this is critical for the new version of RSE to work properly, because it utilizes the absolute relevance values to calculate the similarity scores
        """
        a, b = 0.5, 1.8  # These can be adjusted to change the distribution shape
        return beta.cdf(x, a, b)

    def rerank_search_results(self, query: str, search_results: list) -> list:
        """
        Use Voyage Rerank API to rerank the search results
        """
        documents = []
        for result in search_results:
            documents.append(f"{result['metadata']['chunk_header']}\n\n{result['metadata']['chunk_text']}")
        
        reranked_results = self.client.rerank(model=self.model, query=query, documents=documents)
        results = reranked_results.results
        reranked_indices = [result.index for result in results]
        reranked_similarity_scores = [result.relevance_score for result in results]
        reranked_search_results = [search_results[i] for i in reranked_indices]
        for i, result in enumerate(reranked_search_results):
            result['similarity'] = self.transform(reranked_similarity_scores[i])
        return reranked_search_results
    
    def to_dict(self):
        base_dict = super().to_dict()
        base_dict.update({
            'model': self.model
        })
        return base_dict
    
class NoReranker(Reranker):
    def __init__(self, ignore_absolute_relevance: bool = False):
        """
        - ignore_absolute_relevance: if True, the reranker will override the absolute relevance values and assign a default similarity score to each chunk. This is useful when using an embedding model where the absolute relevance values are not reliable or meaningful.
        """
        self.ignore_absolute_relevance = ignore_absolute_relevance

    def rerank_search_results(self, query: str, search_results: list) -> list:
        if self.ignore_absolute_relevance:
            for result in search_results:
                result['similarity'] = 0.8 # default similarity score (represents a moderately relevant chunk)
        return search_results

    def to_dict(self):
        base_dict = super().to_dict()
        base_dict.update({
            'ignore_absolute_relevance': self.ignore_absolute_relevance,
        })
        return base_dict


class OpenAIReranker(Reranker):
    """Reranker that calls an OpenAI-compatible ``/v1/rerank`` endpoint.

    Uses the same environment-variable convention as
    :class:`OpenAIChatAPI <dsrag.llm.OpenAIChatAPI>`: ``base_url``
    defaults to ``DSRAG_OPENAI_BASE_URL``, ``api_key`` to
    ``OPENAI_API_KEY``.  When both are set the reranker routes through
    the configured proxy — no external service key is needed.

    The default model is ``bge-reranker-v2-m3``.
    """

    def __init__(
        self,
        model: str = "bge-reranker-v2-m3",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url
            or os.environ.get("DSRAG_OPENAI_BASE_URL", "")
        )
        self.api_key = (
            api_key or os.environ.get("OPENAI_API_KEY", "")
        )

    def rerank_search_results(
        self, query: str, search_results: list
    ) -> list:
        """Re-rank *search_results* via the OpenAI-compatible rerank API.

        Extracts ``chunk_header`` and ``chunk_text`` from each result's
        metadata as the document text passed to the reranker.  Results
        are reordered by descending ``relevance_score`` and each entry
        receives a ``similarity`` score mapped through :meth:`transform`.

        Args:
            query: The search query string.
            search_results: Raw results from the vector store.  Each
                dict must have ``metadata.chunk_header`` and
                ``metadata.chunk_text``.

        Returns:
            The same list reordered and annotated with ``similarity``.
        """
        if not search_results:
            return search_results

        documents = [
            f"{r['metadata']['chunk_header']}\n\n{r['metadata']['chunk_text']}"
            for r in search_results
        ]

        body = json.dumps(
            {
                "model": self.model,
                "query": query,
                "documents": documents,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/rerank",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())

        results: list[dict] = data.get("results") or []
        ranked = sorted(
            results,
            key=lambda r: r.get("relevance_score", 0),
            reverse=True,
        )
        reranked = [search_results[item["index"]] for item in ranked]
        for i, item in enumerate(ranked):
            reranked[i]["similarity"] = self.transform(
                item.get("relevance_score", 0)
            )
        return reranked

    @staticmethod
    def transform(x: float) -> float:
        """Map a raw relevance score to [0, 1] via a beta CDF.

        The distribution parameters are tuned for bge-reranker-v2-m3
        scores, which tend to concentrate near 0.  ``Beta(0.5, 1.8)``
        spreads them enough for RSE to produce meaningful segments
        without inflating noise.
        """
        a, b = 0.5, 1.8
        return float(beta.cdf(x, a, b))

    def to_dict(self) -> dict:
        """Serialise config for :meth:`Reranker.from_dict` round-trip."""
        base_dict = super().to_dict()
        base_dict["model"] = self.model
        return base_dict
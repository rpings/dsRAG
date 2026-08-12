"""HTTP API for dsRAG KnowledgeBase.

Configuration is read from environment variables.  Every value has a
default that matches the underlying ``KnowledgeBase`` defaults.  Request
bodies can override per-call parameters where noted.
"""

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("dsrag.api")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dsrag.embedding import OpenAIEmbedding
from dsrag.knowledge_base import KnowledgeBase
from dsrag.llm import OpenAIChatAPI
from dsrag.reranker import (
    CohereReranker,
    NoReranker,
    OpenAIReranker,
    Reranker,
    VoyageReranker,
)

# ── Configuration ────────────────────────────────────────────────────────

_ENV = os.environ.get

# KnowledgeBase
_KB_ID: str = _ENV("DSRAG_KB_ID", "default")
_KB_TITLE: str = _ENV("DSRAG_KB_TITLE", "")
_KB_DESCRIPTION: str = _ENV("DSRAG_KB_DESCRIPTION", "")
_DATA_DIR: str = _ENV("DSRAG_DATA_DIR", os.path.expanduser("~/dsRAG"))
_KB_LANGUAGE: str = _ENV("DSRAG_KB_LANGUAGE", "en")

# Embedding
_EMBEDDING_MODEL: str = _ENV(
    "DSRAG_EMBEDDING_MODEL", "text-embedding-3-large"
)
_EMBEDDING_DIMENSIONS: int | None = None
if _ENV("DSRAG_EMBEDDING_DIMENSIONS"):
    _EMBEDDING_DIMENSIONS = int(_ENV("DSRAG_EMBEDDING_DIMENSIONS", ""))

# AutoContext (index-time LLM)
_AUTO_CONTEXT_MODEL: str = _ENV("DSRAG_AUTO_CONTEXT_MODEL", "gpt-4o-mini")
_AUTO_CONTEXT_TEMPERATURE: float = float(
    _ENV("DSRAG_AUTO_CONTEXT_TEMPERATURE", "0.2")
)
_AUTO_CONTEXT_MAX_TOKENS: int = int(
    _ENV("DSRAG_AUTO_CONTEXT_MAX_TOKENS", "1000")
)

# Answer generation
_ANSWER_MODEL: str = _ENV("DSRAG_ANSWER_MODEL", "gpt-4o-mini")
_ANSWER_MAX_TOKENS: int = int(_ENV("DSRAG_ANSWER_MAX_TOKENS", "2000"))
_ANSWER_TEMPERATURE: float = float(
    _ENV("DSRAG_ANSWER_TEMPERATURE", "0.0")
)

# Reranker  (openai | cohere | voyage | none)
_RERANKER: str = _ENV("DSRAG_RERANKER", "openai")
_RERANK_MODEL: str = _ENV("DSRAG_RERANK_MODEL", "bge-reranker-v2-m3")

# Chunking / retrieval defaults
_CHUNK_SIZE: int | None = None
if _ENV("DSRAG_CHUNK_SIZE"):
    _CHUNK_SIZE = int(_ENV("DSRAG_CHUNK_SIZE", ""))
_TOP_K: int = int(_ENV("DSRAG_TOP_K", "10"))

# Default system prompts for answer generation
_DEFAULT_SYSTEM_PROMPT = _ENV(
    "DSRAG_SYSTEM_PROMPT",
    "You are a helpful assistant. Answer the user's question "
    "based only on the provided context. If the context does "
    "not contain enough information to answer the question, say so.",
)

_NO_CONTEXT_SYSTEM_PROMPT = _ENV(
    "DSRAG_NO_CONTEXT_SYSTEM_PROMPT",
    "You are a helpful assistant. No relevant passages were "
    "retrieved from the document for this question, so answer "
    "from your own knowledge. If the question refers to a "
    "specific document you do not know about, say so.",
)

app = FastAPI(title="dsRAG", version="0.6.0")

# ── Indexing state ───────────────────────────────────────────────────────

# Tracks async indexing status: {doc_id: "processing" | "failed"}
_doc_status: dict[str, str] = {}
_lock = threading.Lock()


def _set_status(doc_id: str, status: str) -> None:
    with _lock:
        _doc_status[doc_id] = status


# ── Helpers ──────────────────────────────────────────────────────────────


def _build_kb() -> KnowledgeBase:
    """Build a ``KnowledgeBase`` from the current environment."""
    embedding_kwargs: dict[str, Any] = {"model": _EMBEDDING_MODEL}
    if _EMBEDDING_DIMENSIONS is not None:
        embedding_kwargs["dimension"] = _EMBEDDING_DIMENSIONS

    return KnowledgeBase(
        kb_id=_KB_ID,
        title=_KB_TITLE,
        description=_KB_DESCRIPTION,
        storage_directory=_DATA_DIR,
        language=_KB_LANGUAGE,
        auto_context_model=OpenAIChatAPI(
            model=_AUTO_CONTEXT_MODEL,
            temperature=_AUTO_CONTEXT_TEMPERATURE,
            max_tokens=_AUTO_CONTEXT_MAX_TOKENS,
        ),
        embedding_model=OpenAIEmbedding(**embedding_kwargs),
        reranker=_build_reranker(),
    )


def _build_reranker() -> Reranker:
    """Build a ``Reranker`` from the current environment."""
    kind = _RERANKER.lower()
    if kind == "openai":
        return OpenAIReranker(model=_RERANK_MODEL)
    if kind == "cohere":
        return CohereReranker(model=_RERANK_MODEL)
    if kind == "voyage":
        return VoyageReranker(model=_RERANK_MODEL)
    if kind == "none":
        return NoReranker()
    raise ValueError(f"Unknown DSRAG_RERANKER value: {_RERANKER}")


def _list_doc_ids() -> list[str]:
    """Return known document IDs from the KB."""
    kb = _build_kb()
    return list(kb.chunk_db.get_all_doc_ids())


# ── Models ───────────────────────────────────────────────────────────────


class IndexRequest(BaseModel):
    """Request body for ``POST /documents``.

    At least one of *file_path* or *text* must be provided.
    """

    doc_id: str
    file_path: str = ""
    text: str = ""
    document_title: str = ""
    chunk_size: int | None = None


class QueryRequest(BaseModel):
    """Request body for ``POST /query``."""

    query: str
    top_k: int = _TOP_K
    rse_params: str | dict[str, Any] = "balanced"
    system_prompt: str | None = None
    answer_model: str | None = None
    answer_max_tokens: int | None = None


# ── Routes ───────────────────────────────────────────────────────────────


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    """KB metadata."""
    kb = _build_kb()
    return {
        "kb_id": kb.kb_id,
        "language": _KB_LANGUAGE,
        "storage_directory": kb.storage_directory,
    }


# ── Documents ────────────────────────────────────────────────────────────


@app.post("/documents", status_code=202)
def create_document(req: IndexRequest) -> dict[str, Any]:
    """Index a document in the background.

    Returns immediately with ``status: "processing"``.  Poll
    ``GET /documents/{doc_id}`` for the terminal status.
    """
    if not req.file_path and not req.text:
        raise HTTPException(
            status_code=400,
            detail="Either file_path or text must be provided.",
        )
    if req.file_path and not Path(req.file_path).exists():
        raise HTTPException(
            status_code=400,
            detail=f"File not found: {req.file_path}",
        )

    _set_status(req.doc_id, "processing")
    threading.Thread(
        target=_run_index,
        args=(req,),
        daemon=True,
    ).start()

    return {"doc_id": req.doc_id, "status": "processing"}


def _run_index(req: IndexRequest) -> None:
    """Run :meth:`KnowledgeBase.add_document` and record status."""
    try:
        kb = _build_kb()
        kwargs: dict[str, Any] = {
            "doc_id": req.doc_id,
            "file_path": req.file_path,
            "text": req.text,
        }
        if req.document_title:
            kwargs["document_title"] = req.document_title
        chunk_size = req.chunk_size if req.chunk_size is not None else _CHUNK_SIZE
        if chunk_size is not None:
            kwargs["chunk_size"] = chunk_size
        kb.add_document(**kwargs)
        _set_status(req.doc_id, "completed")
    except Exception:
        _set_status(req.doc_id, "failed")
        logger.exception("Index failed for %s", req.doc_id)


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    """List all indexed documents."""
    doc_ids = _list_doc_ids()
    documents: list[dict[str, Any]] = []
    for did in sorted(doc_ids):
        with _lock:
            st = _doc_status.get(did, "completed")
        documents.append(
            {"doc_id": did, "status": st}
        )
    return {"documents": documents, "total": len(documents)}


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, Any]:
    """Get one document's indexing status."""
    doc_ids = _list_doc_ids()
    if doc_id not in doc_ids:
        raise HTTPException(status_code=404, detail="Document not found")
    with _lock:
        st = _doc_status.get(doc_id, "completed")
    return {"doc_id": doc_id, "status": st}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, bool]:
    """Delete a document from the KB."""
    kb = _build_kb()
    doc_ids = _list_doc_ids()
    if doc_id not in doc_ids:
        raise HTTPException(status_code=404, detail="Document not found")
    kb.delete_document(doc_id)
    with _lock:
        _doc_status.pop(doc_id, None)
    return {"deleted": True}


# ── Query ────────────────────────────────────────────────────────────────


@app.post("/query")
async def query(req: QueryRequest) -> dict[str, Any]:
    """Retrieve chunks and generate an answer.

    Retrieval and answer generation are run in a thread pool so the
    event loop stays responsive.
    """
    try:
        result = await asyncio.to_thread(_do_query, req)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=str(exc)
        ) from exc
    return result


def _do_query(req: QueryRequest) -> dict[str, Any]:
    """Run retrieval and answer generation in a background thread."""
    kb = _build_kb()
    results = kb.query([req.query], rse_params=req.rse_params)
    segments: list[dict[str, Any]] = (
        results[0]
        if (results and isinstance(results[0], list))
        else results
    )

    chunks: list[dict[str, Any]] = []
    for i, seg in enumerate(segments[: req.top_k]):
        content = seg.get("content", "") or seg.get("text", "") or str(seg)
        chunks.append(
            {
                "rank": i + 1,
                "content": content[:3500],
                "doc_id": seg.get("doc_id", ""),
                "score": seg.get("score"),
            }
        )

    answer = _generate_answer(req, chunks)
    return {"chunks": chunks, "answer": answer}


def _generate_answer(
    req: QueryRequest, chunks: list[dict[str, Any]]
) -> str:
    """Generate an answer via the LLM, with or without context chunks."""
    model = req.answer_model or _ANSWER_MODEL
    max_tokens = req.answer_max_tokens or _ANSWER_MAX_TOKENS

    if chunks:
        context = "\n\n".join(
            f"[{c['rank']}] {c['content']}" for c in chunks
        )
        system = req.system_prompt or _DEFAULT_SYSTEM_PROMPT
        user = f"Context:\n{context}\n\nQuestion: {req.query}\n\nAnswer:"
    else:
        system = req.system_prompt or _NO_CONTEXT_SYSTEM_PROMPT
        user = req.query

    llm = OpenAIChatAPI(
        model=model, max_tokens=max_tokens, temperature=_ANSWER_TEMPERATURE
    )
    return llm.make_llm_call(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )

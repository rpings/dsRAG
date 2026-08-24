"""HTTP API for dsRAG KnowledgeBase.

Configuration is read from environment variables.  Every value has a
default that matches the underlying ``KnowledgeBase`` defaults.  Request
bodies can override per-call parameters where noted.
"""

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("dsrag.api")


class _JSONFormatter(logging.Formatter):
    """One JSON object per log line with a UTC ISO8601 ``ts`` field.

    Context is carried as key-value pairs via ``extra=`` and serialized
    into the same object, so log aggregators can query fields directly.
    """

    def _payload(self, record: logging.LogRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            # int() truncates: msecs 999.6 must render as 999, never the
            # rounded-up "1000" which is not a valid ISO8601 millisecond.
            "ts": time.strftime(
                "%Y-%m-%dT%H:%M:%S.", time.gmtime(record.created)
            )
            + f"{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key.startswith("log_"):
                payload[key[4:]] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return payload

    def format(self, record: logging.LogRecord) -> str:
        payload = self._payload(record)
        # uvicorn.access (>= 0.50) logs with args
        # (client_addr, method, full_path, http_version, status_code) —
        # surface them as structured fields instead of one string. Other
        # arg shapes fall back to the plain message rather than
        # mis-attributing fields.
        if (
            record.name == "uvicorn.access"
            and record.args is not None
            and len(record.args) == 5
        ):
            client, method, path, version, status = record.args
            payload["event"] = "http_request"
            payload["client"] = client
            payload["method"] = method
            payload["path"] = path
            payload["http_version"] = version
            payload["status"] = status
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging() -> None:
    """Route all ``dsrag.*`` logs to stderr as JSON.

    Configures the package logger, so dsrag.api, dsrag.ingestion and
    dsrag.dsparse share one handler — no plain-text lines leak through
    logging.lastResort. Uvicorn loggers are configured by __main__'s
    log_config with the same formatter.
    """
    package_logger = logging.getLogger("dsrag")
    # dsrag/__init__.py installs a NullHandler on this logger to silence
    # "No handler found" warnings for library use; it must not block the
    # server's own handler here.
    package_logger.handlers[:] = [
        h for h in package_logger.handlers if not isinstance(h, logging.NullHandler)
    ]
    if package_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(_JSONFormatter())
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False


_configure_logging()

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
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

# LLM call concurrency — index-time LLM work (semantic sectioning windows,
# section summaries) runs through bounded thread pools. Default tuned for
# the 4C8G sandbox; override via env. Invalid or non-positive values fall
# back to the default instead of crashing at import or inside the pools.
def _env_int(name: str, default: int) -> int:
    try:
        value = int(_ENV(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


_LLM_MAX_CONCURRENCY: int = _env_int("DSRAG_LLM_MAX_CONCURRENCY", 8)

# Embedding
_EMBEDDING_MODEL: str = _ENV(
    "DSRAG_EMBEDDING_MODEL", "text-embedding-3-large"
)
_EMBEDDING_DIMENSIONS: int | None = None
if _ENV("DSRAG_EMBEDDING_DIMENSIONS"):
    _EMBEDDING_DIMENSIONS = int(_ENV("DSRAG_EMBEDDING_DIMENSIONS", ""))

# AutoContext (index-time LLM)
# No code-level model defaults: operation models come from the environment
# (the compose config layer renders them per session). Fail loudly on a
# missing value instead of silently scoring with an unintended model.
_AUTO_CONTEXT_MODEL: str = _ENV("DSRAG_AUTO_CONTEXT_MODEL", "")
_AUTO_CONTEXT_TEMPERATURE: float = float(
    _ENV("DSRAG_AUTO_CONTEXT_TEMPERATURE", "0.2")
)
_AUTO_CONTEXT_MAX_TOKENS: int = int(
    _ENV("DSRAG_AUTO_CONTEXT_MAX_TOKENS", "1000")
)

# Answer generation
_ANSWER_MODEL: str = _ENV("DSRAG_ANSWER_MODEL", "")
_ANSWER_MAX_TOKENS: int = int(_ENV("DSRAG_ANSWER_MAX_TOKENS", "2000"))
_ANSWER_TEMPERATURE: float = float(
    _ENV("DSRAG_ANSWER_TEMPERATURE", "0.0")
)

if not _ANSWER_MODEL:
    raise ValueError(
        "DSRAG_ANSWER_MODEL not set: provide it via the environment"
    )
if not _AUTO_CONTEXT_MODEL:
    raise ValueError(
        "DSRAG_AUTO_CONTEXT_MODEL not set: provide it via the environment"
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


# Process-wide cached KB. Building a KnowledgeBase re-parses the full chunk
# and vector pickles (corpus-sized) and rewrites the metadata file on every
# call — the index thread installs its instance once add_document finishes;
# queries and document lookups reuse it instead of rebuilding per request.
_kb_cache: KnowledgeBase | None = None
_kb_lock = threading.Lock()


def _get_kb() -> KnowledgeBase:
    """Return the cached KB, building it lazily on first use."""
    global _kb_cache
    if _kb_cache is None:
        with _kb_lock:
            if _kb_cache is None:
                t0 = time.perf_counter()
                _kb_cache = _build_kb()
                logger.info(
                    "kb_built",
                    extra={
                        "log_duration_ms": round(
                            (time.perf_counter() - t0) * 1000
                        ),
                        "log_llm_max_concurrency": _LLM_MAX_CONCURRENCY,
                    },
                )
    return _kb_cache


# Serializes access to the shared KB instance — BasicChunkDB and
# BasicVectorDB are in-memory structures that are not thread-safe, and the
# cached KB is shared by the index thread, query threads, and the document
# routes. Indexing holds it for the whole add_document; queries hold it for
# retrieval; the polling endpoint short-circuits on the in-memory status so
# it never contends during indexing.
_kb_rw_lock = threading.Lock()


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
    kb = _get_kb()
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
    kb = _get_kb()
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
    logger.info(
        "index_accepted",
        extra={
            "log_doc_id": req.doc_id,
            "log_chunk_size": req.chunk_size,
            "log_text_chars": len(req.text),
        },
    )
    threading.Thread(
        target=_run_index,
        args=(req,),
        daemon=True,
    ).start()

    return {"doc_id": req.doc_id, "status": "processing"}


def _run_index(req: IndexRequest) -> None:
    """Run :meth:`KnowledgeBase.add_document` and record status."""
    t0 = time.perf_counter()
    try:
        # The cached instance is the single KB in this process — reusing it
        # keeps one in-memory state (a second instance would diverge from
        # the pickle files the first one writes).
        kb = _get_kb()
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
        kwargs["semantic_sectioning_config"] = {
            "llm_max_concurrent_requests": _LLM_MAX_CONCURRENCY,
            "model": _ANSWER_MODEL,
        }
        kwargs["auto_context_config"] = {
            "llm_max_concurrent_requests": _LLM_MAX_CONCURRENCY,
        }
        with _kb_rw_lock:
            if req.doc_id in kb.chunk_db.get_all_doc_ids():
                # A previous attempt may have stored chunks but not
                # vectors; rebuild from scratch so a retried doc_id never
                # reports completed with a half-indexed corpus.
                kb.delete_document(req.doc_id)
            kb.add_document(**kwargs)
        _set_status(req.doc_id, "completed")
        logger.info(
            "index_completed",
            extra={
                "log_doc_id": req.doc_id,
                "log_duration_ms": round((time.perf_counter() - t0) * 1000),
            },
        )
    except Exception:
        _set_status(req.doc_id, "failed")
        logger.exception(
            "index_failed",
            extra={
                "log_doc_id": req.doc_id,
                "log_duration_ms": round((time.perf_counter() - t0) * 1000),
            },
        )


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    """List all indexed documents."""
    with _kb_rw_lock:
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
    """Get one document's indexing status.

    The in-memory status is consulted first — the normal poll path never
    touches the KB, so it stays safe (and lock-free) while an index is
    mutating it. The KB lookup only serves documents indexed by a previous
    process, which have no in-memory entry.
    """
    with _lock:
        st = _doc_status.get(doc_id)
    if st is not None:
        return {"doc_id": doc_id, "status": st}
    with _kb_rw_lock:
        doc_ids = _list_doc_ids()
    if doc_id not in doc_ids:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, "status": "completed"}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, bool]:
    """Delete a document from the KB."""
    kb = _get_kb()
    with _kb_rw_lock:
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


@app.post("/query/stream")
def stream_query(req: QueryRequest) -> StreamingResponse:
    """Stream chunks and answer tokens as NDJSON."""
    return StreamingResponse(
        _stream_query(req), media_type="application/x-ndjson"
    )


def _do_query(req: QueryRequest) -> dict[str, Any]:
    """Run retrieval and answer generation in a background thread."""
    t0 = time.perf_counter()
    chunks = _retrieve(req)

    answer = _generate_answer(req, chunks)
    logger.info(
        "query_completed",
        extra={
            "log_top_k": req.top_k,
            "log_chunks": len(chunks),
            "log_duration_ms": round((time.perf_counter() - t0) * 1000),
        },
    )
    return {"chunks": chunks, "answer": answer}


def _retrieve(req: QueryRequest) -> list[dict[str, Any]]:
    """Retrieve and shape the top-k chunks for a query."""
    kb = _get_kb()
    # Retrieval reads the in-memory DBs — hold the same lock the index
    # thread holds while mutating them.
    with _kb_rw_lock:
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
    return chunks


def _generate_answer(
    req: QueryRequest, chunks: list[dict[str, Any]]
) -> str:
    """Generate an answer via the LLM, with or without context chunks."""
    model, max_tokens, messages = _build_messages(req, chunks)
    llm = OpenAIChatAPI(
        model=model, max_tokens=max_tokens, temperature=_ANSWER_TEMPERATURE
    )
    return llm.make_llm_call(messages)


def _build_messages(
    req: QueryRequest, chunks: list[dict[str, Any]]
) -> tuple[str, int, list[dict[str, Any]]]:
    """Resolve the answer config and build the chat messages for it.

    Returns ``(model, max_tokens, messages)`` — both callers need the
    resolved values to construct their ``OpenAIChatAPI``.
    """
    model = req.answer_model or _ANSWER_MODEL
    # None means "default"; an explicit 0 must stay 0 (a client asking for
    # zero tokens must not silently receive the default).
    if req.answer_max_tokens is not None:
        max_tokens = req.answer_max_tokens
    else:
        max_tokens = _ANSWER_MAX_TOKENS

    if chunks:
        context = "\n\n".join(
            f"[{c['rank']}] {c['content']}" for c in chunks
        )
        system = req.system_prompt or _DEFAULT_SYSTEM_PROMPT
        user = f"Context:\n{context}\n\nQuestion: {req.query}\n\nAnswer:"
    else:
        system = req.system_prompt or _NO_CONTEXT_SYSTEM_PROMPT
        user = req.query

    return (
        model,
        max_tokens,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )


def _generate_answer_stream(
    req: QueryRequest, chunks: list[dict[str, Any]]
):
    """Stream the answer fragments, with or without context chunks."""
    model, max_tokens, messages = _build_messages(req, chunks)
    llm = OpenAIChatAPI(
        model=model, max_tokens=max_tokens, temperature=_ANSWER_TEMPERATURE
    )
    return llm.make_llm_call_stream(messages)


def _stream_query(req: QueryRequest):
    """Yield the query response as NDJSON lines.

    The first line carries the retrieved chunks; each following line
    carries one answer token fragment. On failure a single
    ``{"error": ...}`` line is emitted instead. Each yielded string ends
    with a newline.
    """
    t0 = time.perf_counter()
    try:
        chunks = _retrieve(req)
        yield json.dumps({"chunks": chunks}, ensure_ascii=False) + "\n"
        first_token_at = None
        for fragment in _generate_answer_stream(req, chunks):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            yield json.dumps(
                {"answer": fragment}, ensure_ascii=False
            ) + "\n"
        logger.info(
            "query_stream_completed",
            extra={
                "log_top_k": req.top_k,
                "log_chunks": len(chunks),
                "log_first_token_ms": (
                    round((first_token_at - t0) * 1000)
                    if first_token_at is not None
                    else None
                ),
                "log_duration_ms": round((time.perf_counter() - t0) * 1000),
            },
        )
    except Exception as exc:
        logger.exception(
            "query_stream_failed",
            extra={
                "log_top_k": req.top_k,
                "log_duration_ms": round((time.perf_counter() - t0) * 1000),
            },
        )
        yield json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n"

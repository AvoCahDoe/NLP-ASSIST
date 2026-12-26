"""Phase 07.1 dense semantic embeddings and hybrid search endpoints.

- Sparse TF-IDF retrieval (Phase 06.4, preserved).
- Dense multilingual MiniLM semantic search (new).
- Hybrid search: weighted TF-IDF + dense combination.
- All endpoints share the same EmbeddingService instance stored in app state.
"""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.modules.m07_embeddings.service import EmbeddingService

router = APIRouter(prefix="/api/embeddings", tags=["embeddings"])


# ---- Pydantic models --------------------------------------------------------

class Texts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(min_length=1, max_length=128)


class Similarity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left: str
    right: str


class IndexedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    documents: list[IndexedDocument] = Field(min_length=1, max_length=128)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class HybridSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class DenseSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


# ---- Endpoints ------------------------------------------------------------

@router.get("/models")
def models(request: Request) -> dict[str, Any]:
    """Return embedding service model info from the application state."""
    return request.app.state.pdfnlp.embeddings.info()


@router.post("/embed")
def embed(payload: Texts, request: Request) -> dict[str, Any]:
    """Generate embeddings for a list of texts.

    Tries dense MiniLM first; falls back to TF-IDF sparse vectors.
    Method can be ``"auto"``, ``"dense"``, or ``"sparse"``.
    """
    try:
        return request.app.state.pdfnlp.embeddings.embed(payload.texts)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/similarity")
def similarity(payload: Similarity, request: Request) -> dict[str, Any]:
    """Compute cosine similarity between two texts.

    Uses dense MiniLM when available; otherwise falls back to TF-IDF.
    """
    try:
        return request.app.state.pdfnlp.embeddings.similarity(payload.left, payload.right)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/index")
def index(payload: IndexRequest, request: Request) -> dict[str, Any]:
    """Index documents for TF-IDF sparse retrieval.

    Each document needs an ``id`` and non‑empty ``text``.
    The text may contain page-reference information that callers preserve.
    """
    try:
        return request.app.state.pdfnlp.embeddings.index(
            [d.model_dump() for d in payload.documents]
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/search")
def search(payload: SearchRequest, request: Request) -> dict[str, Any]:
    """Retrieve top‑k documents similar to *query* using TF-IDF sparse vectors."""
    try:
        return request.app.state.pdfnlp.embeddings.search(payload.query, payload.top_k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/dense-search")
def dense_search(payload: DenseSearchRequest, request: Request) -> dict[str, Any]:
    """Retrieve top‑k documents similar to *query* using dense MiniLM embeddings.

    The query and document chunks are embedded with the same
    sentence-transformers model; cosine similarity is computed in the
    384‑dimensional space.
    """
    try:
        return request.app.state.pdfnlp.embeddings.dense_search(payload.query, payload.top_k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/hybrid-search")
def hybrid_search(payload: HybridSearchRequest, request: Request) -> dict[str, Any]:
    """Combine TF-IDF and dense semantic scores.

    *dense_weight* controls the influence of the dense similarity
    (0.0 = TF-IDF only, 1.0 = dense only).  The final rank order is
    determined by the combined score.

    .. note::
        If either retrieval mode is unavailable the method gracefully
        falls back to the available one.
    """
    try:
        return request.app.state.pdfnlp.embeddings.hybrid_search(
            payload.query,
            top_k=payload.top_k,
            dense_weight=payload.dense_weight,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
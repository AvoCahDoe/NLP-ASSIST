"""Word2Vec API endpoints for PDF NLP Assistant.

Exposes the trained CBOW/Skip-Gram models from ``model resultats/``
through the FastAPI interface.

Endpoints:
- GET /api/word2vec/models - List available models and metadata
- GET /api/word2vec/embedding - Get embedding vector for a word
- GET /api/word2vec/cosine-similarity - Compute cosine similarity between two words
- GET /api/word2vec/nearest-neighbors - Find k nearest neighbours
- GET /api/word2vec/compare-models - Compare CBOW vs Skip-Gram
"""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.services.word2vec_service import (
    get_embedding,
    get_embeddings_batch,
    cosine_similarity,
    nearest_neighbors,
    compare_models,
)

router = APIRouter(prefix="/api/word2vec", tags=["word2vec"])


# ---- Pydantic models --------------------------------------------------------

class Word2VecEmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str
    model: Literal["cbow", "skipgram"] = "cbow"


class Word2VecSimilarityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word_a: str
    word_b: str
    model: Literal["cbow", "skipgram"] = "cbow"


class Word2VecNeighborsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str
    k: int = 5
    model: Literal["cbow", "skipgram"] = "cbow"


class Word2VecCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: Literal["cbow", "skipgram"] | None = None


# ---- Endpoints --------------------------------------------------------------

@router.get("/models")
def word2vec_models(request: Request) -> Dict[str, Any]:
    """Return metadata for the CBOW and Skip-Gram models."""
    cmp = compare_models()
    return {
        "schema_version": "1.0",
        "models": {
            "cbow": {
                "id": "word2vec-cbow",
                "display_name": "Word2Vec CBOW",
                "architecture": "CBOW Word2Vec",
                "language": "ar",
                "embed_dim": cmp["cbow"]["embed_dim"],
                "vocab_size": cmp["cbow"]["vocab_size"],
                "license_status": "NOT_VERIFIED",
                "tasks": [
                    "WORD2VEC_EMBEDDING",
                    "WORD2VEC_COSINE_SIMILARITY",
                    "WORD2VEC_NEAREST_NEIGHBORS",
                    "WORD2VEC_COMPARE_MODELS",
                ],
            },
            "skipgram": {
                "id": "word2vec-skipgram",
                "display_name": "Word2Vec Skip-Gram",
                "architecture": "Skip-Gram Word2Vec",
                "language": "ar",
                "embed_dim": cmp["skipgram"]["embed_dim"],
                "vocab_size": cmp["skipgram"]["vocab_size"],
                "license_status": "NOT_VERIFIED",
                "tasks": [
                    "WORD2VEC_EMBEDDING",
                    "WORD2VEC_COSINE_SIMILARITY",
                    "WORD2VEC_NEAREST_NEIGHBORS",
                    "WORD2VEC_COMPARE_MODELS",
                ],
            },
        },
    }


@router.get("/embedding")
def word2vec_embedding(request: Request, word: str, model: Literal["cbow", "skipgram"] = "cbow") -> Dict[str, Any]:
    """Return the 100-dim embedding vector for *word*.

    Returns 404 if the word is not in the vocabulary.
    """
    emb = get_embedding(word, model=model)
    if emb is None:
        raise HTTPException(404, detail=f"Mot '{word}' non trouvé dans le vocabulaire")
    return {
        "word": word,
        "embedding": emb,
        "embedding_dim": len(emb),
        "model": model,
    }


@router.get("/cosine-similarity")
def word2vec_cosine_similarity(
    request: Request,
    word_a: str,
    word_b: str,
    model: Literal["cbow", "skipgram"] = "cbow",
) -> Dict[str, Any]:
    """Compute cosine similarity between two words.

    Returns 404 if either word is not in the vocabulary.
    """
    emb_a = get_embedding(word_a, model=model)
    emb_b = get_embedding(word_b, model=model)
    if emb_a is None or emb_b is None:
        missing = [w for w in (word_a, word_b) if get_embedding(w, model=model) is None]
        raise HTTPException(404, detail=f"Mots non trouvés: {missing}")
    sim = cosine_similarity(emb_a, emb_b)
    return {
        "word_a": word_a,
        "word_b": word_b,
        "cosine_similarity": sim,
        "model": model,
    }


@router.get("/nearest-neighbors")
def word2vec_nearest_neighbors(
    request: Request,
    word: str,
    k: int = 5,
    model: Literal["cbow", "skipgram"] = "cbow",
) -> Dict[str, Any]:
    """Find the k nearest neighbours of *word* using cosine similarity.

    Returns 404 if the word is not in the vocabulary.
    """
    if k < 1 or k > 50:
        raise HTTPException(400, detail="k doit être entre 1 et 50")
    neighbors = nearest_neighbors(word, model=model, k=k)
    if not neighbors and word not in [n[0] for _ in [iter(neighbors)] for _ in range(1)]:
        # Check if word is in vocabulary by trying to get embedding
        raise HTTPException(404, detail=f"Mot '{word}' non trouvé dans le vocabulaire")
    return {
        "word": word,
        "neighbors": neighbors,
        "k": k,
        "model": model,
    }


@router.get("/compare-models")
def word2vec_compare_models(request: Request) -> Dict[str, Any]:
    """Return side-by-side comparison of CBOW vs Skip-Gram metadata."""
    cmp = compare_models()
    return {
        "schema_version": "1.0",
        "comparison": {
            "cbow": {
                "vocab_size": cmp["cbow"]["vocab_size"],
                "embed_dim": cmp["cbow"]["embed_dim"],
                "seed": cmp["cbow"]["seed"],
                "dataset": cmp["cbow"]["dataset_file"],
                "text_column": cmp["cbow"]["text_column"],
            },
            "skipgram": {
                "vocab_size": cmp["skipgram"]["vocab_size"],
                "embed_dim": cmp["skipgram"]["embed_dim"],
                "seed": cmp["skipgram"]["seed"],
                "dataset": cmp["skipgram"]["dataset_file"],
                "text_column": cmp["skipgram"]["text_column"],
            },
        },
    }
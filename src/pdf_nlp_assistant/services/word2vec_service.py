"""Word2Vec service using trained checkpoints from model resultats/.

This service loads the existing CBOW and Skip-Gram models that were
trained on Arabic news documents (1,000 documents, 19,733 vocabulary,
100-dimensional embeddings, 5 epochs) and provides inference functions.

DO NOT retrain these models. Load only the existing checkpoints.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Paths – keep these relative to the project root so they work with the
# installed package layout.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CBOW_PATH = _PROJECT_ROOT / "model resultats" / "cbow_model.pt"
_SKIPGRAM_PATH = _PROJECT_ROOT / "model resultats" / "skipgram_model.pt"

# ---------------------------------------------------------------------------
# Cache so we only load each checkpoint once per process.
# ---------------------------------------------------------------------------

_cbow_model: Optional[dict] = None
_skipgram_model: Optional[dict] = None


# ---------------------------------------------------------------------------
# Helpers – vocabulary and state‑dict accessors
# ---------------------------------------------------------------------------

def _load_cbow() -> dict:
    global _cbow_model
    if _cbow_model is None:
        _cbow_model = torch.load(str(_CBOW_PATH), weights_only=False)
    return _cbow_model


def _load_skipgram() -> dict:
    global _skipgram_model
    if _skipgram_model is None:
        _skipgram_model = torch.load(str(_SKIPGRAM_PATH), weights_only=False)
    return _skipgram_model


def _cbow_vocab() -> Tuple[Dict[str, int], Dict[int, str]]:
    m = _load_cbow()
    return m.get("word_to_idx", {}), m.get("idx_to_word", {})


def _skipgram_vocab() -> Tuple[Dict[str, int], Dict[int, str]]:
    m = _load_skipgram()
    return m.get("word_to_idx", {}), m.get("idx_to_word", {})


def _cbow_state_dict() -> dict:
    return _load_cbow().get("model_state_dict", {})


def _skipgram_state_dict() -> dict:
    return _load_skipgram().get("model_state_dict", {})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_embedding(
    word: str,
    model: Literal["cbow", "skipgram"] = "cbow",
) -> Optional[List[float]]:
    """Return the 100-dim embedding vector for *word* from the requested model.

    Unknown words return ``None`` (no random lookup; the caller can decide
    how to handle OOV).

    Parameters
    ----------
    word: str
        The word to look up.
    model: {"cbow", "skipgram"}
        Which trained model to use.
    """
    if model == "cbow":
        w2i, _ = _cbow_vocab()
        state_dict = _cbow_state_dict()
    else:
        w2i, _ = _skipgram_vocab()
        state_dict = _skipgram_state_dict()

    idx = w2i.get(word)
    if idx is None:
        return None  # unknown word

    # Retrieve the weight row from the embedding matrix.
    weight_key = None
    for key in state_dict.keys():
        if "embedding" in key.lower() or "weight" in key.lower():
            weight_key = key
            break

    if weight_key is None:
        # Fallback: find the first 2‑D tensor (vocab_size × embed_dim)
        for key, val in state_dict.items():
            if isinstance(val, torch.Tensor) and val.dim() == 2:
                weight_key = key
                break

    if weight_key is None:
        return None

    weight_matrix = state_dict[weight_key]  # shape: (vocab_size, embed_dim)
    embedding = weight_matrix[idx].detach().cpu().numpy().tolist()
    return embedding


def get_embeddings_batch(
    words: List[str],
    model: Literal["cbow", "skipgram"] = "cbow",
) -> Dict[str, Optional[List[float]]]:
    """Return embeddings for a list of words (unknown words map to ``None``)."""
    result: Dict[str, Optional[List[float]]] = {}
    for w in words:
        result[w] = get_embedding(w, model=model)
    return result


def cosine_similarity(
    vec_a: List[float],
    vec_b: List[float],
) -> float:
    """Cosine similarity between two 100-dim vectors."""
    import numpy as np

    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)

    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest_neighbors(
    word: str,
    model: Literal["cbow", "skipgram"] = "cbow",
    k: int = 5,
) -> List[Tuple[str, float]]:
    """Return the *k* nearest neighbours of *word* using cosine similarity.

    If *word* is unknown, returns an empty list.
    """
    if model == "cbow":
        w2i, i2w = _cbow_vocab()
        state_dict = _cbow_state_dict()
    else:
        w2i, i2w = _skipgram_vocab()
        state_dict = _skipgram_state_dict()

    if word not in w2i:
        return []

    target_idx = w2i[word]

    # Find the embedding weight matrix key
    weight_key = None
    for key in state_dict.keys():
        if "embedding" in key.lower() or "weight" in key.lower():
            weight_key = key
            break
    if weight_key is None:
        for key, val in state_dict.items():
            if isinstance(val, torch.Tensor) and val.dim() == 2:
                weight_key = key
                break

    if weight_key is None:
        return []

    weight_matrix = state_dict[weight_key]  # shape: (vocab_size, embed_dim)

    # Compute cosine similarity against all other words
    similarities: List[Tuple[str, float]] = []
    target_vec = weight_matrix[target_idx]

    for w, idx in w2i.items():
        if w == word:
            continue
        vec = weight_matrix[idx]
        # Cosine similarity: dot product / (norm1 * norm2)
        sim = float(torch.dot(vec, target_vec) / (torch.norm(vec) * torch.norm(target_vec)))
        similarities.append((w, sim))

    # Sort descending by similarity and return top-k
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]


def compare_models() -> Dict[str, Dict[str, Any]]:
    """Return a side‑by‑side comparison of CBOW vs Skip-Gram metadata.

    This does *not* load every word vector – it returns the hyper‑parameter
    metadata that lives in the checkpoints.
    """
    cbow = _load_cbow()
    skip = _load_skipgram()

    def _extract(m: dict) -> Dict[str, Any]:
        return {
            "vocab_size": m.get("vocab_size"),
            "embed_dim": m.get("embed_dim"),
            "state_dict_keys": list(m.get("model_state_dict", {}).keys()),
            "seed": m.get("seed"),
            "dataset_file": m.get("dataset_file"),
            "text_column": m.get("text_column"),
        }

    return {
        "cbow": _extract(cbow),
        "skipgram": _extract(skip),
    }
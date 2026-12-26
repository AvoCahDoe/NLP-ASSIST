"""Native Word2Vec adapter for PDF NLP Assistant.

Implements the BaseAdapter interface and loads the trained CBOW/Skip-Gram
checkpoints from model resultats/. This adapter is registered through the
ModelManager and can be used through the existing execution architecture.

The checkpoints remain in ``model resultats/`` and are loaded directly from
their original locations.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from pdf_nlp_assistant.adapters.base import BaseAdapter
from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.registry.model_registry import ModelRecord

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CBOW_PATH = _PROJECT_ROOT / "model resultats" / "cbow_model.pt"
_SKIPGRAM_PATH = _PROJECT_ROOT / "model resultats" / "skipgram_model.pt"

# Cache per-model so we only load each checkpoint once per process.
_cbow_cache: Optional[Dict[str, Any]] = None
_skipgram_cache: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Helpers – load checkpoint once
# ---------------------------------------------------------------------------

def _load_cbow() -> Dict[str, Any]:
    global _cbow_cache
    if _cbow_cache is None:
        _cbow_cache = torch.load(str(_CBOW_PATH), weights_only=False)
    return _cbow_cache


def _load_skipgram() -> Dict[str, Any]:
    global _skipgram_cache
    if _skipgram_cache is None:
        _skipgram_cache = torch.load(str(_SKIPGRAM_PATH), weights_only=False)
    return _skipgram_cache


# ---------------------------------------------------------------------------
# Word2VecAdapter (BaseAdapter subclass)
# ---------------------------------------------------------------------------

class Word2VecAdapter(BaseAdapter):
    """Adapter for CBOW and Skip-Gram models trained on Arabic news.

    Loads the checkpoint from model resultats/ and provides inference through
    the BaseAdapter interface.
    """

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        super().__init__(record, device=device)
        # Determine which sub-model this adapter serves based on the record id.
        # Expected record ids: "word2vec-cbow" or "word2vec-skipgram"
        self.sub_model = record.id.split("-")[-1]  # "cbow" or "skipgram"

    # ------------------------------------------------------------------
    # Loading – load the checkpoint into memory
    # --------------------------------------------------------------------------

    def load(self) -> None:
        """Load the checkpoint into memory.

        The actual weight matrices are stored in the checkpoint; we keep
        them in instance variables for later inference via the service layer.
        """
        # Load the checkpoint (only once per adapter instance)
        if self.sub_model == "cbow":
            cbow = _load_cbow()
            self._vocab_size = cbow.get("vocab_size", 19733)
            self._embed_dim = cbow.get("embed_dim", 100)
            self._word_to_idx = cbow.get("word_to_idx", {})
            self._idx_to_word = cbow.get("idx_to_word", {})
            self._state_dict = cbow.get("model_state_dict", {})
        else:
            skip = _load_skipgram()
            self._vocab_size = skip.get("vocab_size", 19733)
            self._embed_dim = skip.get("embed_dim", 100)
            self._word_to_idx = skip.get("word_to_idx", {})
            self._idx_to_word = skip.get("idx_to_word", {})
            self._state_dict = skip.get("model_state_dict", {})

        self._loaded = True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def run(
        self,
        task_name: str,
        payload: Dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        """Execute the Word2Vec adapter for the given task.

        Supported tasks:
        - ``word_embedding``: return 100-dim vector for a word
        - ``cosine_similarity``: similarity between two words
        - ``nearest_neighbors``: find k nearest neighbours
        - ``compare_models``: CBOW vs Skip-Gram metadata

        If the requested task is not supported, returns a ``SKIPPED`` result.
        """
        task = task_name.lower()
        payload = payload or {}

        # ---- word_embedding ----
        if task == "word_embedding":
            word = payload.get("word", "")
            if not word:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'word' payload"],
                )
            emb = self._get_embedding(word)
            if emb is None:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=[f"word '{word}' not in vocabulary"],
                )
            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "word": word,
                    "embedding": emb,
                    "embedding_dim": len(emb),
                    "model": self.sub_model,
                },
                execution_metadata={"real_inference": True},
            )

        # ---- cosine_similarity ----
        if task == "cosine_similarity":
            word_a = payload.get("word_a", "")
            word_b = payload.get("word_b", "")
            if not word_a or not word_b:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'word_a' or 'word_b' payload"],
                )
            emb_a = self._get_embedding(word_a)
            emb_b = self._get_embedding(word_b)
            if emb_a is None or emb_b is None:
                missing = [w for w in (word_a, word_b) if self._get_embedding(w) is None]
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=[f"words not in vocabulary: {missing}"],
                )
            sim = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "word_a": word_a,
                    "word_b": word_b,
                    "cosine_similarity": sim,
                    "model": self.sub_model,
                },
                execution_metadata={"real_inference": True},
            )

        # ---- nearest_neighbors ----
        if task == "nearest_neighbors":
            word = payload.get("word", "")
            k = min(max(int(payload.get("k", 5)), 1), 50)
            if not word:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'word' payload"],
                )
            neighbors = self._nearest_neighbors(word, k=k)
            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "word": word,
                    "neighbors": neighbors,
                    "k": k,
                    "model": self.sub_model,
                },
                execution_metadata={"real_inference": True},
            )

        # ---- compare_models ----
        if task == "compare_models":
            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={"comparison": self._compare_models()},
                execution_metadata={"real_inference": True},
            )

        # Unsupported task
        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=self.record.id,
            warnings=[f"Task '{task_name}' not supported by Word2Vec adapter"],
            execution_metadata={"real_inference": False},
        )

    # ------------------------------------------------------------------
    # Helpers – vocabulary and vector access
    # --------------------------------------------------------------------------

    def _get_embedding(self, word: str) -> Optional[List[float]]:
        """Return the 100-dim embedding vector for *word*, or None if OOV."""
        idx = self._word_to_idx.get(word)
        if idx is None:
            return None
        # Retrieve the weight row from the embedding matrix.
        # The checkpoint stores the embedding matrix as part of state_dict;
        # look for keys that suggest an embedding weight matrix.
        weight_key = None
        for key in self._state_dict.keys():
            if "embedding" in key.lower() or "weight" in key.lower():
                weight_key = key
                break
        if weight_key is None:
            # Fallback: find the first 2-D tensor (vocab_size x embed_dim)
            for key, val in self._state_dict.items():
                if isinstance(val, torch.Tensor) and val.dim() == 2:
                    weight_key = key
                    break
        if weight_key is None:
            return None
        weight_matrix = self._state_dict[weight_key]  # shape: (vocab_size, embed_dim)
        embedding = weight_matrix[idx].detach().cpu().numpy().tolist()
        return embedding

    def _nearest_neighbors(self, word: str, k: int) -> List[Tuple[str, float]]:
        """Return the *k* nearest neighbours of *word* using cosine similarity.

        If *word* is unknown, returns an empty list.
        """
        if word not in self._word_to_idx:
            return []

        idx = self._word_to_idx[word]
        # Find the embedding vector for the target word
        weight_key = None
        for key in self._state_dict.keys():
            if "embedding" in key.lower() or "weight" in key.lower():
                weight_key = key
                break
        if weight_key is None:
            for key, val in self._state_dict.items():
                if isinstance(val, torch.Tensor) and val.dim() == 2:
                    weight_key = key
                    break
        if weight_key is None:
            return []

        weight_matrix = self._state_dict[weight_key]  # (vocab_size, embed_dim)
        target_vec = weight_matrix[idx]

        similarities: List[Tuple[str, float]] = []
        for w, idx2 in self._word_to_idx.items():
            if w == word:
                continue
            vec = weight_matrix[idx2]
            sim = float(np.dot(vec, target_vec) / (np.linalg.norm(vec) * np.linalg.norm(target_vec)))
            similarities.append((w, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]

    def _compare_models(self) -> Dict[str, Dict[str, Any]]:
        """Return side-by-side CBOW vs Skip-Gram metadata."""

        def _extract(m: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "vocab_size": m.get("vocab_size"),
                "embed_dim": m.get("embed_dim"),
                "state_dict_keys": list(m.get("model_state_dict", {}).keys()),
                "seed": m.get("seed"),
                "dataset_file": m.get("dataset_file"),
                "text_column": m.get("text_column"),
            }

        cbow = _load_cbow()
        skip = _load_skipgram()
        return {
            "cbow": _extract(cbow),
            "skipgram": _extract(skip),
        }


# ---------------------------------------------------------------------------
# Executor builder – register with the orchestrator
# ---------------------------------------------------------------------------

def build_word2vec_executor(record: ModelRecord, manager) -> Any:
    """Return a callable that the orchestrator can use for this model."""

    adapter = Word2VecAdapter(record)

    def executor(_task, _context: dict[str, Any]) -> ModuleResult:
        # The adapter is loaded via get_or_load → load() path.
        # We simply delegate to ``adapter.run()`` with the task name from
        # the planned task definition.
        return adapter.run(_task.name, {}, task_id=_task.name)

    return executor
"""Word2Vec adapter for PDF NLP Assistant.

Wraps the trained CBOW/Skip-Gram checkpoints from ``model resultats/``
and implements the ``BaseAdapter`` interface so the orchestrator can
load and use them through the declarative pipeline.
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
from pdf_nlp_assistant.services.word2vec_service import (
    compare_models,
    cosine_similarity,
    get_embedding,
    nearest_neighbors,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CBOW_PATH = _PROJECT_ROOT / "model resultats" / "cbow_model.pt"
_SKIPGRAM_PATH = _PROJECT_ROOT / "model resultats" / "skipgram_model.pt"

# Cache per-model so we only load each checkpoint once.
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
    """Adapter for CBOW and Skip-Gram models trained on Arabic news."""

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        super().__init__(record, device=device)
        # Determine which sub-model (cbow or skipgram) this adapter serves.
        # The ``record.id`` is expected to be either ``"word2vec-cbow"`` or
        # ``"word2vec-skipgram"``.
        self.sub_model = record.id.split("-")[-1]  # "cbow" or "skipgram"

    # ------------------------------------------------------------------
    # Loading – the real work happens here (lazy, gate-protected)
    # --------------------------------------------------------------------------

    def load(self) -> None:
        """Load the checkpoint into memory; marks ``self._loaded = True``."""
        # The actual weight matrices are stored in the checkpoint; we keep
        # them in ``self.record`` for later inference via the service layer.
        # No heavy TensorFlow/PyTorch graph construction at adapter level.
        super().load()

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
            emb = get_embedding(word, model=self.sub_model)  # type: ignore[name-defined]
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
            emb_a = get_embedding(word_a, model=self.sub_model)
            emb_b = get_embedding(word_b, model=self.sub_model)
            if emb_a is None or emb_b is None:
                missing = [w for w in (word_a, word_b) if get_embedding(w, model=self.sub_model) is None]
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=[f"words not in vocabulary: {missing}"],
                )
            sim = cosine_similarity(emb_a, emb_b)  # type: ignore[name-defined]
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
            k = min(max(int(payload.get("k", 5)), 1), 50)  # clamp [1, 50]
            if not word:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'word' payload"],
                )
            neighbors = nearest_neighbors(word, model=self.sub_model, k=k)  # type: ignore[name-defined]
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
            cmp = compare_models()  # type: ignore[name-defined]
            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={"comparison": cmp},
                execution_metadata={"real_inference": True},
            )

        # ------------------------------------------------------------------
        # Unsupported task
        # ------------------------------------------------------------------
        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=self.record.id,
            warnings=[f"Task '{task_name}' not supported by Word2Vec adapter"],
            execution_metadata={"real_inference": False},
        )


# ---------------------------------------------------------------------------
# Module-level executor helper – used by the orchestrator.
# ---------------------------------------------------------------------------

def build_word2vec_executor(record: ModelRecord, manager) -> Any:
    """Return a callable that the orchestrator can use for this model."""
    adapter = Word2VecAdapter(record)

    def executor(_task, _context: dict[str, Any]) -> ModuleResult:
        # The adapter is already loaded via get_or_load → load() path.
        # We simply delegate to ``adapter.run()``.
        # The task name comes from the planned task definition.
        return adapter.run(_task.name, {}, task_id=_task.name)

    return executor
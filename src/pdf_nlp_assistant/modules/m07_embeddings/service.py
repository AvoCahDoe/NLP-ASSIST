"""Embedding service with sparse TF-IDF and dense sentence-transformers support.

- Sparse TF-IDF retrieval (existing behavior, never removed).
- Dense multilingual MiniLM embeddings (new, optional).
- Lazy model loading; falls back gracefully if weights are unavailable.
- Arabic, French and English support.
- Vector normalization and cosine similarity.
- PDF chunking with page-reference preservation.
- Hybrid search (weighted TF-IDF + dense).
- Model registry and License Gate aware.

All heavy operations are CPU-only. Model loading is lazy; if the
pretrained weights are not present locally the service simply uses
TF-IDF sparse vectors and reports the dense model as unavailable.
"""

from __future__ import annotations

import importlib.util
import os
import gc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_nlp_assistant.runtime.local_weights import (
    cached_transformer_directory,
    has_tokenizer_assets,
    has_transformer_weights,
)

# ---- Sentence-Transformers (dense) ----

_SENTENCE_TRANSFORMERS_IMPORTED = importlib.util.find_spec("sentence_transformers") is not None

# The multilingual MiniLM model: 384 dims, Arabic/French/English support.
# Cached locally after first download; lightweight for CPU.
# Official model card: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
# License: Apache-2.0, commercial-friendly.
# Capabilities: same-language semantic similarity for Arabic, French, English.
# Cross-lingual retrieval possible when texts share entities/topics, but not
# guaranteed for general cross-lingual queries.
_DENSE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_DENSE_DIMENSIONS = 384
_DENSE_MAX_CHARS = 50_000
_DENSE_MODEL_SPECS = {
    "minilm-multilingual": {
        "repo": _DENSE_MODEL_NAME,
        "dimensions": 384,
        "label": "MiniLM multilingue",
        "memory_mb": 620.0,
    },
    "bge-m3": {
        "repo": "BAAI/bge-m3",
        "dimensions": 1024,
        "label": "BGE-M3",
        "memory_mb": 3000.0,
    },
    "e5-large": {
        "repo": "intfloat/multilingual-e5-large",
        "dimensions": 1024,
        "label": "Multilingual E5 Large",
        "memory_mb": 3000.0,
    },
    "labse": {
        "repo": "sentence-transformers/LaBSE",
        "dimensions": 768,
        "label": "LaBSE",
        "memory_mb": 1800.0,
    },
    "xlm-roberta-base": {
        "repo": "FacebookAI/xlm-roberta-base",
        "dimensions": 768,
        "label": "XLM-R base encoder",
        "memory_mb": 2100.0,
    },
}

_dense_model: Any | None = None
_dense_load_error: str | None = None


def _load_dense_model() -> Any | None:
    """Load the sentence-transformers MiniLM model lazily.

    Returns the model object, or None if it cannot be loaded.
    Errors are captured in _dense_load_error for reporting.
    """
    global _dense_model, _dense_load_error

    if _dense_model is not None:
        return _dense_model

    if not _SENTENCE_TRANSFORMERS_IMPORTED:
        _dense_load_error = "sentence-transformers package not installed"
        return None

    try:
        from sentence_transformers import SentenceTransformer

        # Use the global multilingual model name
        model = SentenceTransformer(
            _DENSE_MODEL_NAME, device="cpu", local_files_only=True
        )
        _dense_model = model
        _dense_load_error = None
        return _dense_model

    except Exception:  # noqa: BLE001
        _dense_model = None
        _dense_load_error = "failed to load dense model"
        return None


def _unload_module_dense_model() -> None:
    global _dense_model
    if _dense_model is not None:
        _dense_model = None
        gc.collect()


def get_dense_model_info() -> dict[str, Any]:
    """Return info about the dense model availability and configuration."""
    cached_path = cached_transformer_directory(_DENSE_MODEL_NAME)
    available = (
        _SENTENCE_TRANSFORMERS_IMPORTED
        and cached_path is not None
        and has_transformer_weights(cached_path)
        and has_tokenizer_assets(cached_path)
    )
    return {
        "model_id": _DENSE_MODEL_NAME,
        "dimensions": _DENSE_DIMENSIONS,
        "languages": ["ar", "fr", "en"],
        "normalized": True,
        "available": available,
        "load_error": _dense_load_error,
    }


def _encode_texts(texts: list[str]) -> np.ndarray | None:
    """Encode a list of texts using the dense model.

    Returns a float32 numpy array of shape (num_texts, 384) with L2-normalized
    vectors, or None if the model is unavailable.
    """
    model = _load_dense_model()
    if model is None:
        return None
    try:
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings
    except Exception:  # noqa: BLE001
        return None
    finally:
        _unload_module_dense_model()


# ---- Chunking helpers ----

def chunk_text(
    text: str,
    max_chars: int = _DENSE_MAX_CHARS,
    overlap: int = 0,
) -> list[dict[str, Any]]:
    """Split *text* into overlapping character‑based chunks.

    Returns a list of dicts with ``text`` and ``char_span`` (start, end).
    The last chunk may be shorter than *max_chars*.
    Overlap prevents losing entities at chunk boundaries.
    """
    if not text:
        return []
    text = text.strip()
    if not text:
        return []

    max_c = max_chars or 1
    chunks: list[dict[str, Any]] = []
    start = 0
    txt_len = len(text)

    while start < txt_len:
        end = min(start + max_c, txt_len)
        chunk_text = text[start:end]
        chunks.append({"text": chunk_text, "char_span": (start, end)})
        if end == txt_len:
            break
        # move forward with overlap
        start = max(start + 1, end - overlap) if overlap > 0 else end

    return chunks


# ---- Embedding generation ----

def embed(
    texts: list[str],
    *,
    method: str = "auto",
) -> dict[str, Any]:
    """Generate embeddings for *texts* using sparse TF-IDF or dense MiniLM.

    Parameters
    ----------
    texts:
        Non‑empty list of strings (max ``MAX_BATCH`` items).
    method:
        ``"auto"`` — try dense first; if the model is unavailable fall back to
        TF-IDF.  ``"sparse"`` — force TF-IDF only.  ``"dense"`` — force dense
        only (raises if the dense model is unavailable).

    Returns a dict with::

        model_id: str           – the model identifier that produced the vectors.
        representation: str     – human‑readable description.
        dimensions: int         – vector dimensionality.
        vectors: list[float]    – embedded vectors as nested lists (JSON‑safe).
        batch_size: int         – number of input texts.
    """
    if method not in {"auto", "dense", "sparse"}:
        raise ValueError("method must be 'auto', 'dense', or 'sparse'")
    if not texts or len(texts) > 128:
        raise ValueError("batch size must be 1..128")

    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        raise ValueError("no valid texts to embed")

    # ---- Dense path ----
    if method in ("dense", "auto"):
        dense_vecs = _encode_texts(cleaned)
        if dense_vecs is not None:
            return {
                "model_id": _DENSE_MODEL_NAME,
                "representation": "pretrained dense multilingual MiniLM",
                "dimensions": int(dense_vecs.shape[1]),
                "vectors": dense_vecs.tolist(),
                "batch_size": len(cleaned),
            }
        if method == "dense":
            raise ValueError(
                f"dense model unavailable: {_dense_load_error or 'local weights are missing'}"
            )

    # ---- Sparse TF-IDF path (always available) ----
    vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(cleaned)
    # Convert sparse to a JSON‑compatible representation
    vectors: list[list[float]] = []
    weights: list[list[float]] = []
    for row in matrix:
        indices = row.indices.tolist()
        data = row.data.tolist()
        vectors.append(indices)  # sparse indices; consumer can gather values
        weights.append(data)

    return {
        "model_id": "tfidf-sparse-local",
        "representation": "sparse TF-IDF (not pretrained dense embeddings)",
        "dimensions": int(matrix.shape[1]),
        "vectors": vectors,
        "weights": weights,
        "batch_size": len(cleaned),
    }


def similarity(
    left: str,
    right: str,
    *,
    method: str = "auto",
) -> dict[str, Any]:
    """Compute cosine similarity between two texts.

    Uses dense MiniLM embeddings when available; otherwise falls back to
    sparse TF-IDF cosine similarity.  The score is always clipped to [0, 1].

    Parameters
    ----------
    left:
        First text.
    right:
        Second text.
    method:
        ``"auto"`` — try dense first, fall back to TF-IDF.
        ``"dense"`` — dense only (error if model unavailable).
        ``"sparse"`` — TF-IDF only.

    Returns a dict with::

        similarity: float       – clipped cosine similarity in [0, 1].
        model_id: str         – the model that produced the score.
        representation: str   – human‑readable description.
        dimensions: int       – vector dimensionality.
    """
    if method not in {"auto", "dense", "sparse"}:
        raise ValueError("method must be 'auto', 'dense', or 'sparse'")
    left, right = str(left or "").strip(), str(right or "").strip()
    if not left or not right:
        raise ValueError("both texts must be non-empty")

    if method in ("dense", "auto"):
        model = _load_dense_model()
        if model is not None:
            try:
                vectors = model.encode(
                    [left, right],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                sim = float(np.clip(vectors[0] @ vectors[1], 0.0, 1.0))
                return {
                    "similarity": sim,
                    "model_id": _DENSE_MODEL_NAME,
                    "representation": "pretrained dense multilingual MiniLM",
                    "dimensions": int(vectors.shape[1]),
                }
            finally:
                _unload_module_dense_model()
        if method == "dense":
            raise ValueError(
                f"dense model unavailable: {_dense_load_error or 'local weights are missing'}"
            )

    # Sparse TF-IDF fallback
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosim
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([left, right])
    sim = float(np.clip(_sklearn_cosim(v[0], v[1])[0, 0], 0.0, 1.0))
    return {
        "similarity": sim,
        "model_id": "tfidf-sparse-local",
        "representation": "sparse TF-IDF cosine",
        "dimensions": int(v.shape[1]),
    }


# ---- Document indexing / search ----

class EmbeddingService:
    """Handles TF-IDF indexing and optional dense retrieval.

    The service is stateful per process: after ``index()`` is called the
    internal TF-IDF matrix is populated and ``search()`` works immediately.
    Dense embedding retrieval is available if the MiniLM model has been
    loaded (see ``dense_available`` and ``dense_model_info()``).
    """

    MAX_BATCH = 128
    MAX_CHARS = 50_000

    def __init__(
        self,
        cache_dir=None,
        resources=None,
        gate=None,
        registry=None,
        weights_dir=None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else Path("cache")
        self.artifact = self.cache_dir / "sparse_index.joblib"
        self.resources = resources
        self.gate = gate
        self.registry = registry
        self.weights_dir = (
            Path(weights_dir)
            if weights_dir is not None
            else Path.cwd() / "storage" / "models"
        )
        self.vectorizer: Any | None = None
        self.matrix: np.ndarray | None = None
        self.documents: list[dict[str, Any]] = []
        self._dense_model = None  # loaded on first need
        self._dense_model_id = "minilm-multilingual"
        self._dense_loaded_model_id: str | None = None
        self._dense_resource_acquired = False
        self._dense_load_error: str | None = None

        # Load existing index if present
        self._load()

    # ---- Dense model access ----

    @property
    def dense_model_id(self) -> str:
        return self._dense_model_id

    def _model_path(self, model_id: str) -> Path:
        return self.weights_dir / "phase2" / model_id

    def _model_record(self, model_id: str):
        return self.registry.maybe_get(model_id) if self.registry is not None else None

    def _dense_status(self, model_id: str) -> dict[str, Any]:
        spec = _DENSE_MODEL_SPECS[model_id]
        if model_id == "minilm-multilingual":
            model_path = cached_transformer_directory(spec["repo"])
        elif model_id == "xlm-roberta-base":
            model_path = cached_transformer_directory(spec["repo"])
            if model_path is None:
                model_path = cached_transformer_directory("xlm-roberta-base")
        else:
            model_path = self._model_path(model_id)
        weights_present = model_path is not None and model_path.is_dir() and any(
            (model_path / name).is_file()
            for name in ("model.safetensors", "pytorch_model.bin")
        )
        tokenizer_present = model_path is not None and model_path.is_dir() and any(
            (model_path / name).is_file()
            for name in ("tokenizer.json", "vocab.txt", "sentencepiece.bpe.model")
        )
        reason = None
        record = self._model_record(model_id)
        if self.gate is not None and record is not None:
            decision = self.gate.evaluate(record)
            if not decision.allowed:
                reason = decision.reason
        if reason is None and not _SENTENCE_TRANSFORMERS_IMPORTED:
            reason = "sentence-transformers package is not installed"
        if reason is None and not weights_present:
            reason = f"verified local weights missing: {model_path or 'local cache'}"
        if reason is None and not tokenizer_present:
            reason = f"local tokenizer assets missing: {model_path or 'local cache'}"
        if reason is None and self.resources is not None and record is not None:
            decision = self.resources.evaluate_load(
                model_id=model_id,
                memory_est_mb=record.memory_est_mb or spec["memory_mb"],
                heavy=record.is_heavy(
                    self.resources.settings.resources.heavy_model_threshold_mb
                ),
                device=["CPU"],
            )
            if not decision.allowed:
                reason = decision.reason
        return {
            "model_id": model_id,
            "repo": spec["repo"],
            "label": spec["label"],
            "dimensions": spec["dimensions"],
            "available": reason is None,
            "reason": reason,
            "weights_path": str(model_path) if model_path is not None else None,
            "weights_present": weights_present,
            "tokenizer_present": tokenizer_present,
            "license": record.license if record is not None else None,
            "license_status": record.license_status if record is not None else None,
        }

    def dense_model_options(self) -> list[dict[str, Any]]:
        return [
            self._dense_status(model_id)
            for model_id in _DENSE_MODEL_SPECS
        ]

    def _unload_dense_model(self) -> None:
        global _dense_model
        if self._dense_model is None:
            return
        if (
            self._dense_loaded_model_id == "minilm-multilingual"
            and _dense_model is self._dense_model
        ):
            _unload_module_dense_model()
        if self._dense_resource_acquired and self.resources is not None:
            self.resources.release(self._dense_loaded_model_id or self._dense_model_id)
        self._dense_model = None
        self._dense_loaded_model_id = None
        self._dense_resource_acquired = False
        gc.collect()

    def select_dense_model(self, model_id: str) -> None:
        if model_id not in _DENSE_MODEL_SPECS:
            raise ValueError(f"unsupported dense model: {model_id}")
        if model_id != self._dense_model_id:
            self._unload_dense_model()
            self._dense_model_id = model_id
            self._dense_load_error = None

    class _XLMRBaseEncoder:
        def __init__(self, model_path: str) -> None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True
            )
            self.model = AutoModel.from_pretrained(
                model_path, local_files_only=True
            ).to("cpu").eval()

        def encode(
            self,
            texts: list[str],
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
            convert_to_numpy: bool = True,
            batch_size: int = 4,
        ) -> np.ndarray:
            import torch
            vectors: list[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                with torch.inference_mode():
                    hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy())
            return np.concatenate(vectors, axis=0).astype(np.float32)

    def _ensure_dense_model(self, model_id: str):
        if self._dense_model is not None and self._dense_loaded_model_id == model_id:
            return self._dense_model
        self._unload_dense_model()
        status = self._dense_status(model_id)
        if not status["available"]:
            self._dense_load_error = str(status["reason"] or "dense model unavailable")
            raise ValueError(f"dense model unavailable: {self._dense_load_error}")
        record = self._model_record(model_id)
        acquired = False
        try:
            if self.gate is not None and record is not None:
                self.gate.ensure(record)
            if self.resources is not None and record is not None:
                self.resources.acquire(
                    model_id,
                    memory_est_mb=record.memory_est_mb
                    or _DENSE_MODEL_SPECS[model_id]["memory_mb"],
                    heavy=record.is_heavy(
                        self.resources.settings.resources.heavy_model_threshold_mb
                    ),
                    device=["CPU"],
                )
                acquired = True
            model_path = status["weights_path"]
            if not model_path:
                raise ValueError(f"local model path missing for {model_id}")
            if model_id == "xlm-roberta-base":
                model = self._XLMRBaseEncoder(model_path)
            else:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(
                    model_path,
                    device="cpu",
                    local_files_only=True,
                    trust_remote_code=False,
                )
                model.eval()
        except Exception as exc:
            if acquired and self.resources is not None:
                self.resources.release(model_id)
            self._dense_load_error = f"{type(exc).__name__}: {exc}"
            raise ValueError(
                f"dense model loading failed for {model_id}: {self._dense_load_error}"
            ) from exc
        self._dense_model = model
        self._dense_loaded_model_id = model_id
        self._dense_resource_acquired = acquired
        self._dense_load_error = None
        return model

    def _encode_for_model(self, texts: list[str], model_id: str) -> np.ndarray:
        model = self._ensure_dense_model(model_id)
        encoded = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
            batch_size=4,
        )
        return np.asarray(encoded, dtype=np.float32)

    @property
    def dense_available(self) -> bool:
        """Whether the selected dense model has local assets and can be admitted."""
        if self._dense_model is not None:
            return True
        status = self._dense_status(self._dense_model_id)
        self._dense_load_error = status.get("reason")
        return bool(status["available"])

    @property
    def dense_load_error(self) -> str | None:
        return self._dense_load_error

    def dense_model_info(self) -> dict[str, Any]:
        """Return metadata about the dense model availability."""
        info = self._dense_status(self._dense_model_id)
        info["normalized"] = True
        info["languages"] = ["ar", "fr", "en"]
        info["load_error"] = self._dense_load_error
        info["index_documents"] = len(self.documents)
        info["index_persisted"] = self.artifact.exists()
        info["fallback"] = "TF-IDF sparse cosine"
        return info

    # ---- Loading / indexing ----

    def _load(self) -> None:
        """Load the persisted TF-IDF index from ``self.artifact`` if it exists."""
        if self.artifact.exists():
            item = joblib.load(self.artifact)
            self.vectorizer = item.get("vectorizer")
            self.matrix = item.get("matrix")
            self.documents = item.get("documents", [])

    def index(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Index a list of documents for TF-IDF sparse retrieval.

        Each document dict should have at least ``id`` and ``text`` keys.
        The ``text`` may contain page‑reference information that callers
        preserve; the service does not enforce a specific schema beyond
        non‑empty ``text``.

        Chunks / pages are stored as separate document entries so that
        retrieval can return page‑level results.

        Returns a dict with the number of indexed documents and the
        sparse‑matrix dimensionality.
        """
        if not documents or len(documents) > self.MAX_BATCH:
            raise ValueError(f"batch size must be 1..{self.MAX_BATCH}")

        # Build a flat list of document entries; preserve any existing id/text.
        combined: dict[str, dict[str, Any]] = {}
        for doc in documents:
            identifier = str(doc.get("id", ""))
            content = self._text(doc.get("text", ""))
            if not identifier or not content:
                raise ValueError("each indexed document needs id and non-empty text")
            if len(content) > self.MAX_CHARS:
                raise ValueError("document exceeds character limit")
            # Keep the first entry for a given id; later entries can add pages.
            if identifier not in combined:
                combined[identifier] = {"id": identifier, "text": content}

        self.documents = list(combined.values())

        # Build TF-IDF index
        self.vectorizer = TfidfVectorizer(max_features=100_000, ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([doc["text"] for doc in self.documents])

        # Persist for next run
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self.vectorizer, "matrix": self.matrix, "documents": self.documents},
            self.artifact,
        )

        return {
            "indexed_documents": len(self.documents),
            "dimensions": int(self.matrix.shape[1]),
            "artifact": str(self.artifact),
        }

    # ---- Search (sparse TF-IDF) ----

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Retrieve the top‑k documents similar to *query* using TF-IDF.

        Returns a dict with a list of result dicts containing the document
        ``id``, the chunk ``text``, the similarity ``score`` and the
        ``rank`` (1‑based).
        """
        query = self._text(query)
        if not query:
            raise ValueError("query must not be empty")
        if len(query) > self.MAX_CHARS:
            raise ValueError("query exceeds character limit")
        if not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ValueError("top_k must be 1..50")
        if self.vectorizer is None or self.matrix is None:
            return {"results": [], "model_id": "tfidf-sparse-index", "representation": "sparse TF-IDF", "warning": "index is empty"}

        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(-scores)[: min(top_k, len(scores))]
        return {
            "results": [
                {
                    "id": self.documents[i]["id"],
                    "text": self.documents[i]["text"],
                    "score": float(scores[i]),
                    "rank": rank + 1,
                }
                for rank, i in enumerate(order)
            ],
            "model_id": "tfidf-sparse-index",
            "representation": "sparse TF-IDF cosine",
            "dimensions": int(self.matrix.shape[1]),
        }

    # ---- Dense semantic search ----

    def dense_search(
        self, query: str, top_k: int = 5, *, model_id: str | None = None
    ) -> dict[str, Any]:
        """Retrieve the top‑k documents using the selected dense model.

        The query and document chunks are embedded with the same
        sentence-transformers model; cosine similarity is computed in that
        model's normalized vector space.

        Returns a dict with the same shape as ``search()``.
        """
        query = self._text(query)
        if not query:
            raise ValueError("query must not be empty")
        if len(query) > self.MAX_CHARS:
            raise ValueError("query exceeds character limit")
        if not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ValueError("top_k must be 1..50")
        selected_model = model_id or self._dense_model_id
        self.select_dense_model(selected_model)
        spec = _DENSE_MODEL_SPECS[selected_model]
        output_model_id = (
            _DENSE_MODEL_NAME
            if selected_model == "minilm-multilingual"
            else selected_model
        )

        if not self.documents:
            return {
                "results": [],
                "model_id": output_model_id,
                "representation": f"pretrained dense {spec['label']}",
                "warning": "index is empty",
                "dimensions": spec["dimensions"],
            }

        if self.dense_available is False:
            return {
                "results": [],
                "model_id": output_model_id,
                "representation": f"pretrained dense {spec['label']}",
                "warning": f"dense model unavailable: {self._dense_load_error}",
                "dimensions": spec["dimensions"],
            }
        try:
            return self._dense_search_loaded(query, top_k, selected_model, spec)
        finally:
            self._unload_dense_model()

    def _dense_search_loaded(
        self, query: str, top_k: int, selected_model: str, spec: dict[str, Any]
    ) -> dict[str, Any]:
        output_model_id = (
            _DENSE_MODEL_NAME
            if selected_model == "minilm-multilingual"
            else selected_model
        )
        # Chunk the existing documents if they aren't already chunked.
        # We treat each stored document text as a single chunk for now;
        # callers who need finer granularity should index pre‑chunked pieces.
        query_text = f"query: {query}" if selected_model == "e5-large" else query
        query_embeddings = self._encode_for_model([query_text], selected_model)

        # Embed every stored document text
        doc_texts: list[str] = [doc.get("text", "") for doc in self.documents]
        if selected_model == "e5-large":
            doc_texts = [f"passage: {text}" for text in doc_texts]
        doc_embeddings = self._encode_for_model(doc_texts, selected_model)

        # Cosine similarity between query and each document
        sim_scores = np.dot(query_embeddings, doc_embeddings.T).ravel()
        order = np.argsort(-sim_scores)[: min(top_k, len(sim_scores))]

        results = []
        for idx in order:
            doc = self.documents[idx]
            results.append(
                {
                    "id": doc.get("id", ""),
                    "text": doc.get("text", ""),
                    "score": float(np.clip(sim_scores[idx], 0.0, 1.0)),
                    "rank": len(results) + 1,
                }
            )

        return {
            "results": results,
            "model_id": output_model_id,
            "representation": f"pretrained dense {spec['label']}",
            "dimensions": int(query_embeddings.shape[1]),
        }

    # ---- Hybrid search (weighted TF-IDF + dense) ----

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 0.5,
        *,
        method: str = "cosine",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Combine TF-IDF and dense semantic scores.

        *dense_weight* controls the influence of the dense similarity
        (0.0 = TF-IDF only, 1.0 = dense only).  The final rank order is
        determined by the combined score.

        .. note::
            If either retrieval mode is unavailable the method gracefully
            falls back to the available one.
        """
        if dense_weight is None:
            dense_weight = 0.5

        # Retrieve from both modes
        tfidf_result = self.search(query, top_k=top_k)
        dense_result = self.dense_search(query, top_k=top_k, model_id=model_id)

        tfidf_scores: dict[str, float] = {}
        for r in tfidf_result.get("results", []):
            tfidf_scores[r["id"]] = r["score"]

        dense_scores: dict[str, float] = {}
        for r in dense_result.get("results", []):
            dense_scores[r["id"]] = r["score"]

        # Combine
        all_ids = set(tfidf_scores.keys()) | set(dense_scores.keys())
        combined: list[dict[str, Any]] = []
        for doc_id in all_ids:
            tf = tfidf_scores.get(doc_id, 0.0)
            d = dense_scores.get(doc_id, 0.0)
            combined_score = dense_weight * d + (1.0 - dense_weight) * tf
            combined.append(
                {
                    "id": doc_id,
                    "text": next(
                        (d.get("text", "") for d in self.documents if d.get("id") == doc_id),
                        "",
                    ),
                    "score": combined_score,
                    "rank": len(combined) + 1,
                    "tfidf_score": tf,
                    "dense_score": d,
                }
            )

        # Sort by combined score descending
        combined.sort(key=lambda x: x["score"], reverse=True)
        for i, item in enumerate(combined):
            item["rank"] = i + 1

        return {
            "results": combined,
            "model_id": "hybrid-tfidf-dense",
            "representation": (
                f"weighted TF-IDF + dense "
                f"{_DENSE_MODEL_SPECS[self._dense_model_id]['label']}"
            ),
            "dimensions": _DENSE_MODEL_SPECS[self._dense_model_id]["dimensions"],
            "dense_weight": dense_weight,
        }

    # ---- Text normalisation helper ----

    @staticmethod
    def _text(value: str) -> str:
        """Normalise whitespace in a text snippet."""
        import re
        return re.sub(r"\s+", " ", str(value or "")).strip()

    # ---- Public API methods for FastAPI integration ----

    def info(self) -> dict[str, Any]:
        """Return embedding service model info (alias for dense_model_info)."""
        info = self.dense_model_info()
        info["models"] = self.dense_model_options()
        return info

    def embed(
        self,
        texts: list[str],
        *,
        method: str = "auto",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate embeddings for a list of texts (convenience wrapper)."""
        if method not in {"auto", "dense", "sparse"}:
            raise ValueError("method must be 'auto', 'dense', or 'sparse'")
        if not texts or len(texts) > self.MAX_BATCH:
            raise ValueError(f"batch size must be 1..{self.MAX_BATCH}")
        cleaned = [text.strip() for text in texts if text and text.strip()]
        if not cleaned:
            raise ValueError("no valid texts to embed")
        selected_model = model_id or self._dense_model_id
        self.select_dense_model(selected_model)
        if method in {"auto", "dense"}:
            try:
                vectors = self._encode_for_model(cleaned, selected_model)
                return {
                    "model_id": (
                        _DENSE_MODEL_NAME
                        if selected_model == "minilm-multilingual"
                        else selected_model
                    ),
                    "representation": (
                        f"pretrained dense {_DENSE_MODEL_SPECS[selected_model]['label']}"
                    ),
                    "dimensions": int(vectors.shape[1]),
                    "vectors": vectors.tolist(),
                    "batch_size": len(cleaned),
                }
            except ValueError:
                if method == "dense":
                    raise
            finally:
                self._unload_dense_model()
        return embed(cleaned, method="sparse")

    def similarity(
        self,
        left: str,
        right: str,
        *,
        method: str = "auto",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute text similarity using the selected dense or sparse model."""
        if method not in {"auto", "dense", "sparse"}:
            raise ValueError("method must be 'auto', 'dense', or 'sparse'")
        left, right = str(left or "").strip(), str(right or "").strip()
        if not left or not right:
            raise ValueError("both texts must be non-empty")
        selected_model = model_id or self._dense_model_id
        self.select_dense_model(selected_model)
        if method in {"auto", "dense"}:
            try:
                vectors = self._encode_for_model([left, right], selected_model)
                return {
                    "similarity": float(np.clip(vectors[0] @ vectors[1], 0.0, 1.0)),
                    "model_id": (
                        _DENSE_MODEL_NAME
                        if selected_model == "minilm-multilingual"
                        else selected_model
                    ),
                    "representation": (
                        f"pretrained dense {_DENSE_MODEL_SPECS[selected_model]['label']}"
                    ),
                    "dimensions": int(vectors.shape[1]),
                }
            except ValueError:
                if method == "dense":
                    raise
            finally:
                self._unload_dense_model()
        return similarity(left, right, method="sparse")

# ---- Module-level convenience functions (for API / DAG) ----

def embed_texts(
    texts: list[str],
    *,
    method: str = "auto",
) -> dict[str, Any]:
    """Convenience wrapper :py:func:`embed <embed>` for API / DAG usage."""
    return embed(texts, method=method)


def sim_texts(
    left: str,
    right: str,
    *,
    method: str = "auto",
) -> dict[str, Any]:
    """Convenience wrapper :py:func:`similarity <similarity>` for API / DAG usage."""
    return similarity(left, right, method=method)


def get_service_info() -> dict[str, Any]:
    """Return service status useful for API / Streamlit endpoints."""
    svc = _get_global_service()
    return {
        "tfidf_indexed": svc is not None and svc.artifact.exists(),
        "dense_available": svc.dense_available if svc else False,
        "dense_model_info": svc.dense_model_info() if svc else {},
        "index_documents": len(svc.documents) if svc else 0,
    }


# Keep a module‑level reference so that the API layer can import the service
# without circular imports.  Initialise it lazily when the module is first
# imported; callers should use the class directly.
_EmbeddingService_global: EmbeddingService | None = None


def _get_global_service() -> EmbeddingService:
    global _EmbeddingService_global
    if _EmbeddingService_global is None:
        _EmbeddingService_global = EmbeddingService()
    return _EmbeddingService_global
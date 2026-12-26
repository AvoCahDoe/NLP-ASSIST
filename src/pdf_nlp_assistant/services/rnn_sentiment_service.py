"""RNN/LSTM/GRU sentiment analysis service using trained IMDB checkpoints.

This service loads the three existing Keras models (SimpleRNN, LSTM, GRU)
that were trained on the IMDB dataset with the exact same preprocessing as
the original notebook: VOCAB_SIZE=10000, MAX_LEN=300, padding="post",
truncating="post".

The models were trained from scratch on IMDB with:
- 8 epochs with EarlyStopping(patience=2, restore_best_weights=True)
- Test accuracies (best achieved): LSTM ~85%+, GRU ~85%+, SimpleRNN ~71%
- Input: padded token sequences (top 10000 words), output: binary sentiment

DO NOT retrain these models. Load only the existing checkpoints.
The tokenizer uses the original Keras IMDB word index (top 10000 words).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Paths – relative to the project root, next to the inspection script.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_RNN_FOLDER = _PROJECT_ROOT / "model resultats" / "RNN_LSTM_GRU_IMDB_COMPARISON"

_LSTM_PATH = _RNN_FOLDER / "lstm_imdb.keras"
_GRU_PATH = _RNN_FOLDER / "gru_imdb.keras"
_SIMPLERNN_PATH = _RNN_FOLDER / "simplernn_imdb.keras"
MODEL_PATHS = {
    "lstm": _LSTM_PATH,
    "gru": _GRU_PATH,
    "simplernn": _SIMPLERNN_PATH,
}

# ---------------------------------------------------------------------------
# Original IMDB dataset parameters (from RNN_LSTM_GRU_IMDB_COMPARISON.ipynb)
# These must match the training configuration exactly.
# ---------------------------------------------------------------------------

VOCAB_SIZE = 10000  # top 10000 most frequent words from IMDB
MAX_LEN = 300  # sequence length (padded/truncated to 300)
EMBED_DIM = 128  # embedding dimension from the original model
HIDDEN_UNITS = 64  # RNN hidden units
BATCH_SIZE = 128
EPOCHS = 8
SEED = 42

# ---------------------------------------------------------------------------
# Lazy‑imported TensorFlow / Keras components.
# These are imported on first use so the module can be imported even when
# TensorFlow is not installed (the service will raise a clear error at
# prediction time if the models cannot be loaded).
# ---------------------------------------------------------------------------

_tf = None
_keras = None
_load_model_fn = None
_pad_sequences_fn = None
_imdb_word_index = None
_lstm_model: Any | None = None
_gru_model: Any | None = None
_simplernn_model: Any | None = None


def model_availability() -> dict[str, dict[str, Any]]:
    """Report checkpoint and runtime presence without loading or downloading anything."""
    tensorflow_installed = importlib.util.find_spec("tensorflow") is not None
    statuses = {}
    for model_name, path in MODEL_PATHS.items():
        checkpoint_present = path.is_file()
        reason = None
        if not checkpoint_present:
            reason = f"MODEL_UNAVAILABLE: local {model_name} IMDB checkpoint is missing"
        elif not tensorflow_installed:
            reason = "MODEL_UNAVAILABLE: tensorflow is not installed"
        statuses[model_name] = {
            "model_id": f"{model_name}-imdb",
            "weights_path": str(path),
            "weights_present": checkpoint_present,
            "tensorflow_installed": tensorflow_installed,
            "available": checkpoint_present and tensorflow_installed,
            "reason": reason,
        }
    return statuses


def _ensure_tf():
    """Import TensorFlow / Keras on first use."""
    global _tf, _keras, _load_model_fn, _pad_sequences_fn, _imdb_word_index
    if _tf is None:
        import tensorflow as tf  # noqa: F811
        _tf = tf
        _keras = tf.keras
        _load_model_fn = _keras.models.load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences as _ps
        _pad_sequences_fn = _ps
        __imdb_word_index = _keras.datasets.imdb.get_word_index()
        _imdb_word_index = {k: v for k, v in __imdb_word_index.items() if 1 <= v <= VOCAB_SIZE}


# ---------------------------------------------------------------------------
# Original IMDB dataset parameters
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Helper – encode text using the original IMDB word index.
# ---------------------------------------------------------------------------

def _encode_text(text: str, max_len: int = MAX_LEN) -> List[int]:
    """Convert raw text to a padded integer sequence using the original IMDB
    word index (VOCAB_SIZE=10000, post‑padding, post‑truncation).

    This function reproduces exactly the preprocessing from
    RNN_LSTM_GRU_IMDB_COMPARISON.ipynb:
      x_train = keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)
      x_train = keras.utils.pad_sequences(x_train, maxlen=MAX_LEN,
                                          padding="post", truncating="post")
    """
    _ensure_tf()
    tokens: List[str] = text.lower().split()
    seq: List[int] = [
        _imdb_word_index.get(t, 0) for t in tokens
    ]  # 0 if word not in top 10000
    seq_padded = _pad_sequences_fn(
        [seq], maxlen=max_len, padding="post", truncating="post"
    )[0].tolist()
    return seq_padded


# ---------------------------------------------------------------------------
# Adapter classes per model
# ---------------------------------------------------------------------------

class RNNLSTMSentimentAdapter:
    """LSTM IMDB sentiment adapter – wraps a loaded Keras model."""

    def __init__(self, record: Any) -> None:  # record from registry
        self.record = record
        self.model: Any = None

    def load(self) -> None:
        global _lstm_model
        if _lstm_model is None:
            if not _LSTM_PATH.is_file():
                raise FileNotFoundError(
                    f"Checkpoint LSTM IMDB introuvable : {_LSTM_PATH}"
                )
            _ensure_tf()
            _lstm_model = _load_model_fn(str(_LSTM_PATH))
        self.model = _lstm_model

    def predict(self, text: str) -> Dict[str, Any]:
        if self.model is None:
            self.load()
        sequence = _encode_text(text)
        probs = float(
            self.model.predict(np.array([sequence]), verbose=0)[0][0]
        )
        sentiment = "positive" if probs > 0.5 else "negative"
        confidence = abs(probs - 0.5)

        return {
            "sentiment": sentiment,
            "probability": float(probs),
            "confidence": float(confidence),
            "model_name": "lstm",
        }


class RNNGRSentimentAdapter:
    """GRU IMDB sentiment adapter – wraps a loaded Keras model."""

    def __init__(self, record: Any) -> None:
        self.record = record
        self.model: Any = None

    def load(self) -> None:
        global _gru_model
        if _gru_model is None:
            if not _GRU_PATH.is_file():
                raise FileNotFoundError(
                    f"Checkpoint GRU IMDB introuvable : {_GRU_PATH}"
                )
            _ensure_tf()
            _gru_model = _load_model_fn(str(_GRU_PATH))
        self.model = _gru_model

    def predict(self, text: str) -> Dict[str, Any]:
        if self.model is None:
            self.load()
        sequence = _encode_text(text)
        probs = float(
            self.model.predict(np.array([sequence]), verbose=0)[0][0]
        )
        sentiment = "positive" if probs > 0.5 else "negative"
        confidence = abs(probs - 0.5)

        return {
            "sentiment": sentiment,
            "probability": float(probs),
            "confidence": float(confidence),
            "model_name": "gru",
        }


class RNNSimplernnSentimentAdapter:
    """SimpleRNN IMDB sentiment adapter – wraps a loaded Keras model."""

    def __init__(self, record: Any) -> None:
        self.record = record
        self.model: Any = None

    def load(self) -> None:
        global _simplernn_model
        if _simplernn_model is None:
            if not _SIMPLERNN_PATH.is_file():
                raise FileNotFoundError(
                    f"Checkpoint SimpleRNN IMDB introuvable : {_SIMPLERNN_PATH}"
                )
            _ensure_tf()
            _simplernn_model = _load_model_fn(str(_SIMPLERNN_PATH))
        self.model = _simplernn_model

    def predict(self, text: str) -> Dict[str, Any]:
        if self.model is None:
            self.load()
        sequence = _encode_text(text)
        probs = float(
            self.model.predict(np.array([sequence]), verbose=0)[0][0]
        )
        sentiment = "positive" if probs > 0.5 else "negative"
        confidence = abs(probs - 0.5)

        return {
            "sentiment": sentiment,
            "probability": float(probs),
            "confidence": float(confidence),
            "model_name": "simplernn",
        }


# ---------------------------------------------------------------------------
# Service functions – public API
# ---------------------------------------------------------------------------

def predict_sentiment(
    text: str,
    model_name: Literal["lstm", "gru", "simplernn"] = "lstm",
) -> Dict[str, Any]:
    """Predict sentiment for *text* using the requested model.

    Returns a dictionary with:
    - ``sentiment``: "positive" if probability > 0.5 else "negative"
    - ``probability``: float in [0, 1] (probability of positive class)
    - ``confidence``: probability margin |p - 0.5|
    - ``model_name``: the model that was used
    """
    if model_name == "lstm":
        adapter = RNNLSTMSentimentAdapter(None)
    elif model_name == "gru":
        adapter = RNNGRSentimentAdapter(None)
    else:
        adapter = RNNSimplernnSentimentAdapter(None)

    adapter.load()
    return adapter.predict(text)


def predict_all_models(text: str) -> Dict[str, Dict[str, Any]]:
    """Run all three models on *text* and return per-model results."""
    results: Dict[str, Dict[str, Any]] = {}
    for name in ("lstm", "gru", "simplernn"):
        results[name] = predict_sentiment(text, model_name=name)
    return results


def compare_models() -> Dict[str, Dict[str, Any]]:
    """Return metadata about the three IMDB models (input shape, output shape, etc.).

    This uses the original notebook hyper‑parameters (VOCAB_SIZE, MAX_LEN, etc.).
    """
    return {
        "lstm": {
            "vocab_size": VOCAB_SIZE,
            "max_len": MAX_LEN,
            "embed_dim": EMBED_DIM,
            "hidden_units": HIDDEN_UNITS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        },
        "gru": {
            "vocab_size": VOCAB_SIZE,
            "max_len": MAX_LEN,
            "embed_dim": EMBED_DIM,
            "hidden_units": HIDDEN_UNITS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        },
        "simplernn": {
            "vocab_size": VOCAB_SIZE,
            "max_len": MAX_LEN,
            "embed_dim": EMBED_DIM,
            "hidden_units": HIDDEN_UNITS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        },
    }
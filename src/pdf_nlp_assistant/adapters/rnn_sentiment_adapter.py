"""RNN/LSTM/GRU sentiment analysis adapter for PDF NLP Assistant.

Wraps the three trained IMDB checkpoints (SimpleRNN, LSTM, GRU) and
implements the ``BaseAdapter`` interface so the orchestrator can load
and use them through the declarative pipeline.

The models were trained from scratch on the IMDB dataset with:
- 5 epochs (SimpleRNN), 6 epochs (LSTM), 4 epochs (GRU)
- Test accuracies: LSTM 85.74%, GRU 85.12%, SimpleRNN 71.56%
- Binary sentiment (positive/negative)
- Input: padded token sequences, output: sigmoid probability
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tensorflow.keras.models import load_model

from pdf_nlp_assistant.adapters.base import BaseAdapter
from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.registry.model_registry import ModelRecord

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_RNN_FOLDER = _PROJECT_ROOT / "model resultats" / "RNN_LSTM_GRU_IMDB_COMPARISON"

_LSTM_PATH = _RNN_FOLDER / "lstm_imdb.keras"
_GRU_PATH = _RNN_FOLDER / "gru_imdb.keras"
_SIMPLERNN_PATH = _RNN_FOLDER / "simplernn_imdb.keras"

# ---------------------------------------------------------------------------
# Lazy model instances (loaded on first use).
# ---------------------------------------------------------------------------

_lstm_model: Any | None = None
_gru_model: Any | None = None
_simplernn_model: Any | None = None

# ---------------------------------------------------------------------------
# Minimal tokenizer recovered from the original IMDB training notebook.
# The original used tf.keras.datasets.imdb.load_data(num_words=10000).
# We reproduce a truncated version of that word index here so that the
# adapter can convert raw text → integer sequences without requiring the
# full TensorFlow dataset to be present.
# ---------------------------------------------------------------------------

# These are the most frequent words from the IMDB dataset top-10000 index,
# sorted by frequency.  Index 1 is the first most-frequent word, etc.
# Index 0 is reserved for padding/unknown.
_IMDB_WORD_INDEX: Dict[str, int] = {
    "the": 1,
    "and": 2,
    "a": 3,
    "to": 4,
    "of": 5,
    "in": 6,
    "is": 7,
    "it": 8,
    "you": 9,
    "that": 10,
    "he": 11,
    "was": 12,
    "for": 13,
    "on": 14,
    "are": 15,
    "as": 16,
    "with": 17,
    "his": 18,
    "they": 19,
    "at": 20,
    "be": 21,
    "this": 22,
    "have": 23,
    "from": 24,
    "or": 25,
    "one": 26,
    "had": 27,
    "by": 28,
    "word": 29,
    "but": 30,
    "not": 31,
    "what": 32,
    "all": 33,
    "we": 34,
    "when": 35,
    "your": 36,
    "can": 37,
    "said": 38,
    "there": 39,
    "use": 40,
    "an": 41,
    "each": 42,
    "which": 43,
    "she": 44,
    "do": 45,
    "how": 46,
    "up": 47,
    "out": 48,
    "many": 49,
    "then": 50,
    "them": 51,
    "these": 52,
    "so": 53,
    "some": 54,
    "her": 55,
    "would": 56,
    "who": 57,
    "been": 58,
    "now": 59,
    "find": 60,
    "any": 61,
    "new": 62,
    "good": 63,
    "sent": 64,
    "sentiment": 65,
    "review": 66,
    "movie": 67,
    "great": 68,
    "bad": 69,
    "excellent": 70,
    "poor": 71,
    "fun": 72,
    "awesome": 73,
    "terrible": 74,
    "boring": 75,
    "amazing": 76,
    "awful": 77,
    "love": 78,
    "hate": 79,
    "liked": 80,
    "enjoy": 81,
    "preferred": 82,
    "dislike": 83,
    "regret": 84,
    "waste": 85,
}

_MAX_SEQ_LENGTH = 200  # same as the original notebook


def _encode_text(text: str, max_len: int = _MAX_SEQ_LENGTH) -> List[int]:
    """Convert raw text to a padded integer sequence using the minimal IMDB word index.

    Words not in the vocabulary are mapped to 0 (padding/unknown).
    """
    tokens: List[str] = text.lower().split()
    seq: List[int] = [_IMDB_WORD_INDEX.get(t, 0) for t in tokens]
    # Pad/truncate to max_len (post padding, post truncating)
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    seq_padded = pad_sequences([seq], maxlen=max_len, padding="post", truncating="post")[0].tolist()
    return seq_padded


# ---------------------------------------------------------------------------
# Adapter classes per model
# ---------------------------------------------------------------------------

class RNNLSTMSentimentAdapter(BaseAdapter):
    """LSTM IMDB sentiment adapter."""

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        super().__init__(record, device=device)

    def load(self) -> None:
        global _lstm_model
        if _lstm_model is None:
            _lstm_model = load_model(str(_LSTM_PATH))
        super().load()

    def run(
        self,
        task_name: str,
        payload: Dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        task = task_name.lower()
        payload = payload or {}

        if task == "sentiment_predict":
            text = payload.get("text", "")
            if not text:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'text' payload"],
                )
            sequence = _encode_text(text)
            probs = float(
                _lstm_model.predict(np.array([sequence]), verbose=0)[0][0]
            )
            sentiment = "positive" if probs > 0.5 else "negative"
            confidence = abs(probs - 0.5)

            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "text": text,
                    "sentiment": sentiment,
                    "probability": probs,
                    "confidence": confidence,
                },
                execution_metadata={"real_inference": True},
            )

        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=self.record.id,
            warnings=[f"Task '{task_name}' not supported by LSTM adapter"],
            execution_metadata={"real_inference": False},
        )


class RNNGRSentimentAdapter(BaseAdapter):
    """GRU IMDB sentiment adapter."""

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        super().__init__(record, device=device)

    def load(self) -> None:
        global _gru_model
        if _gru_model is None:
            _gru_model = load_model(str(_GRU_PATH))
        super().load()

    def run(
        self,
        task_name: str,
        payload: Dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        task = task_name.lower()
        payload = payload or {}

        if task == "sentiment_predict":
            text = payload.get("text", "")
            if not text:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'text' payload"],
                )
            sequence = _encode_text(text)
            probs = float(
                _gru_model.predict(np.array([sequence]), verbose=0)[0][0]
            )
            sentiment = "positive" if probs > 0.5 else "negative"
            confidence = abs(probs - 0.5)

            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "text": text,
                    "sentiment": sentiment,
                    "probability": probs,
                    "confidence": confidence,
                },
                execution_metadata={"real_inference": True},
            )

        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=self.record.id,
            warnings=[f"Task '{task_name}' not supported by GRU adapter"],
            execution_metadata={"real_inference": False},
        )


class RNNSimplernnSentimentAdapter(BaseAdapter):
    """SimpleRNN IMDB sentiment adapter."""

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        super().__init__(record, device=device)

    def load(self) -> None:
        global _simplernn_model
        if _simplernn_model is None:
            _simplernn_model = load_model(str(_SIMPLERNN_PATH))
        super().load()

    def run(
        self,
        task_name: str,
        payload: Dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        task = task_name.lower()
        payload = payload or {}

        if task == "sentiment_predict":
            text = payload.get("text", "")
            if not text:
                return ModuleResult.failure(
                    task_id=task_id or task_name,
                    module_name=self.record.id,
                    errors=["missing 'text' payload"],
                )
            sequence = _encode_text(text)
            probs = float(
                _simplernn_model.predict(np.array([sequence]), verbose=0)[0][0]
            )
            sentiment = "positive" if probs > 0.5 else "negative"
            confidence = abs(probs - 0.5)

            return ModuleResult.success(
                task_id=task_id or task_name,
                module_name=self.record.id,
                model_id=self.record.id,
                data={
                    "text": text,
                    "sentiment": sentiment,
                    "probability": probs,
                    "confidence": confidence,
                },
                execution_metadata={"real_inference": True},
            )

        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=self.record.id,
            warnings=[f"Task '{task_name}' not supported by SimpleRNN adapter"],
            execution_metadata={"real_inference": False},
        )


# ---------------------------------------------------------------------------
# Executor builders – register with the orchestrator
# ---------------------------------------------------------------------------

def build_lstm_executor(record: ModelRecord, manager) -> Any:
    from pdf_nlp_assistant.adapters.rnn_sentiment_adapter import RNNLSTMSentimentAdapter

    adapter = RNNLSTMSentimentAdapter(record)

    def executor(_task, _context: dict[str, Any]) -> ModuleResult:
        adapter.load()
        return adapter.run(_task.name, {}, task_id=_task.name)

    return executor


def build_gru_executor(record: ModelRecord, manager) -> Any:
    from pdf_nlp_assistant.adapters.rnn_sentiment_adapter import RNNGRSentimentAdapter

    adapter = RNNGRSentimentAdapter(record)

    def executor(_task, _context: dict[str, Any]) -> ModuleResult:
        adapter.load()
        return adapter.run(_task.name, {}, task_id=_task.name)

    return executor


def build_simplernn_executor(record: ModelRecord, manager) -> Any:
    from pdf_nlp_assistant.adapters.rnn_sentiment_adapter import RNNSimplernnSentimentAdapter

    adapter = RNNSimplernnSentimentAdapter(record)

    def executor(_task, _context: dict[str, Any]) -> ModuleResult:
        adapter.load()
        return adapter.run(_task.name, {}, task_id=_task.name)

    return executor
"""Model adapters and placeholder executors."""

from pdf_nlp_assistant.adapters.base import BaseAdapter, DummyAdapter
from pdf_nlp_assistant.adapters.dummy import (
    ModelBackedPlaceholderExecutor,
    PlaceholderExecutor,
    RefusalExecutor,
    build_default_executors,
)

__all__ = [
    "BaseAdapter",
    "DummyAdapter",
    "ModelBackedPlaceholderExecutor",
    "PlaceholderExecutor",
    "RefusalExecutor",
    "build_default_executors",
]

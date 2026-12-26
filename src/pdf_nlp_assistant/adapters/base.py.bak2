"""Adapter interfaces: the only place where a real model would be loaded.

Phase 06.1 ships a placeholder adapter only. ``DummyAdapter`` never performs
inference and always labels its output as placeholder so it can never be
mistaken for a real model result.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.registry.model_registry import ModelRecord

logger = get_logger("adapters")


class BaseAdapter(ABC):
    """Lifecycle contract for a model adapter.

    Implementations are responsible for the real loading logic in later
    phases. The foundation only guarantees the lifecycle and result shape.
    """

    def __init__(self, record: ModelRecord, *, device: str = "cpu") -> None:
        self.record = record
        self.device = device
        self._loaded = False

    @property
    def model_id(self) -> str:
        return self.record.id

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Mark the adapter as loaded (real loading deferred to later phases)."""
        self._loaded = True
        logger.info("Modele charge (foundation): %s sur %s", self.model_id, self.device)

    def unload(self) -> None:
        self._loaded = False
        logger.info("Modele decharge (foundation): %s", self.model_id)

    @abstractmethod
    def run(
        self,
        task_name: str,
        payload: dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        """Execute the adapter and return a ``ModuleResult``."""
        raise NotImplementedError


class DummyAdapter(BaseAdapter):
    """Placeholder adapter: no weights, no inference, explicit labelling."""

    def run(
        self,
        task_name: str,
        payload: dict[str, Any] | None = None,
        *,
        task_id: str | None = None,
    ) -> ModuleResult:
        return ModuleResult.skipped(
            task_id=task_id or task_name,
            module_name=f"adapter:{self.record.id}",
            model_id=self.record.id,
            warnings=[
                "FOUNDATION_PLACEHOLDER: aucun poids charge, aucune inference reelle "
                "(phase 06.1)."
            ],
            execution_metadata={
                "placeholder": True,
                "real_inference": False,
                "adapter": type(self).__name__,
                "device": self.device,
                "payload_keys": sorted((payload or {}).keys()),
            },
        )


__all__ = ["BaseAdapter", "DummyAdapter"]

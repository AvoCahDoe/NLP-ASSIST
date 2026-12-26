"""Lazy model lifecycle: licence gate, resource admission, adapter loading."""

from __future__ import annotations

from typing import Callable

from pdf_nlp_assistant.adapters.base import BaseAdapter, DummyAdapter
from pdf_nlp_assistant.core.errors import ConfigurationError
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.registry.license_gate import LicenseDecision, LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRecord, ModelRegistry
from pdf_nlp_assistant.runtime.resources import ResourceDecision, ResourceManager

logger = get_logger("model_manager")

AdapterFactory = Callable[[ModelRecord], BaseAdapter]


class ModelManager:
    """Coordinates licence checks, resource admission and adapter instances.

    Nothing is loaded eagerly. A blocked licence never reaches the adapter
    layer because ``LicenseGate.ensure`` raises first.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        gate: LicenseGate,
        resources: ResourceManager,
        *,
        adapter_factory: AdapterFactory | None = None,
    ) -> None:
        self.registry = registry
        self.gate = gate
        self.resources = resources
        self._adapter_factory: AdapterFactory = adapter_factory or DummyAdapter
        self._adapters: dict[str, BaseAdapter] = {}

    # -- introspection ------------------------------------------------
    def is_loaded(self, model_id: str) -> bool:
        adapter = self._adapters.get(model_id)
        return bool(adapter and adapter.is_loaded)

    def adapter_for(self, model_id: str) -> BaseAdapter | None:
        return self._adapters.get(model_id)

    def preflight(self, model_id: str) -> dict[str, object]:
        record = self.registry.get(model_id)
        decision = self.gate.evaluate(record)
        payload: dict[str, object] = {
            "model_id": model_id,
            "license": decision.to_public_dict(),
            "heavy": self._is_heavy(record),
            "loaded": self.is_loaded(model_id),
        }
        if decision.allowed:
            resource = self.resources.evaluate_load(
                model_id=model_id,
                memory_est_mb=record.memory_est_mb,
                heavy=self._is_heavy(record),
                device=record.device,
            )
            payload["resource"] = resource.to_public_dict()
        else:
            payload["resource"] = None
        return payload

    def is_heavy(self, record: ModelRecord) -> bool:
        threshold = self.resources.settings.resources.heavy_model_threshold_mb
        return record.is_heavy(threshold) or record.requires_cuda_only()

    # Alias kept private for internal callers.
    _is_heavy = is_heavy

    # -- lifecycle ----------------------------------------------------
    def get_or_load(self, model_id: str, *, task_name: str | None = None) -> BaseAdapter:
        record = self.registry.get(model_id)
        # Licence first: a blocked model must never touch the resource manager.
        self.gate.ensure(record)

        adapter = self._adapters.get(model_id)
        if adapter is not None and adapter.is_loaded:
            return adapter

        heavy = self._is_heavy(record)
        self.resources.acquire(
            model_id,
            memory_est_mb=record.memory_est_mb,
            heavy=heavy,
            device=record.device,
        )
        if adapter is None:
            adapter = self._adapter_factory(record)
            self._adapters[model_id] = adapter
        try:
            adapter.load()
        except Exception:
            self.resources.release(model_id)
            self._adapters.pop(model_id, None)
            raise
        logger.info(
            "Modele pret: %s (tache=%s, heavy=%s, device=%s)",
            model_id,
            task_name,
            heavy,
            adapter.device,
        )
        return adapter

    # Backwards-friendly alias.
    load = get_or_load

    def unload(self, model_id: str) -> bool:
        adapter = self._adapters.pop(model_id, None)
        if adapter is not None:
            adapter.unload()
        return self.resources.release(model_id)

    def unload_all(self) -> list[str]:
        model_ids = [model.model_id for model in self.resources.loaded_models()]
        for model_id in model_ids:
            self.unload(model_id)
        return model_ids

    def unload_idle(self) -> list[str]:
        idle = self.resources.unload_idle()
        for model_id in idle:
            adapter = self._adapters.pop(model_id, None)
            if adapter is not None:
                adapter.unload()
        return idle

    def state(self) -> dict[str, object]:
        return {
            "loaded": sorted(model_id for model_id, adapter in self._adapters.items() if adapter.is_loaded),
            "resources": self.resources.state(),
        }


def build_model_manager(
    registry: ModelRegistry,
    gate: LicenseGate,
    resources: ResourceManager,
    *,
    adapter_factory: AdapterFactory | None = None,
) -> ModelManager:
    if registry is None or gate is None or resources is None:  # pragma: no cover - defensive
        raise ConfigurationError("registry, gate et resources sont obligatoires")
    return ModelManager(
        registry, gate, resources, adapter_factory=adapter_factory
    )

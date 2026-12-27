"""Model manager: licence-first loading, resource slots, dummy adapter labelling."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.adapters.base import DummyAdapter
from pdf_nlp_assistant.contracts.module_result import ModuleStatus
from pdf_nlp_assistant.core.errors import (
    LicenseRestrictionError,
    ResourceUnavailableError,
)
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.model_manager import ModelManager


def _manager(registry, resources, mode: str = "ACADEMIC") -> ModelManager:
    return ModelManager(registry, LicenseGate(mode), resources)


def test_lazy_load_then_unload(registry, resources_factory):
    resources = resources_factory(ram_available_mb=8000)
    manager = _manager(registry, resources)
    assert manager.is_loaded("tesseract") is False
    adapter = manager.get_or_load("tesseract", task_name="OCR")
    assert isinstance(adapter, DummyAdapter)
    assert manager.is_loaded("tesseract") is True
    assert resources.is_loaded("tesseract") is True
    assert manager.state()["loaded"] == ["tesseract"]
    assert manager.unload("tesseract") is True
    assert manager.is_loaded("tesseract") is False


def test_dummy_adapter_output_is_explicitly_a_placeholder(registry, resources_factory):
    manager = _manager(registry, resources_factory(ram_available_mb=8000))
    adapter = manager.get_or_load("tesseract")
    result = adapter.run("OCR", {"document_reference": "abc"})
    assert result.status is ModuleStatus.SKIPPED
    assert result.execution_metadata["placeholder"] is True
    assert result.execution_metadata["real_inference"] is False
    assert any("FOUNDATION_PLACEHOLDER" in warning for warning in result.warnings)


def test_commercial_licence_is_checked_before_resources(registry, resources_factory):
    resources = resources_factory(ram_available_mb=8000)
    manager = _manager(registry, resources, mode="COMMERCIAL")

    def _must_not_touch(*args, **kwargs):
        raise AssertionError("Le resource manager ne doit pas etre appele")

    resources.acquire = _must_not_touch  # type: ignore[method-assign]
    with pytest.raises(LicenseRestrictionError):
        manager.get_or_load("mbart-50")


def test_second_heavy_model_is_refused(registry, resources_factory):
    resources = resources_factory(ram_available_mb=16000)
    manager = _manager(registry, resources)
    manager.get_or_load("bart-large-cnn")
    with pytest.raises(ResourceUnavailableError) as excinfo:
        manager.get_or_load("mt5-base")
    assert excinfo.value.details["reason"] == "RESOURCE_HEAVY_SLOT_BUSY"


def test_cuda_only_model_refused_on_cpu_machine(registry, resources_factory):
    resources = resources_factory(ram_available_mb=16000, gpu_available=False)
    cuda_only = registry.get("mms-asr").model_copy(update={"device": ["CUDA"]})
    manager = _manager(ModelRegistry([cuda_only]), resources)
    with pytest.raises(ResourceUnavailableError) as excinfo:
        manager.get_or_load("mms-asr")
    assert excinfo.value.details["reason"] == "RESOURCE_DEVICE_UNAVAILABLE"


def test_preflight_reports_license_and_resource(registry, resources_factory):
    resources = resources_factory(ram_available_mb=16000)
    manager = _manager(registry, resources)
    payload = manager.preflight("nllb-600m")
    assert payload["license"]["allowed"] is True
    assert payload["license"]["effective_status"] == "VERIFIED"
    assert payload["resource"]["allowed"] is True
    assert payload["heavy"] is True


def test_preflight_blocked_model_has_no_resource_decision(registry, resources_factory):
    manager = _manager(registry, resources_factory(ram_available_mb=16000), mode="COMMERCIAL")
    payload = manager.preflight("mbart-50")
    assert payload["license"]["allowed"] is False
    assert payload["resource"] is None


def test_heavy_classification(registry, resources_factory):
    manager = _manager(registry, resources_factory(ram_available_mb=16000))
    assert manager.is_heavy(registry.get("bge-m3")) is True
    assert manager.is_heavy(registry.get("tesseract")) is False
    assert manager.is_heavy(registry.get("mms-asr")) is True


def test_unload_all_releases_every_slot(registry, resources_factory):
    resources = resources_factory(ram_available_mb=16000)
    manager = _manager(registry, resources)
    manager.get_or_load("stanza")
    manager.get_or_load("tesseract")
    assert manager.unload_all() == ["stanza", "tesseract"]
    assert manager.state()["loaded"] == []
    assert resources.loaded_models() == []

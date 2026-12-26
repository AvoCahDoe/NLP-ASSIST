"""Resource manager: detection, RAM margin, slots, CUDA refusal, idle unload."""

from __future__ import annotations

import shutil

import pytest

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.runtime.resources import (
    DEFAULT_UNKNOWN_MEMORY_MB,
    ResourceManager,
    detect_hardware,
)


def test_real_hardware_detection_is_consistent():
    snapshot = detect_hardware()
    assert snapshot.cpu_count_logical >= 1
    assert snapshot.ram_total_mb > 0
    assert snapshot.ram_available_mb > 0
    assert snapshot.ram_available_mb <= snapshot.ram_total_mb
    assert snapshot.disk_free_gb >= 0
    assert isinstance(snapshot.gpu_available, bool)
    if shutil.which("nvidia-smi") is None:
        assert snapshot.gpu_available is False
        assert snapshot.gpu_source == "none"


def test_load_allowed_when_ram_is_sufficient(resources_factory):
    manager = resources_factory(ram_available_mb=8000)
    decision = manager.evaluate_load(model_id="m", memory_est_mb=3000, heavy=True)
    assert decision.allowed is True
    assert decision.reason == "RESOURCE_ALLOWED"
    assert decision.margin_mb == 3072.0


def test_load_refused_when_ram_is_insufficient(resources_factory):
    manager = resources_factory(ram_available_mb=5000)
    decision = manager.evaluate_load(model_id="m", memory_est_mb=3000, heavy=True)
    assert decision.allowed is False
    assert decision.reason == "RESOURCE_INSUFFICIENT_RAM"


def test_safety_margin_is_really_applied(resources_factory):
    # 3000 MB model + 3072 MB margin = 6072 MB required.
    manager = resources_factory(ram_available_mb=6071.9)
    decision = manager.evaluate_load(model_id="m", memory_est_mb=3000, heavy=True)
    assert decision.allowed is False
    assert decision.reason == "RESOURCE_INSUFFICIENT_RAM"


def test_unknown_memory_uses_conservative_default(resources_factory):
    manager = resources_factory(ram_available_mb=8000)
    decision = manager.evaluate_load(model_id="m", memory_est_mb=None, heavy=False)
    assert decision.allowed is True
    assert decision.effective_memory_mb == DEFAULT_UNKNOWN_MEMORY_MB
    assert decision.warnings


def test_only_one_heavy_model_at_a_time(resources_factory):
    manager = resources_factory(ram_available_mb=16000)
    manager.acquire("bart-large-cnn", memory_est_mb=2110, heavy=True)
    decision = manager.evaluate_load(model_id="mt5-base", memory_est_mb=3020, heavy=True)
    assert decision.allowed is False
    assert decision.reason == "RESOURCE_HEAVY_SLOT_BUSY"


def test_light_model_slots_are_limited(resources_factory):
    manager = resources_factory(ram_available_mb=16000)
    for index in range(4):
        manager.acquire(f"light-{index}", memory_est_mb=100, heavy=False)
    decision = manager.evaluate_load(model_id="light-4", memory_est_mb=100, heavy=False)
    assert decision.allowed is False
    assert decision.reason == "RESOURCE_LIGHT_SLOT_BUSY"


def test_cuda_only_model_is_refused_without_real_gpu(resources_factory):
    manager = resources_factory(ram_available_mb=16000, gpu_available=False)
    decision = manager.evaluate_load(
        model_id="mms-asr", memory_est_mb=5200, heavy=True, device=["CUDA"]
    )
    assert decision.allowed is False
    assert decision.reason == "RESOURCE_DEVICE_UNAVAILABLE"


def test_cuda_model_allowed_when_real_gpu_detected(resources_factory):
    manager = resources_factory(ram_available_mb=16000, gpu_available=True)
    decision = manager.evaluate_load(
        model_id="mms-asr", memory_est_mb=5200, heavy=True, device=["CUDA"]
    )
    assert decision.allowed is True


def test_acquire_refusal_raises_with_details(resources_factory):
    manager = resources_factory(ram_available_mb=1000)
    with pytest.raises(ResourceUnavailableError) as excinfo:
        manager.acquire("nllb-600m", memory_est_mb=3120, heavy=True)
    payload = excinfo.value.to_dict()
    assert payload["error"]["code"] == "RESOURCE_UNAVAILABLE"
    assert payload["error"]["details"]["reason"] == "RESOURCE_INSUFFICIENT_RAM"


def test_release_frees_a_slot(resources_factory):
    manager = resources_factory(ram_available_mb=16000)
    manager.acquire("bart-large-cnn", memory_est_mb=2110, heavy=True)
    assert manager.is_loaded("bart-large-cnn") is True
    assert manager.release("bart-large-cnn") is True
    assert manager.is_loaded("bart-large-cnn") is False
    assert manager.release("bart-large-cnn") is False
    assert manager.evaluate_load(
        model_id="mt5-base", memory_est_mb=3020, heavy=True
    ).allowed is True


def test_idle_unload_uses_configured_timeout(settings, make_snapshot):
    clock = {"now": 1000.0}
    snapshot = make_snapshot(ram_available_mb=16000)
    manager = ResourceManager(
        settings,
        snapshot_provider=lambda: snapshot,
        time_fn=lambda: clock["now"],
    )
    manager.acquire("stanza", memory_est_mb=900, heavy=False)
    clock["now"] += 599
    assert manager.unload_idle() == []
    clock["now"] += 2
    assert manager.unload_idle() == ["stanza"]
    assert manager.loaded_models() == []


def test_state_exposes_limits_and_loaded_models(resources_factory):
    manager = resources_factory(ram_available_mb=16000)
    manager.acquire("stanza", memory_est_mb=900, heavy=False)
    state = manager.state()
    assert state["limits"]["max_heavy_models"] == 1
    assert state["limits"]["ram_safety_margin_gb"] == 3.0
    assert state["snapshot"]["gpu_available"] is False
    assert state["loaded_models"][0]["model_id"] == "stanza"


def test_forbidden_cuda_device_never_reported_available(resources_factory):
    manager = resources_factory(ram_available_mb=16000, gpu_available=False)
    snapshot = manager.snapshot(force=True)
    assert snapshot.gpu_available is False
    assert snapshot.gpu_name is None

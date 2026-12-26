"""Shared pytest fixtures."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from pdf_nlp_assistant.core.settings import AppSettings, load_settings
from pdf_nlp_assistant.orchestration.task_graph import TaskGraph
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.resources import HardwareSnapshot, ResourceManager


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def settings(project_root: Path) -> AppSettings:
    return load_settings(root=project_root)


@pytest.fixture(scope="session")
def registry(settings: AppSettings) -> ModelRegistry:
    return ModelRegistry.from_yaml(settings.models_file())


@pytest.fixture(scope="session")
def graph(settings: AppSettings) -> TaskGraph:
    return TaskGraph.from_yaml(settings.tasks_file())


@pytest.fixture
def academic_gate() -> LicenseGate:
    return LicenseGate("ACADEMIC")


@pytest.fixture
def make_snapshot():
    def _make(
        *,
        ram_available_mb: float = 8000.0,
        ram_total_mb: float = 16000.0,
        gpu_available: bool = False,
        gpu_name: str | None = None,
        disk_free_gb: float = 100.0,
    ) -> HardwareSnapshot:
        return HardwareSnapshot(
            captured_at=datetime.now(timezone.utc),
            platform="test",
            python_version="3.12",
            cpu_count_logical=8,
            cpu_percent=5.0,
            ram_total_mb=ram_total_mb,
            ram_available_mb=ram_available_mb,
            disk_free_gb=disk_free_gb,
            gpu_available=gpu_available,
            gpu_name=gpu_name,
            gpu_memory_mb=8192.0 if gpu_available else None,
            gpu_source="nvidia-smi" if gpu_available else "none",
        )

    return _make


@pytest.fixture
def resources_factory(settings: AppSettings, make_snapshot):
    def _factory(*, ram_available_mb: float = 8000.0, gpu_available: bool = False):
        snapshot = make_snapshot(
            ram_available_mb=ram_available_mb, gpu_available=gpu_available
        )
        return ResourceManager(settings, snapshot_provider=lambda: snapshot)

    return _factory


# ---------------------------------------------------------------------------
# Phase 06.2 PDF fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def pdf_fixtures_dir(project_root: Path) -> Path:
    return project_root / "tests" / "fixtures" / "pdfs"


@pytest.fixture
def pdf_settings(settings: AppSettings, tmp_path: Path) -> AppSettings:
    """Settings with isolated storage so tests never touch project data."""

    isolated = settings.model_copy(deep=True)
    isolated.storage.root = str(tmp_path / "storage")
    isolated.storage.uploads = str(tmp_path / "storage" / "uploads")
    isolated.storage.processed = str(tmp_path / "storage" / "processed")
    isolated.storage.results = str(tmp_path / "storage" / "results")
    isolated.storage.cache = str(tmp_path / "storage" / "cache")
    isolated.storage.temp = str(tmp_path / "storage" / "temp")
    isolated.ensure_directories()
    return isolated


@pytest.fixture
def document_store(pdf_settings: AppSettings):
    from pdf_nlp_assistant.storage.files import DocumentStore

    store = DocumentStore(pdf_settings)
    yield store
    store.close()


@pytest.fixture
def pdf_pipeline(pdf_settings: AppSettings, document_store):
    from pdf_nlp_assistant.processing.pipeline import PdfPipeline

    return PdfPipeline(pdf_settings, document_store)

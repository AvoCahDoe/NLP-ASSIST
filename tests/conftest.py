"""Shared pytest fixtures."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from pdf_nlp_assistant.core.settings import AppSettings, load_settings
from pdf_nlp_assistant.orchestration.task_graph import TaskGraph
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


# Certains tests ont besoin de fichiers trop lourds pour Git ou de bibliothèques
# facultatives. Sans eux, le test est ignoré avec sa raison au lieu d'échouer.
def _missing_path(relative: str) -> str | None:
    path = Path(__file__).resolve().parents[1] / relative
    if path.is_file() or (path.is_dir() and any(path.iterdir())):
        return None
    return f"{relative} absent"


def _missing_library(name: str) -> str | None:
    return None if importlib.util.find_spec(name) else f"bibliothèque {name} non installée"


OPTIONAL_ASSETS = {
    "test_french_entities_cover_expected_types": lambda: _missing_path("storage/models/ner"),
    "test_hmm_engine_is_really_trained": lambda: _missing_path("DATASETS/NER"),
    "test_hmm_evaluation_documents_split": lambda: _missing_path("DATASETS/NER"),
    "test_dataset_status_is_honest": lambda: _missing_path("DATASETS/NER"),
    "test_hmm_tags_with_offsets": lambda: _missing_path("DATASETS/parsing"),
    "test_evaluation_documents_split_and_metrics": lambda: _missing_path("DATASETS/parsing"),
    "test_include_eval_attaches_metrics": lambda: _missing_path("DATASETS/parsing"),
    "test_stanza_is_available": lambda: _missing_path("storage/models/ud"),
    "test_stanza_engine_uses_stanza": lambda: _missing_path("storage/models/ud"),
    "test_heuristic_tree_is_structurally_valid": lambda: _missing_path("storage/models/ud"),
    "test_stanza_available_and_heuristic_capabilities": lambda: _missing_path("storage/models/ud"),
    "test_capabilities_expose_real_availability": lambda: _missing_path("storage/models/benepar"),
    "test_constituency_route_returns_real_english_parse": lambda: _missing_path("storage/models/benepar"),
    "test_constituency_real_english_and_explicit_arabic_french_refusal":
        lambda: _missing_path("storage/models/benepar"),
    "test_classification_actual_arabic_topic_training_persistence_and_prediction":
        lambda: _missing_path("DATASETS/CLASSIFICATION"),
    "test_phase064_api_similarity_info_and_invalid_input": lambda: _missing_path("DATASETS/CLASSIFICATION"),
    "test_word2vec_api_loads_existing_checkpoints_and_returns_real_vectors":
        lambda: _missing_path("model resultats"),
    "test_docling_refuses_cleanly": lambda: _missing_library("docling"),
    "test_resource_license_gate_and_cpu_audio_backend": lambda: _missing_library("faster_whisper"),
    "test_streamlit_pymupdf_layout_end_to_end_in_isolated_storage":
        lambda: _missing_path("storage/models/phase2/table-transformer"),
}


def pytest_collection_modifyitems(items):
    for item in items:
        check = OPTIONAL_ASSETS.get(getattr(item, "originalname", item.name))
        reason = check() if check else None
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))

"""Model registry validation and C1/C2 resolution checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf_nlp_assistant.core.errors import ConfigurationError, ModelNotFoundError
from pdf_nlp_assistant.registry.model_registry import ModelRegistry

#: C2: models missing from PRODUCTION_MODELS_MATRIX.csv that MUST exist here.
C2_RESTORED_MODELS = {
    "mt5-base",
    "opus-mt-ar-fr",
    "svm-linear",
    "benepar",
}

REQUIRED_PRODUCTION_STACK = {
    "pypdf",
    "pdfplumber",
    "tesseract",
    "docling",
    "table-transformer",
    "bge-m3",
    "minilm-multilingual",
    "stanza",
    "xlm-roberta-base",
    "camelbert-msa",
    "camembert-base",
    "svm-linear",
    "bart-large-cnn",
    "mt5-base",
    "nllb-600m",
    "mbart-50",
    "whisper-small",
    "weasyprint",
}

LICENSE_CASE_MODELS = {
    "nllb-600m",
    "mms-asr",
    "mms-tts-ara",
    "layoutlmv3",
    "mbart-50",
}


def test_registry_loads_all_entries(registry):
    assert len(registry) == 40
    assert len(set(registry.ids())) == 40
    counts = registry.counts()
    assert counts["total"] == 40
    assert counts["production"] == 21
    assert counts["academic"] == 19


def test_required_production_stack_is_registered(registry):
    assert REQUIRED_PRODUCTION_STACK.issubset(set(registry.ids()))


def test_c2_models_are_restored(registry):
    assert C2_RESTORED_MODELS.issubset(set(registry.ids()))


def test_mt5_base_is_not_marked_available_without_local_weights(registry):
    assert registry.get("mt5-base").availability == "not_downloaded"


def test_c1_mbart_is_pending_and_never_commercial(registry):
    mbart = registry.get("mbart-50")
    assert mbart.license_status == "LICENSE_PENDING_VERIFICATION"
    assert mbart.commercial_use is None


def test_license_case_models_are_present(registry):
    assert LICENSE_CASE_MODELS.issubset(set(registry.ids()))


def test_public_payload_maps_not_verified_to_license_unknown(registry):
    assert registry.get("xlm-roberta-base").to_public_dict()["effective_license_status"] == "VERIFIED"
    assert registry.get("mbart-50").to_public_dict()["effective_license_status"] == "LICENSE_PENDING_VERIFICATION"
    assert registry.get("nllb-600m").to_public_dict()["verified_license"] is True


def test_verified_licenses_have_commercial_flag(registry):
    for record in registry:
        if record.license_status == "VERIFIED":
            assert record.commercial_use is not None, record.id
        else:
            assert record.commercial_use is None, record.id


def test_unknown_model_raises(registry):
    with pytest.raises(ModelNotFoundError):
        registry.get("does-not-exist")
    assert registry.maybe_get("does-not-exist") is None


def test_lookup_by_task(registry):
    translation = registry.by_task("TRANSLATION")
    assert {"nllb-600m", "mbart-50", "opus-mt-ar-fr"}.issubset({r.id for r in translation})
    production = registry.production_models_for("TRANSLATION")
    assert all(record.role == "PRODUCTION" for record in production)
    assert "nllb-600m" in {record.id for record in production}


def test_duplicate_ids_are_rejected(registry):
    record = registry.get("nllb-600m")
    with pytest.raises(ConfigurationError):
        ModelRegistry([record, record])


def test_missing_registry_file_raises(tmp_path: Path):
    with pytest.raises(ConfigurationError):
        ModelRegistry.from_yaml(tmp_path / "absent.yaml")


def test_no_hardcoded_model_ids_in_business_logic(project_root: Path, registry):
    business_files = [
        "api/app.py",
        "orchestration/orchestrator.py",
        "orchestration/task_graph.py",
        "adapters/base.py",
        "adapters/dummy.py",
        "runtime/model_manager.py",
        "runtime/resources.py",
        "core/settings.py",
        "core/errors.py",
        "core/test_assets.py",
        "ui/streamlit_app.py",
    ]
    ids = [record.id for record in registry]
    # Engine/tool identifiers are not trainable model IDs and must legitimately
    # appear where their execution metadata is reported.
    tool_identifiers = {
        "pypdf",
        "pdfplumber",
        "pymupdf",
        "tesseract",
        "paddleocr",
        "docling",
        "table-transformer",
        "weasyprint",
        "stanza",
    }
    ids = [model_id for model_id in ids if model_id not in tool_identifiers]
    violations: list[tuple[str, str]] = []
    for relative in business_files:
        content = (project_root / "src" / "pdf_nlp_assistant" / relative).read_text(encoding="utf-8").lower()
        for model_id in ids:
            if model_id in content:
                violations.append((relative, model_id))
    assert violations == [], f"Identifiants de modeles codes en dur: {violations}"

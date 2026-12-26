"""ModuleResult contract tests."""

from __future__ import annotations

from datetime import timezone

import pytest
from pydantic import ValidationError

from pdf_nlp_assistant.contracts.module_result import (
    MODULE_RESULT_SCHEMA_VERSION,
    ModuleResult,
    ModuleStatus,
)


def test_success_result_contract():
    result = ModuleResult.success(
        "NER",
        "M05",
        language="fr",
        input_reference={"path": "uploads/doc.pdf", "sha256": "abc"},
        model_id="xlm-roberta-base",
        data={"entities": []},
        metrics={"precision": 0.0},
    )
    assert result.schema_version == MODULE_RESULT_SCHEMA_VERSION == "1.0"
    assert result.status is ModuleStatus.SUCCESS
    assert result.created_at.tzinfo is not None
    assert result.created_at.tzinfo == timezone.utc
    assert result.is_success is True
    assert result.is_blocking is False


def test_failed_and_skipped_constructors():
    failed = ModuleResult.failure("OCR", "M02", errors=["tesseract absent"])
    skipped = ModuleResult.skipped("TEXT_TO_SPEECH", "M10", warnings=["TTS_DISABLED"])
    partial = ModuleResult.partial_success("NER", "M05", warnings=["langue incertaine"])
    assert failed.status is ModuleStatus.FAILED
    assert failed.is_blocking is True
    assert skipped.status is ModuleStatus.SKIPPED
    assert partial.status is ModuleStatus.PARTIAL_SUCCESS
    assert partial.is_success is True


def test_input_reference_rejects_inline_pdf_content():
    with pytest.raises(ValidationError):
        ModuleResult.success(
            "PDF_EXTRACTION", "M02", input_reference={"content": "..."}
        )
    with pytest.raises(ValidationError):
        ModuleResult.success(
            "PDF_EXTRACTION", "M02", input_reference={"raw_text": "..."}
        )


def test_metrics_must_be_finite():
    with pytest.raises(ValidationError):
        ModuleResult.success("NER", "M05", metrics={"score": float("nan")})


def test_extra_fields_are_forbidden():
    with pytest.raises(ValidationError):
        ModuleResult(
            task_id="NER",
            module_name="M05",
            status=ModuleStatus.SUCCESS,
            unexpected="value",
        )


def test_empty_task_id_is_rejected():
    with pytest.raises(ValidationError):
        ModuleResult.success("  ", "M05")


def test_serialization_roundtrip():
    result = ModuleResult.success(
        "TRANSLATION",
        "M09",
        language="ar",
        model_id="nllb-600m",
        data={"pages": [{"page": 1, "translation": "..."}]},
        execution_metadata={"device": "cpu"},
    )
    payload = result.model_dump(mode="json")
    restored = ModuleResult.model_validate(payload)
    assert restored == result
    assert payload["status"] == "SUCCESS"
    assert payload["schema_version"] == "1.0"

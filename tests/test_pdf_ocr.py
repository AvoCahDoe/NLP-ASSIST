"""M02 - Tesseract detection and explicit OCR failure modes.

Real OCR is executed only when a working Tesseract 5 binary is present. On a
machine without it the test asserts the structured refusal and the Windows
installation hint, never fabricated text.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pdf_nlp_assistant.core.errors import (
    OCRLanguageMissingError,
    OCRUnavailableError,
    PageLimitExceededError,
)
from pdf_nlp_assistant.modules.m01_ingestion.ingestion import ingest_pdf
from pdf_nlp_assistant.modules.m02_extraction.ocr import (
    SUPPORTED_LANGUAGES,
    TesseractStatus,
    detect_tesseract,
    normalize_languages,
)


@pytest.fixture(scope="module")
def tesseract(settings) -> TesseractStatus:
    return detect_tesseract(
        executable=settings.pdf.tesseract_executable,
        tessdata_dir=settings.pdf.tessdata_dir,
    )


def _ingest(path, pdf_settings, store):
    record, _, _ = ingest_pdf(
        path, original_filename=path.name, settings=pdf_settings, store=store
    )
    return record


def test_detection_reports_real_state(tesseract: TesseractStatus, settings):
    assert isinstance(tesseract.available, bool)
    configured = settings.pdf.tesseract_executable
    has_binary = (
        bool(configured and Path(configured).is_file())
        or shutil.which("tesseract") is not None
    )
    assert tesseract.available == has_binary
    if tesseract.available:
        assert tesseract.executable
        assert tesseract.version
        assert isinstance(tesseract.languages, list)
    else:
        assert tesseract.executable is None
        assert tesseract.missing_supported == list(SUPPORTED_LANGUAGES)
        assert "introuvable" in tesseract.message.lower()
        assert "UB Mannheim" in (tesseract.install_hint or "")


def test_language_normalization():
    assert normalize_languages(["fr", "AR", "eng"]) == ["fra", "ara", "eng"]
    assert normalize_languages(["ara+fra"]) == ["ara", "fra"]
    assert normalize_languages(["français", "anglais"]) == ["fra", "eng"]
    assert normalize_languages(None) == []
    assert normalize_languages(["unknown"]) == ["unknown"]


def test_unavailable_engine_refuses_without_inventing_text(
    pdf_fixtures_dir, pdf_settings, document_store, tesseract: TesseractStatus
):
    from pdf_nlp_assistant.modules.m02_extraction.ocr import OcrEngine

    engine = OcrEngine(
        pdf_settings,
        document_store,
        status_provider=lambda: TesseractStatus(
            available=False,
            languages=[],
            missing_supported=list(SUPPORTED_LANGUAGES),
            message="Tesseract absent pour test.",
            install_hint="Installez Tesseract 5.",
        ),
    )
    record = _ingest(
        pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store
    )
    with pytest.raises(OCRUnavailableError) as excinfo:
        engine.ocr_pages(record, pages=[1], languages=["fra"])
    assert excinfo.value.code == "OCR_UNAVAILABLE"
    assert excinfo.value.details["install_hint"] == "Installez Tesseract 5."


def test_missing_language_pack_is_refused(
    pdf_fixtures_dir, pdf_settings, document_store
):
    from pdf_nlp_assistant.modules.m02_extraction.ocr import OcrEngine

    engine = OcrEngine(
        pdf_settings,
        document_store,
        status_provider=lambda: TesseractStatus(
            available=True,
            executable="tesseract",
            version="tesseract 5.0.0",
            languages=["eng"],
            missing_supported=["ara", "fra"],
            message="Packs manquants.",
        ),
    )
    record = _ingest(
        pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store
    )
    with pytest.raises(OCRLanguageMissingError) as excinfo:
        engine.ocr_pages(record, pages=[1], languages=["fra"])
    assert excinfo.value.details["missing_languages"] == ["fra"]


def test_scanned_pages_are_selected_from_extraction(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(
        pdf_fixtures_dir / "scanned_simulated.pdf", pdf_settings, document_store
    )
    pdf_pipeline.extract(record.id)
    assert pdf_pipeline.ocr.pages_to_ocr(record, None) == [1]


def test_ocr_page_limit_is_enforced(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(
        pdf_fixtures_dir / "multipage_native.pdf", pdf_settings, document_store
    )
    limited = pdf_settings.model_copy(deep=True)
    limited.pdf.max_ocr_pages_per_run = 1
    from pdf_nlp_assistant.modules.m02_extraction.ocr import OcrEngine

    engine = OcrEngine(limited, document_store)
    with pytest.raises(PageLimitExceededError):
        engine.pages_to_ocr(record, [1, 2, 3])


def test_real_ocr_when_tesseract_is_available(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline, tesseract: TesseractStatus
):
    record = _ingest(
        pdf_fixtures_dir / "scanned_simulated.pdf", pdf_settings, document_store
    )
    pdf_pipeline.extract(record.id)
    if not tesseract.available:
        with pytest.raises(OCRUnavailableError):
            pdf_pipeline.ocr_pages(record.id, pages=[1], languages=["eng"])
        return
    artifact = pdf_pipeline.ocr_pages(record.id, pages=[1], languages=["eng"])
    assert artifact["engine"] == "tesseract"
    assert artifact["engine_version"]
    page = artifact["pages"][0]
    assert page["status"] in {"SUCCESS", "EMPTY"}
    assert page["parameters"]["dpi"] >= 72
    assert page["duration_ms"] > 0
    if page["status"] == "SUCCESS":
        assert len(page["text"].strip()) > 0
        assert page["engine_confidence_mean"] is None or 0 <= page["engine_confidence_mean"] <= 100

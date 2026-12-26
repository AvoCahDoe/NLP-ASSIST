"""M02 - native extraction, page quality, scanned detection and RTL."""

from __future__ import annotations

from pathlib import Path

from pdf_nlp_assistant.modules.m01_ingestion.ingestion import ingest_pdf
from pdf_nlp_assistant.modules.m02_extraction.quality import (
    DOCUMENT_NATIVE,
    DOCUMENT_SCANNED,
    PAGE_NATIVE,
    PAGE_SCANNED,
    classify_document,
    classify_page,
)
from pdf_nlp_assistant.modules.m02_extraction.rtl import (
    analyze_text,
    contains_arabic,
    normalize_text,
    script_profile,
    unknown_character_count,
)


def _ingest(path: Path, pdf_settings, store):
    record, _, _ = ingest_pdf(
        path,
        original_filename=path.name,
        settings=pdf_settings,
        store=store,
    )
    return record


def test_native_extraction_is_real(pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.extract(record.id)
    assert artifact["summary"]["pages_extracted"] == 2
    assert artifact["summary"]["pages_failed"] == 0
    assert artifact["summary"]["total_characters"] > 200
    assert artifact["document_type"]["type"] == DOCUMENT_NATIVE

    page = artifact["pages"][0]
    assert page["extraction_method"] == "native"
    assert page["quality"]["label"] == PAGE_NATIVE
    assert "Rapport de test natif" in page["text"]
    assert page["width"] > 500 and page["height"] > 700
    assert page["blocks"]
    assert all(block["bbox"] for block in page["blocks"])
    assert page["words"]
    assert page["rtl"]["visual_reordering_applied_to_original"] is False


def test_extraction_preserves_accents_and_digits(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.extract(record.id)
    text = "\n".join(page["text"] for page in artifact["pages"])
    assert "éàçù" in text
    assert "0123456789" in text


def test_scanned_page_is_detected_but_not_ocred(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(
        pdf_fixtures_dir / "scanned_simulated.pdf", pdf_settings, document_store
    )
    artifact = pdf_pipeline.extract(record.id)
    assert artifact["document_type"]["type"] == DOCUMENT_SCANNED
    assert artifact["document_type"]["pages_needing_ocr"] == [1]
    page = artifact["pages"][0]
    assert page["text"] == ""
    assert page["quality"]["needs_ocr"] is True
    assert page["extraction_method"] == "native"
    assert page["images"]
    # Native extraction never fabricates OCR text.
    assert "ocr" not in page


def test_multipage_and_page_selection(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(
        pdf_fixtures_dir / "multipage_native.pdf", pdf_settings, document_store
    )
    artifact = pdf_pipeline.extract(record.id, pages=[2])
    assert artifact["selected_pages"] == [2]
    assert len(artifact["pages"]) == 1
    assert "page 2" in artifact["pages"][0]["text"]
    assert artifact["summary"]["pages_needing_ocr"] == []


def test_arabic_text_is_preserved_in_unicode_order(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    path = pdf_fixtures_dir / "arabic_rtl.pdf"
    if not path.exists():  # no Arabic capable TTF on this machine
        return
    record = _ingest(path, pdf_settings, document_store)
    artifact = pdf_pipeline.extract(record.id)
    text = artifact["pages"][0]["text"]
    assert contains_arabic(text)
    assert "مرحبا" in text
    page = artifact["pages"][0]
    assert page["rtl"]["contains_arabic"] is True
    assert page["rtl"]["mixed_direction"] is True
    assert page["rtl"]["visual_reordering_applied_to_original"] is False


def test_rtl_helpers_do_not_reverse_original():
    text = "مرحبا 2024 test"
    analysis = analyze_text(text)
    assert analysis["original_text"] == text
    assert analysis["normalized_text"] == text
    assert analysis["display_text"] != ""  # python-bidi installed
    assert analysis["rtl"]["mixed_direction"] is True
    assert normalize_text("  a\t b  ") == "a b"
    assert unknown_character_count("abc\ufffd") == 1
    assert script_profile("123")["dominant"] == "none"


def test_classification_labels():
    native = classify_page("A" * 40)
    assert native.label == PAGE_NATIVE and native.needs_ocr is False

    scanned = classify_page("", image_count=1)
    assert scanned.label == PAGE_SCANNED and scanned.needs_ocr is True

    empty = classify_page("", image_count=0)
    assert empty.label == "EMPTY"

    document = classify_document(
        [
            {"page_number": 1, "quality": {"label": PAGE_NATIVE, "needs_ocr": False}},
            {"page_number": 2, "quality": {"label": PAGE_SCANNED, "needs_ocr": True}},
        ]
    )
    assert document["type"] == "HYBRID"
    assert document["pages_needing_ocr"] == [2]

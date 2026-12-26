"""M01 - real PDF validation, metadata and secure storage."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf_nlp_assistant.core.errors import (
    CorruptedPDFError,
    EncryptedPDFError,
    FileTooLargeError,
    InvalidPDFError,
    PageLimitExceededError,
)
from pdf_nlp_assistant.modules.m01_ingestion.ingestion import ingest_pdf, inspect_pdf
from pdf_nlp_assistant.storage.files import safe_filename


def test_inspect_native_pdf(pdf_fixtures_dir: Path, pdf_settings):
    inspection = inspect_pdf(
        pdf_fixtures_dir / "native_text.pdf",
        original_filename="native_text.pdf",
        settings=pdf_settings,
    )
    assert inspection.page_count == 2
    assert inspection.size_bytes > 0
    assert inspection.is_encrypted is False
    assert inspection.pdf_version
    assert inspection.metadata.get("title") == "Rapport de test natif"


def test_ingest_persists_uuid_copy_and_detects_duplicate(
    pdf_fixtures_dir: Path, pdf_settings, document_store
):
    record, duplicate, inspection = ingest_pdf(
        pdf_fixtures_dir / "native_text.pdf",
        original_filename="native_text.pdf",
        settings=pdf_settings,
        store=document_store,
    )
    assert duplicate is False
    assert inspection.page_count == 2
    stored = document_store.document_path(record.id)
    assert stored.exists()
    assert stored.parent.parent == pdf_settings.storage_dir("uploads")
    assert stored.name == f"{record.id}.pdf"

    again, duplicate_again, _ = ingest_pdf(
        pdf_fixtures_dir / "native_text.pdf",
        original_filename="renamed.pdf",
        settings=pdf_settings,
        store=document_store,
    )
    assert duplicate_again is True
    assert again.id == record.id


def test_reject_empty_pdf(pdf_fixtures_dir: Path, pdf_settings):
    with pytest.raises(InvalidPDFError):
        inspect_pdf(
            pdf_fixtures_dir / "empty.pdf",
            original_filename="empty.pdf",
            settings=pdf_settings,
        )


def test_reject_fake_extension(pdf_fixtures_dir: Path, pdf_settings):
    with pytest.raises(InvalidPDFError) as excinfo:
        inspect_pdf(
            pdf_fixtures_dir / "fake.pdf",
            original_filename="fake.pdf",
            settings=pdf_settings,
        )
    assert "signature" in excinfo.value.message.lower()


def test_reject_non_pdf_extension(pdf_fixtures_dir: Path, pdf_settings):
    with pytest.raises(InvalidPDFError) as excinfo:
        inspect_pdf(
            pdf_fixtures_dir / "native_text.pdf",
            original_filename="native_text.txt",
            settings=pdf_settings,
        )
    assert excinfo.value.details["expected"] == ".pdf"


def test_reject_corrupted_pdf(pdf_fixtures_dir: Path, pdf_settings):
    with pytest.raises((CorruptedPDFError, InvalidPDFError)):
        inspect_pdf(
            pdf_fixtures_dir / "corrupted.pdf",
            original_filename="corrupted.pdf",
            settings=pdf_settings,
        )


def test_reject_encrypted_pdf_by_default(pdf_fixtures_dir: Path, pdf_settings):
    with pytest.raises(EncryptedPDFError):
        inspect_pdf(
            pdf_fixtures_dir / "encrypted.pdf",
            original_filename="encrypted.pdf",
            settings=pdf_settings,
        )


def test_encrypted_pdf_allowed_when_configured(pdf_fixtures_dir: Path, pdf_settings):
    allowed = pdf_settings.model_copy(deep=True)
    allowed.pdf.allow_encrypted = True
    with pytest.raises(EncryptedPDFError):
        # Password protected: even when allowed, an empty password must fail.
        inspect_pdf(
            pdf_fixtures_dir / "encrypted.pdf",
            original_filename="encrypted.pdf",
            settings=allowed,
        )


def test_page_limit_is_enforced(pdf_fixtures_dir: Path, pdf_settings):
    limited = pdf_settings.model_copy(deep=True)
    limited.limits.max_pages = 1
    with pytest.raises(PageLimitExceededError):
        inspect_pdf(
            pdf_fixtures_dir / "multipage_native.pdf",
            original_filename="multipage_native.pdf",
            settings=limited,
        )


def test_size_limit_is_enforced(tmp_path: Path, pdf_settings):
    limited = pdf_settings.model_copy(deep=True)
    limited.limits.max_upload_size_mb = 1
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024))
    with pytest.raises(FileTooLargeError):
        inspect_pdf(big, original_filename="big.pdf", settings=limited)


def test_safe_filename_blocks_traversal():
    assert safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert safe_filename("..\\..\\windows\\evil.pdf") == "evil.pdf"
    assert safe_filename("") == "document.pdf"
    assert safe_filename("con:.pdf").endswith(".pdf")


def test_path_traversal_document_id_is_rejected(document_store):
    with pytest.raises(Exception):
        document_store.document_path("../../etc/passwd")


def test_delete_removes_file_and_record(pdf_fixtures_dir: Path, pdf_settings, document_store):
    record, _, _ = ingest_pdf(
        pdf_fixtures_dir / "table_native.pdf",
        original_filename="table_native.pdf",
        settings=pdf_settings,
        store=document_store,
    )
    path = document_store.document_path(record.id)
    result = document_store.delete_document(record.id)
    assert result["deleted"] is True
    assert not path.exists()
    assert document_store.maybe_get(record.id) is None


def test_temp_cleanup(pdf_settings, document_store):
    import os
    import time

    temp_path = document_store.temporary_path()
    temp_path.write_bytes(b"%PDF-1.4\n")
    old = time.time() - 2 * 3600
    os.utime(temp_path, (old, old))
    result = document_store.cleanup_temp(max_age_hours=1)
    assert result["count"] >= 1
    assert not temp_path.exists()

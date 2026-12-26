"""Phase 06.2 document API endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.modules.m02_extraction.ocr import detect_tesseract


@pytest.fixture()
def pdf_client(pdf_settings):
    app = create_app(pdf_settings)
    with TestClient(app) as client:
        yield client


def _upload(client: TestClient, path: Path, *, filename: str | None = None):
    with path.open("rb") as handle:
        return client.post(
            "/documents/upload",
            files={"file": (filename or path.name, handle, "application/pdf")},
        )


def test_upload_list_and_details(pdf_client, pdf_fixtures_dir: Path):
    response = _upload(pdf_client, pdf_fixtures_dir / "native_text.pdf")
    assert response.status_code == 201, response.text
    body = response.json()
    document = body["document"]
    assert len(document["id"]) == 32
    assert document["page_count"] == 2
    assert document["sha256"]
    assert body["duplicate"] is False
    assert body["module_result"]["status"] == "SUCCESS"

    listing = pdf_client.get("/documents").json()
    assert listing["count"] == 1
    assert listing["documents"][0]["id"] == document["id"]
    assert "storage" in listing

    detail = pdf_client.get(f"/documents/{document['id']}")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["document"]["id"] == document["id"]
    assert payload["native_dependencies"]["tesseract"]["available"] in (True, False)


def test_duplicate_upload_does_not_create_second_file(pdf_client, pdf_fixtures_dir: Path):
    first = _upload(pdf_client, pdf_fixtures_dir / "table_native.pdf")
    second = _upload(
        pdf_client, pdf_fixtures_dir / "table_native.pdf", filename="copie.pdf"
    )
    assert second.status_code == 201
    assert second.json()["duplicate"] is True
    assert second.json()["document"]["id"] == first.json()["document"]["id"]
    assert pdf_client.get("/documents").json()["count"] == 1


def test_invalid_files_are_structured_errors(pdf_client, pdf_fixtures_dir: Path):
    fake = _upload(pdf_client, pdf_fixtures_dir / "fake.pdf")
    assert fake.status_code == 400
    assert fake.json()["error"]["code"] == "INVALID_PDF"

    empty = _upload(pdf_client, pdf_fixtures_dir / "empty.pdf")
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "INVALID_PDF"

    corrupted = _upload(pdf_client, pdf_fixtures_dir / "corrupted.pdf")
    assert corrupted.status_code in (400, 422)
    assert corrupted.json()["error"]["code"] in {"INVALID_PDF", "PDF_CORRUPT"}

    encrypted = _upload(pdf_client, pdf_fixtures_dir / "encrypted.pdf")
    assert encrypted.status_code == 422
    assert encrypted.json()["error"]["code"] == "PDF_ENCRYPTED"


def test_extraction_layout_and_page_endpoints(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(pdf_client, pdf_fixtures_dir / "table_native.pdf").json()[
        "document"
    ]["id"]

    extraction = pdf_client.post(f"/documents/{document_id}/extract", json={})
    assert extraction.status_code == 200, extraction.text
    ext = extraction.json()
    assert ext["summary"]["pages_extracted"] == 1
    assert ext["document_type"]["type"] == "NATIVE"
    assert ext["module_result"]["status"] == "SUCCESS"

    layout = pdf_client.post(f"/documents/{document_id}/layout", json={})
    assert layout.status_code == 200, layout.text
    lay = layout.json()
    assert lay["engine"] == "native"
    assert lay["summary"]["type_counts"]["TABLE"] == 1

    pages = pdf_client.get(f"/documents/{document_id}/pages").json()
    assert pages["page_count"] == 1
    assert pages["pages"][0]["char_count"] > 0

    page = pdf_client.get(f"/documents/{document_id}/pages/1")
    assert page.status_code == 200
    page_payload = page.json()
    assert "Région" in page_payload["text"]
    assert page_payload["layout"] is not None
    assert page_payload["ocr"] is None

    text = pdf_client.get(f"/documents/{document_id}/text")
    assert text.status_code == 200
    assert "text/plain" in text.headers["content-type"]
    assert "Région" in text.text

    original = pdf_client.get(f"/documents/{document_id}/file")
    assert original.status_code == 200
    assert original.content.startswith(b"%PDF-")


def test_extraction_page_out_of_range(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(pdf_client, pdf_fixtures_dir / "native_text.pdf").json()[
        "document"
    ]["id"]
    response = pdf_client.post(
        f"/documents/{document_id}/extract", json={"pages": [99]}
    )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "PDF_EXTRACTION_ERROR"


def test_ocr_endpoint_refuses_without_tesseract(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(
        pdf_client, pdf_fixtures_dir / "scanned_simulated.pdf"
    ).json()["document"]["id"]
    pdf_client.post(f"/documents/{document_id}/extract", json={})
    response = pdf_client.post(
        f"/documents/{document_id}/ocr", json={"pages": [1], "languages": ["eng"]}
    )
    settings = pdf_client.app.state.pdfnlp.settings
    status = detect_tesseract(
        executable=settings.pdf.tesseract_executable,
        tessdata_dir=settings.pdf.tessdata_dir,
    )
    if status.available:
        assert response.status_code == 200, response.text
        assert response.json()["engine"] == "tesseract"
    else:
        assert response.status_code == 503, response.text
        body = response.json()
        assert body["error"]["code"] == "OCR_UNAVAILABLE"
        assert "install_hint" in body["error"]["details"]
        # No text may be returned when OCR is unavailable.
        assert "pages" not in body or body.get("pages") in (None, [])


def test_layout_docling_request_is_503(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(pdf_client, pdf_fixtures_dir / "native_text.pdf").json()[
        "document"
    ]["id"]
    response = pdf_client.post(
        f"/documents/{document_id}/layout", json={"engine": "docling"}
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "LAYOUT_ENGINE_UNAVAILABLE"


def test_process_endpoint(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(pdf_client, pdf_fixtures_dir / "native_text.pdf").json()[
        "document"
    ]["id"]
    response = pdf_client.post(
        f"/documents/{document_id}/process",
        json={
            "pages": None,
            "run_ocr": False,
            "layout_engine": "native",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["extraction"]["pages_extracted"] == 2
    assert body["layout"]["pages"] == 2
    assert body["result"]["summary"]["page_count"] == 2
    assert body["result"]["summary"]["extraction_pages"] == 2


def test_unknown_document_is_404(pdf_client):
    for method, path in (
        ("get", "/documents/deadbeef"),
        ("get", "/documents/deadbeef/pages/1"),
        ("delete", "/documents/deadbeef"),
    ):
        response = getattr(pdf_client, method)(path)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_delete_removes_document(pdf_client, pdf_fixtures_dir: Path):
    document_id = _upload(pdf_client, pdf_fixtures_dir / "multipage_native.pdf").json()[
        "document"
    ]["id"]
    response = pdf_client.delete(f"/documents/{document_id}")
    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert pdf_client.get(f"/documents/{document_id}").status_code == 404


def test_upload_requires_pdf_extension(pdf_client, pdf_fixtures_dir: Path):
    response = _upload(
        pdf_client, pdf_fixtures_dir / "native_text.pdf", filename="document.txt"
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PDF"

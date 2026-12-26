# -*- coding: utf-8 -*-
"""Phase 06.3 linguistic API: routes, envelopes, errors and document analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.runtime.resources import HardwareSnapshot


@pytest.fixture(scope="module")
def client(settings):
    app = create_app(settings)
    snapshot = HardwareSnapshot(
        captured_at=datetime.now(timezone.utc),
        platform="test",
        python_version="3.12",
        cpu_count_logical=8,
        cpu_percent=0.0,
        ram_total_mb=16_000.0,
        ram_available_mb=8_000.0,
        disk_free_gb=100.0,
        gpu_available=False,
        gpu_name=None,
        gpu_memory_mb=None,
        gpu_source="none",
    )
    app.state.pdfnlp.resources._snapshot_provider = lambda: snapshot
    with TestClient(app) as test_client:
        yield test_client


def test_capabilities_expose_real_availability(client):
    response = client.get("/api/linguistic/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["languages"] == ["ar", "fr", "en", "mixed"]
    availability = body["availability"]
    assert availability["preprocessing"] is True
    assert availability["language_detection"] is True
    assert availability["ner_production"] is body["ner"]["production"]["available"]
    assert availability["ner_engine"] == (
        "production" if availability["ner_production"] else "rules"
    )
    assert availability["pos"] in {"hmm", "stanza"}
    assert availability["dependency"] in {"academic_heuristic", "stanza"}
    assert availability["constituency"] is True
    assert body["policy"]["gpu_used"] is False
    assert body["policy"]["automatic_downloads"] is False


def test_datasets_and_evaluations_are_reported(client):
    datasets = client.get("/api/linguistic/datasets")
    assert datasets.status_code == 200
    body = datasets.json()
    assert "AdminSet-NER" in body["ner"]["datasets"]
    assert body["pos"]
    ner_eval = client.get("/api/linguistic/evaluation/ner")
    assert ner_eval.status_code == 200
    assert set(ner_eval.json()["results"]) >= {"fr", "ar"}
    pos_eval = client.get("/api/linguistic/evaluation/pos")
    assert pos_eval.status_code == 200
    assert set(pos_eval.json()["results"]) >= {"ar", "fr", "en"}


def test_preprocess_route_returns_module_result(client):
    response = client.post(
        "/api/linguistic/preprocess",
        json={"text": "Le président visite Paris.", "language": "fr"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["task_id"] == "TEXT_PREPROCESSING"
    assert body["module_name"] == "M04"
    assert body["status"] == "SUCCESS"
    assert body["data"]["tokens"]
    assert "text" not in body["input_reference"]

    with_options = client.post(
        "/api/linguistic/preprocess",
        json={
            "text": "Bonjour, le monde !",
            "language": "fr",
            "options": {"remove_punctuation": True},
        },
    )
    assert with_options.status_code == 200
    assert with_options.json()["data"]["cleaned"] == "Bonjour le monde"


def test_language_route_never_invents_confidence(client):
    body = client.post(
        "/api/linguistic/language",
        json={"text": "Le président de la République visite Paris."},
    ).json()
    assert body["status"] == "SUCCESS"
    assert body["data"]["language"] == "fr"
    assert body["data"]["confidence"] is None
    assert body["data"]["confidence_available"] is False


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/api/linguistic/ner",
            {
                "text": "Emmanuel Macron visite Paris le 12 mai 2024.",
                "language": "fr",
            },
        ),
        (
            "/api/linguistic/pos",
            {"text": "Le président visite Paris.", "language": "fr"},
        ),
        (
            "/api/linguistic/dependency",
            {"text": "Le président visite Paris.", "language": "fr"},
        ),
    ],
)
def test_single_task_routes(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "1.0"
    assert body["module_name"] == "M05"
    assert body["status"] == "SUCCESS"
    assert body["language"] == "fr"
    assert body["input_reference"]["sha256"]
    assert body["data"]


def test_ner_route_offsets_and_honesty(client):
    text = "Emmanuel Macron visite Paris le 12 mai 2024."
    body = client.post(
        "/api/linguistic/ner", json={"text": text, "language": "fr"}
    ).json()
    entities = body["data"]["entities"]
    assert entities
    for entity in entities:
        assert text[entity["start"] : entity["end"]] == entity["text"]
        assert entity["confidence"] is None
    production = body["data"]["production"]
    assert body["data"]["engine"] == (
        "production" if production["available"] else "rules"
    )
    if production["available"]:
        assert body["data"]["model"] == "Davlan/xlm-roberta-base-ner-hrl"


def test_constituency_route_returns_real_english_parse(client):
    response = client.post(
        "/api/linguistic/constituency", json={"text": "Hello world.", "language": "en"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["task_id"] == "CONSTITUENCY_PARSING"
    assert body["status"] == "SUCCESS"
    assert body["data"]["available"] is True
    assert body["data"]["tree"]
    assert body["execution_metadata"]["real_inference"] is True


def test_complete_analysis_route(client):
    text = "Le président Emmanuel Macron visite Paris le 12 mai 2024."
    response = client.post(
        "/api/linguistic/analyze", json={"text": text, "language": "fr"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["module"] == "PHASE_06_3_LINGUISTIC"
    assert body["language"] == "fr"
    assert body["summary"]["token_count"] > 0
    assert body["summary"]["tree_valid"] is True
    assert set(body["module_results"]) == {
        "TEXT_PREPROCESSING",
        "LANGUAGE_DETECTION",
        "NER",
        "POS_TAGGING",
        "DEPENDENCY_PARSING",
        "CONSTITUENCY_PARSING",
    }
    assert body["module_results"]["TEXT_PREPROCESSING"]["module_name"] == "M04"


def test_empty_analysis_is_safe(client):
    body = client.post(
        "/api/linguistic/analyze", json={"text": "", "language": "auto"}
    ).json()
    assert body["language"] is None
    assert body["ner"]["entities"] == []
    assert body["dependency"]["tokens"] == []


def test_invalid_inputs_are_rejected_cleanly(client):
    unsupported = client.post(
        "/api/linguistic/preprocess", json={"text": "Guten Tag", "language": "de"}
    )
    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "VALIDATION_ERROR"

    missing = client.post("/api/linguistic/ner", json={"tex": "x"})
    assert missing.status_code == 422
    assert missing.json()["error"]["code"] == "VALIDATION_ERROR"

    too_long = client.post(
        "/api/linguistic/preprocess", json={"text": "a " * 200_000, "language": "en"}
    )
    assert too_long.status_code == 413
    assert too_long.json()["error"]["code"] == "TEXT_TOO_LONG"

    bad_engine = client.post(
        "/api/linguistic/ner", json={"text": "Paris", "engine": "magic"}
    )
    assert bad_engine.status_code == 422


def test_document_analysis_uses_extracted_text(
    client, pdf_fixtures_dir: Path
):
    with (pdf_fixtures_dir / "native_text.pdf").open("rb") as handle:
        upload = client.post(
            "/documents/upload",
            files={"file": ("native_text.pdf", handle, "application/pdf")},
        )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["document"]["id"]
    try:
        assert client.post(f"/documents/{document_id}/extract").status_code == 200
        response = client.post(
            f"/api/linguistic/documents/{document_id}/analyze",
            json={"language": "auto"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["document_id"] == document_id
        assert body["input"]["char_count"] > 0
        assert body["preprocessing"]["tokens"]
        assert body["module_results"]["NER"]["task_id"] == "NER"
    finally:
        client.delete(f"/documents/{document_id}")


def test_document_analysis_missing_document_is_404(client):
    response = client.post(
        "/api/linguistic/documents/does-not-exist/analyze", json={"language": "fr"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

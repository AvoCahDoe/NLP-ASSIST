"""FastAPI foundation endpoints, tested with TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app


@pytest.fixture(scope="module")
def client(settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def commercial_client(settings):
    commercial = settings.model_copy(deep=True)
    commercial.licenses.mode = "COMMERCIAL"
    app = create_app(commercial)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "pdf-nlp-assistant-foundation"
    assert body["version"] == "0.1.0"
    assert body["license_mode"] == "ACADEMIC"
    assert body["uptime_seconds"] >= 0


def test_ready(client):
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    checks = {check["name"]: check for check in body["checks"]}
    assert checks["configuration"]["ok"] is True
    assert checks["model_registry"]["ok"] is True
    assert checks["task_graph"]["ok"] is True
    assert checks["storage"]["ok"] is True
    assert checks["native_dependencies"]["required"] is False
    assert checks["test_pdfs"]["required"] is False


def test_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert body["license_mode"] == "ACADEMIC"
    assert body["counts"]["total"] == 40
    assert body["counts"]["production"] == 21
    assert len(body["models"]) == 40
    assert body["counts"]["blocked_in_mode"] == 0
    assert all("license_decision" in model for model in body["models"])
    ids = {model["id"] for model in body["models"]}
    assert {"mbart-50", "nllb-600m", "mt5-base", "benepar"}.issubset(ids)


def test_models_filters(client):
    production = client.get("/models", params={"role": "PRODUCTION"}).json()
    assert production["counts"]["returned"] == 21
    assert all(model["role"] == "PRODUCTION" for model in production["models"])

    translation = client.get("/models", params={"task": "TRANSLATION"}).json()
    assert {model["id"] for model in translation["models"]} == {
        "m2m100-418m",
        "nllb-600m",
        "mbart-50",
        "opus-mt-ar-fr",
    }


def test_commercial_models_are_blocked(commercial_client):
    body = commercial_client.get("/models").json()
    assert body["license_mode"] == "COMMERCIAL"
    blocked = set(body["blocked_models"])
    assert {"mbart-50", "nllb-600m", "mms-tts-ara"}.issubset(blocked)
    assert body["counts"]["blocked_in_mode"] > 0
    mbart = next(model for model in body["models"] if model["id"] == "mbart-50")
    assert mbart["license_decision"]["reason"] == "LICENSE_PENDING_VERIFICATION_COMMERCIAL_BLOCKED"


def test_commercial_allowed_only_filter(commercial_client):
    body = commercial_client.get("/models", params={"allowed_only": "true"}).json()
    assert body["models"]
    assert all(model["licensed_for_mode"] for model in body["models"])


def test_plan_adds_dependencies(client):
    response = client.post("/tasks/plan", json={"tasks": ["NER"]})
    assert response.status_code == 200
    body = response.json()
    order = body["plan"]["order"]
    assert order[0] == "PDF_UPLOAD"
    assert order[-1] == "NER"
    assert "SUMMARIZATION" not in order
    assert set(body["feasibility"]) == set(order)
    assert body["plan"]["edges"]


def test_plan_translation_in_academic_mode(client):
    body = client.post("/tasks/plan", json={"tasks": ["TRANSLATION"]}).json()
    feasibility = body["feasibility"]["TRANSLATION"]
    assert any(model["allowed"] for model in feasibility["models"])
    assert feasibility["selected_model"] is not None
    assert "resource" in feasibility
    # Availability additionally depends on real free RAM; never assert it blindly.


def test_plan_translation_keeps_mit_alternative_in_commercial_mode(commercial_client):
    body = commercial_client.post("/tasks/plan", json={"tasks": ["TRANSLATION"]}).json()
    feasibility = body["feasibility"]["TRANSLATION"]
    assert body["license_mode"] == "COMMERCIAL"
    models = {item["model_id"]: item for item in feasibility["models"]}
    assert models["m2m100-418m"]["allowed"] is True
    assert models["nllb-600m"]["allowed"] is False
    assert "nllb-600m" in feasibility["blocked_models"]


def test_plan_tts_uses_generic_router(client):
    body = client.post("/tasks/plan", json={"tasks": ["TEXT_TO_SPEECH"]}).json()
    info = client.get("/api/speech/models").json()["tts_alias"]
    feasibility = body["feasibility"]["TEXT_TO_SPEECH"]
    assert body["plan"]["tasks"][0]["enabled"] is True
    assert feasibility["available"] is info["available"]
    assert feasibility["speech_model"]["model_id"] == "mms-tts"
    assert not any(warning.startswith("TASK_DISABLED:TEXT_TO_SPEECH") for warning in body["warnings"])


def test_unknown_task_returns_422_envelope(client):
    response = client.post("/tasks/plan", json={"tasks": ["NOT_A_TASK"]})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "TASK_DEPENDENCY_ERROR"
    assert body["error"]["details"]["unknown_tasks"] == ["NOT_A_TASK"]


def test_empty_task_list_is_validation_error(client):
    response = client.post("/tasks/plan", json={"tasks": []})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_extra_field_is_validation_error(client):
    response = client.post("/tasks/plan", json={"tasks": ["NER"], "execute": True})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_tasks_endpoint(client):
    body = client.get("/tasks").json()
    assert len(body["tasks"]) == 33
    names = {task["name"] for task in body["tasks"]}
    assert {"PDF_UPLOAD", "NER", "TRANSLATION", "TEXT_TO_SPEECH"}.issubset(names)
    tts = next(task for task in body["tasks"] if task["name"] == "TEXT_TO_SPEECH")
    assert tts["enabled"] is True
    assert tts["dependencies"] == []


def test_resources_endpoint(client):
    body = client.get("/resources").json()
    assert "snapshot" in body
    assert body["limits"]["max_heavy_models"] == 1
    assert body["limits"]["ram_safety_margin_gb"] == 3.0
    assert body["snapshot"]["gpu_available"] in (True, False)
    assert body["snapshot"]["ram_total_mb"] > 0


def test_root_endpoint(client):
    body = client.get("/").json()
    assert "/tasks/plan" in body["endpoints"]

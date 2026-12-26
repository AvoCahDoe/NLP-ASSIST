from io import BytesIO
from pathlib import Path
import wave

from fastapi.testclient import TestClient
from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.core.settings import AppSettings


ROOT = Path(__file__).resolve().parents[1]


def client() -> TestClient:
    return TestClient(create_app(AppSettings(project_root=ROOT)))


def wav_fixture() -> bytes:
    target = BytesIO()
    with wave.open(target, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 1600)
    return target.getvalue()


def test_text_workflow_executes_only_requested_tasks_and_ancestors():
    api = client()
    text = "The local workflow preserves source text. A short summary uses its existing extractor."
    plan = api.post("/tasks/plan", json={"tasks": ["SUMMARIZATION"], "context": {"text": text}})
    assert plan.status_code == 200
    order = plan.json()["plan"]["order"]
    assert "PDF_EXTRACTION" not in order
    assert order == ["TEXT_PREPROCESSING", "LANGUAGE_DETECTION", "SUMMARIZATION"]

    response = api.post("/tasks/execute", json={"tasks": ["SUMMARIZATION"], "context": {"text": text}})
    assert response.status_code == 200
    result = response.json()["report"]
    assert result["summary"]["SUCCESS"] == 3
    assert result["statuses"]["SUMMARIZATION"] == "SUCCESS"
    assert {item["task_id"] for item in result["results"]} == set(order)
    assert all("module_name" in item and "status" in item for item in result["results"])


def test_pdf_workflow_extracts_then_summarizes_using_document_context():
    api = client()
    pdf = ROOT / "tests" / "fixtures" / "pdfs" / "native_text.pdf"
    uploaded = api.post("/documents/upload", files={"file": ("sample.pdf", pdf.read_bytes(), "application/pdf")})
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document"]["id"]

    response = api.post("/tasks/execute", json={"tasks": ["SUMMARIZATION"], "context": {"document_id": document_id}})
    assert response.status_code == 200
    body = response.json()
    assert "PDF_EXTRACTION" in body["report"]["order"]
    assert body["report"]["statuses"]["PDF_EXTRACTION"] == "SUCCESS"
    assert body["report"]["statuses"]["SUMMARIZATION"] in {"SUCCESS", "PARTIAL_SUCCESS"}


def test_audio_workflow_reflects_asr_availability_without_fabricating_text():
    api = client()
    asr = api.get("/api/speech/models").json()["asr"]
    uploaded = api.post("/api/speech/audio", files={"file": ("voice.wav", wav_fixture(), "audio/wav")})
    audio_id = uploaded.json()["data"]["audio_id"]
    response = api.post(
        "/tasks/execute",
        json={"tasks": ["SPEECH_TO_TEXT", "SUMMARIZATION"], "context": {"audio_id": audio_id, "language": "en"}},
    )
    assert response.status_code == 200
    report = response.json()["report"]
    assert report["order"].index("SPEECH_TO_TEXT") < report["order"].index("TEXT_PREPROCESSING")
    results = {item["task_id"]: item for item in report["results"]}
    speech_result = results["SPEECH_TO_TEXT"]
    if asr["available"]:
        assert speech_result["status"] == "SUCCESS"
        assert speech_result["model_id"] == "whisper-small"
        assert speech_result["execution_metadata"]["real_inference"] is True
        transcript = speech_result["data"]["transcript"]
        assert transcript == " ".join(
            segment["text"].strip() for segment in speech_result["data"]["segments"]
        ).strip()
        if not transcript:
            assert results["SUMMARIZATION"]["status"] == "SKIPPED"
            assert results["SUMMARIZATION"]["data"] == {}
    else:
        assert speech_result["status"] == "FAILED"
        assert speech_result["execution_metadata"]["real_inference"] is False
        reason = asr["reason"]
        code = (
            "LICENSE_BLOCKED"
            if reason.startswith("LICENSE")
            else "RESOURCE_BLOCKED"
            if reason.startswith("RESOURCE")
            else "MODEL_UNAVAILABLE"
        )
        assert speech_result["errors"][0].startswith(code)
        assert results["SUMMARIZATION"]["status"] == "SKIPPED"
        assert results["SUMMARIZATION"]["data"] == {}


def test_task_execute_rejects_unknown_tasks_and_preserves_module_result_shape():
    api = client()
    unknown = api.post("/tasks/execute", json={"tasks": ["NOT_A_TASK"]})
    assert unknown.status_code == 422
    response = api.post(
        "/tasks/execute",
        json={"tasks": ["TEXT_PREPROCESSING"], "context": {"text": "Existing ModuleResult contract."}},
    )
    result = response.json()["report"]["results"][0]
    assert result["module_name"] == "M04"
    assert result["status"] == "SUCCESS"
    assert isinstance(result["data"], dict)


def test_word2vec_api_loads_existing_checkpoints_and_returns_real_vectors():
    api = client()
    from pdf_nlp_assistant.services.word2vec_service import _load_cbow, _load_skipgram
    from pdf_nlp_assistant.adapters import word2vec_adapter
    from pdf_nlp_assistant.adapters.word2vec_adapter import Word2VecAdapter
    from pdf_nlp_assistant.registry.model_registry import ModelRegistry

    checkpoints = {"cbow": _load_cbow(), "skipgram": _load_skipgram()}
    registry = ModelRegistry.from_yaml(ROOT / "configs" / "models.yaml")
    assert word2vec_adapter._CBOW_PATH.is_file()
    assert word2vec_adapter._SKIPGRAM_PATH.is_file()
    metadata = api.get("/api/word2vec/models")
    assert metadata.status_code == 200
    for model_name, checkpoint in checkpoints.items():
        word = next(iter(checkpoint["word_to_idx"]))
        response = api.get(
            "/api/word2vec/embedding",
            params={"word": word, "model": model_name},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["embedding_dim"] == checkpoint["embed_dim"]
        assert body["embedding"]
        record = registry.get(f"word2vec-{model_name}")
        adapter_result = Word2VecAdapter(record).run(
            "word_embedding", {"word": word}
        )
        assert adapter_result.status.value == "SUCCESS"


def test_sentiment_model_status_and_missing_checkpoints_are_explicit():
    api = client()
    body = api.get("/api/sentiment/models")
    assert body.status_code == 200
    statuses = body.json()["models"]
    assert set(statuses) == {"lstm", "gru", "simplernn"}
    for model_name, status in statuses.items():
        assert status["model_id"] == f"{model_name}-imdb"
        assert status["available"] == (
            status["weights_present"] and status["tensorflow_installed"]
        )

    if not statuses["lstm"]["available"]:
        response = api.post(
            "/api/sentiment/predict",
            json={"text": "A useful, entertaining film.", "model": "lstm"},
        )
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "MODEL_UNAVAILABLE"


def test_streamlit_feature_navigation_preserves_all_sections():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py"), default_timeout=60)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    expected_tabs = {
        "Accueil / Dashboard",
        "Traitement PDF",
        "Analyse Linguistique",
        "Classification",
        "Recherche et Similarité",
        "Résumé de Documents",
        "Traduction",
        "Traitement Vocal",
        "Word2Vec — Arabic",
        "Analyse de Sentiment — IMDB",
    }
    assert expected_tabs.issubset({tab.label for tab in app.tabs})


from io import BytesIO
import importlib.util
from pathlib import Path
import wave

import pytest
from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.core.settings import AppSettings, SpeechSettings
from pdf_nlp_assistant.modules.m10_speech.audio_store import AudioStore
from pdf_nlp_assistant.modules.m10_speech.service import SpeechService, character_error_rate, normalize_arabic_for_evaluation, word_error_rate


ROOT = Path(__file__).resolve().parents[1]


def wav_bytes(*, seconds: float = 0.2, rate: int = 16000, channels: int = 1) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        frames = int(seconds * rate)
        audio.writeframes(b"\x00\x00" * frames * channels)
    return buffer.getvalue()


@pytest.fixture
def client():
    return TestClient(create_app(AppSettings(project_root=ROOT)))


def upload(client, name="speech.wav", payload=None):
    return client.post("/api/speech/audio", files={"file": (name, payload if payload is not None else wav_bytes(), "audio/wav")})


def assert_asr_availability_is_consistent(asr):
    if asr["available"]:
        assert asr["reason"] is None
        assert asr["license"]["allowed"]
        assert asr["weights_present"]
        assert not asr["missing_companion_paths"]
        assert all(asr["packages"].values())
        assert asr["resource"] is not None and asr["resource"]["allowed"]
    else:
        assert asr["reason"]


def expected_asr_error_code(reason):
    if reason.startswith("LICENSE"):
        return "LICENSE_BLOCKED"
    if reason.startswith("RESOURCE"):
        return "RESOURCE_BLOCKED"
    return "MODEL_UNAVAILABLE"


def test_wav_upload_metadata_preserves_original_and_download(client):
    source = wav_bytes(seconds=0.25, rate=16000, channels=1)
    response = upload(client, r"..\..\fake.wav", source)
    assert response.status_code == 201
    result = response.json()
    assert result["status"] == "SUCCESS"
    metadata = result["data"]
    assert metadata["duration_seconds"] == 0.25
    assert metadata["sample_rate_hz"] == 16000 and metadata["channels"] == 1
    assert metadata["original_filename"] == "fake.wav"
    downloaded = client.get(f"/api/speech/audio/{metadata['audio_id']}/download")
    assert downloaded.status_code == 200 and downloaded.content == source


def test_audio_rejects_empty_corrupt_and_unsupported(client):
    assert upload(client, "empty.wav", b"").status_code == 422
    assert upload(client, "bad.wav", b"not a wave file").status_code == 422
    expected_mp3_status = 422 if importlib.util.find_spec("av") else 415
    assert upload(client, "bad.mp3", b"ID3").status_code == expected_mp3_status
    assert upload(client, "clip.aac", b"random").status_code == 415


def test_audio_size_duration_rate_and_channel_limits():
    settings = AppSettings(project_root=ROOT, speech=SpeechSettings(max_audio_upload_mb=1))
    client = TestClient(create_app(settings))
    oversized = client.post("/api/speech/audio", files={"file": ("big.wav", b"x" * (1024 * 1024 + 5), "audio/wav")})
    assert oversized.status_code == 413

    duration_client = TestClient(create_app(AppSettings(project_root=ROOT, speech=SpeechSettings(max_audio_duration_seconds=1))))
    assert upload(duration_client, payload=wav_bytes(seconds=1.1)).status_code == 413
    bad_rate = duration_client.post("/api/speech/audio", files={"file": ("rate.wav", wav_bytes(rate=4000), "audio/wav")})
    assert bad_rate.status_code == 422
    multichannel = duration_client.post("/api/speech/audio", files={"file": ("multi.wav", wav_bytes(channels=4), "audio/wav")})
    assert multichannel.status_code == 422


def test_asr_availability_darija_distinction_and_no_fake_transcript(client):
    asr = client.get("/api/speech/models").json()["asr"]
    assert_asr_availability_is_consistent(asr)
    metadata = upload(client).json()["data"]
    response = client.post("/api/speech/transcribe", json={"audio_id": metadata["audio_id"], "language": "en"})
    body = response.json()
    assert body["data"]["audio_id"] == metadata["audio_id"]
    if asr["available"]:
        assert response.status_code == 200
        assert body["status"] == "SUCCESS"
        assert body["model_id"] == "whisper-small"
        assert body["execution_metadata"]["real_inference"] is True
        assert isinstance(body["data"]["transcript"], str)
        assert body["data"]["transcript"] == " ".join(
            segment["text"].strip() for segment in body["data"]["segments"]
        ).strip()
    else:
        assert response.status_code == 503
        assert body["status"] == "FAILED"
        assert body["execution_metadata"]["real_inference"] is False
        assert body["errors"][0].startswith(expected_asr_error_code(asr["reason"]))
    darija = client.post("/api/speech/transcribe", json={"audio_id": metadata["audio_id"], "language": "darija"})
    assert darija.status_code == 422 and darija.json()["detail"]["code"] == "DARIJA_ASR_UNAVAILABLE"


def test_tts_model_availability_and_unsupported_language(client):
    info = client.get("/api/speech/models").json()
    assert_asr_availability_is_consistent(info["asr"])
    assert info["asr"]["darija_supported"] is False and info["tts"]["darija_supported"] is False
    assert info["tts"]["model_id"] == "mms-tts-eng"
    assert {
        language: model["model_id"]
        for language, model in info["tts_by_language"].items()
    } == {"ar": "mms-tts-ara", "fr": "mms-tts-fra", "en": "mms-tts-eng"}
    assert info["tts_alias"]["model_id"] == "mms-tts"
    assert info["tts_alias"]["adapter_implemented"] is True
    assert set(info["tts_alias"]["routes"]) == {"ar", "fr", "en"}
    response = client.post("/api/speech/synthesize", json={"text": "Hello from a local text to speech request.", "language": "en", "model_id": "mms-tts"})
    english_model = info["tts_by_language"]["en"]
    assert response.status_code == (200 if english_model["available"] else 503)
    if english_model["available"]:
        assert english_model["weights_present"] and english_model["tokenizer_present"]
        assert response.json()["data"]["real_inference"] is True
        assert response.json()["model_id"] == "mms-tts-eng"
        assert response.json()["data"]["requested_model_id"] == "mms-tts"
    else:
        assert response.json()["status"] == "FAILED"
        assert "MODEL_UNAVAILABLE" in response.json()["errors"][0]
    assert all(
        not model["available"] or model["weights_present"] and model["tokenizer_present"]
        for model in info["tts_by_language"].values()
    )
    for language, text, expected_model_id in (
        ("ar", "مرحبا", "mms-tts-ara"),
        ("fr", "Bonjour", "mms-tts-fra"),
    ):
        response = client.post(
            "/api/speech/synthesize",
            json={"text": text, "language": language, "model_id": "mms-tts"},
        )
        status = info["tts_by_language"][language]
        assert response.status_code == (200 if status["available"] else 503)
        if status["available"]:
            assert response.json()["model_id"] == expected_model_id
            assert response.json()["data"]["requested_model_id"] == "mms-tts"
            assert response.json()["data"]["real_inference"] is True
    mismatch = client.post(
        "/api/speech/synthesize",
        json={"text": "Bonjour", "language": "fr", "model_id": "mms-tts-eng"},
    )
    assert mismatch.status_code == 422
    speecht5 = info["speecht5"]
    assert speecht5["model_id"] == "speecht5"
    if speecht5["available"]:
        speech_response = client.post(
            "/api/speech/synthesize",
            json={"text": "Hello from SpeechT5.", "language": "en", "model_id": "speecht5"},
        )
        assert speech_response.status_code == 200
        assert speech_response.json()["model_id"] == "speecht5"
        assert speech_response.json()["data"]["real_inference"] is True
        assert speech_response.json()["data"]["duration_seconds"] > 0


def test_resource_license_gate_and_cpu_audio_backend(client):
    info = client.get("/api/speech/models").json()
    assert info["dependencies"]["ffmpeg"] is False
    assert info["dependencies"]["faster_whisper"] is True
    assert info["dependencies"]["pyav"] is True
    assert_asr_availability_is_consistent(info["asr"])
    assert isinstance(info["dependencies"]["torch"], bool)
    from pdf_nlp_assistant.core.settings import LicenseSettings
    commercial = TestClient(create_app(AppSettings(project_root=ROOT, licenses=LicenseSettings(mode="COMMERCIAL"))))
    models = commercial.get("/api/speech/models").json()
    model = models["asr"]
    assert model["available"] is False
    assert model["reason"].startswith("LICENSE")
    assert models["tts_alias"]["available"] is False
    response = commercial.post(
        "/api/speech/synthesize",
        json={"text": "No commercial synthesis", "language": "en", "model_id": "mms-tts"},
    )
    assert response.status_code == 403
    assert response.json()["errors"][0].startswith("LICENSE_BLOCKED")


def test_wer_cer_and_optional_arabic_normalization():
    assert word_error_rate("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert character_error_rate("cat", "cut") == pytest.approx(1 / 3)
    assert normalize_arabic_for_evaluation("إِنَّ القِطّـةَ") == "ان القطه"
    assert word_error_rate("إِنَّ القِطّـةَ", "ان القطه", arabic_normalize=True) == 0


def test_speech_dag_executor_and_module_result_contract(client):
    state = client.app.state.pdfnlp
    assert "SPEECH_TO_TEXT" in state.orchestrator.executors
    assert "TEXT_TO_SPEECH" in state.orchestrator.executors
    asr = state.speech.runtime.asr_availability()
    assert_asr_availability_is_consistent(asr)
    metadata = upload(client).json()["data"]
    response = client.post(
        "/tasks/execute",
        json={
            "tasks": ["SPEECH_TO_TEXT"],
            "context": {"audio_id": metadata["audio_id"], "language": "en"},
        },
    )
    assert response.status_code == 200
    results = response.json()["report"]["results"]
    result = next(item for item in results if item["task_id"] == "SPEECH_TO_TEXT")
    assert result["module_name"] == "M10"
    tts_status = state.speech.runtime.tts_alias_availability()
    tts_response = client.post(
        "/tasks/execute",
        json={
            "tasks": ["TEXT_TO_SPEECH"],
            "context": {"text": "Task graph MMS-TTS routing.", "language": "en"},
        },
    )
    assert tts_response.status_code == 200
    tts_result = next(
        item for item in tts_response.json()["report"]["results"]
        if item["task_id"] == "TEXT_TO_SPEECH"
    )
    if tts_status["available"]:
        assert tts_result["status"] == "SUCCESS"
        assert tts_result["model_id"] == "mms-tts-eng"
        assert tts_result["data"]["requested_model_id"] == "mms-tts"
        assert tts_result["execution_metadata"]["real_inference"] is True
        assert state.speech.runtime.info()["loaded_model"] is None
    else:
        assert tts_result["status"] == "FAILED"
    if asr["available"]:
        assert result["status"] == "SUCCESS"
        assert result["model_id"] == "whisper-small"
        assert result["execution_metadata"]["real_inference"] is True
        assert not any("RESOURCE_INSUFFICIENT_RAM" in error for error in result["errors"])
    else:
        assert result["status"] == "FAILED"
        assert result["execution_metadata"]["real_inference"] is False
        assert result["errors"][0].startswith(expected_asr_error_code(asr["reason"]))

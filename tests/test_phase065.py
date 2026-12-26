from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.modules.m08_summarization.service import SummarizationService
from pdf_nlp_assistant.modules.m09_translation.service import TranslationService
from pdf_nlp_assistant.runtime.local_weights import has_transformer_weights


class EchoRuntime:
    def __init__(self):
        self.calls = []
        self.unload_calls = 0

    def generate_batch(self, model_id, texts, **kwargs):
        self.calls.append((model_id, list(texts), kwargs))
        return [f"traduit: {text}" for text in texts]

    def unload(self):
        self.unload_calls += 1

    def availability(self, model_id):
        available = model_id == "nllb-600m"
        return {
            "model_id": model_id,
            "available": available,
            "reason": None if available else "MODEL_UNAVAILABLE",
            "weights_present": available,
            "license": {"allowed": True},
        }


@pytest.fixture
def client():
    root = Path(__file__).resolve().parents[1]
    return TestClient(create_app(AppSettings(project_root=root)))


def test_extractive_summarization_arabic_french_english_and_short_text(client):
    samples = {
        "ar": "أعلنت الحكومة اليوم خطة جديدة للتعليم. وتشمل الخطة تحديث المدارس وتدريب المعلمين. كما ستخصص الوزارة ميزانية إضافية للمناطق الريفية. وتهدف الخطة إلى تحسين فرص الطلاب.",
        "fr": "Le gouvernement a annoncé un nouveau plan pour les écoles. Le programme prévoit la rénovation des bâtiments et la formation des enseignants. Un budget supplémentaire sera consacré aux zones rurales. L'objectif est d'améliorer les résultats des élèves.",
        "en": "The government announced a new education plan today. The program includes school repairs and teacher training. Additional funding will support rural areas. The goal is to improve student outcomes.",
    }
    for language, text in samples.items():
        result = client.post("/api/summarization/text", json={"text": text, "language": language, "length": "short"})
        assert result.status_code == 200
        body = result.json()
        assert body["status"] == "SUCCESS"
        assert body["data"]["method"] == "extractive_tfidf_sentence_ranking"
        assert body["data"]["language"] == language
        assert body["data"]["summary"]
    short = "La réunion commence à neuf heures."
    result = client.post("/api/summarization/text", json={"text": short, "language": "fr"}).json()
    assert result["data"]["summary"] == short


def test_m2m100_translation_passes_tokenizer_iso_language_codes():
    runtime = EchoRuntime()
    runtime.availability = lambda model_id: {
        "model_id": model_id,
        "available": True,
        "reason": None,
    }
    detector = type(
        "Detector",
        (),
        {"detect": lambda self, text, language_hint=None: {"language": language_hint}},
    )()
    service = TranslationService(language_detector=detector, runtime=runtime)

    result = service.translate(
        "أعلنت الحكومة عن خطة جديدة.",
        source_language="ar",
        target_language="fr",
        model_id="m2m100-418m",
    )

    assert result["model_id"] == "m2m100-418m"
    assert runtime.calls[0][2]["source_lang_code"] == "ar"
    assert runtime.calls[0][2]["target_lang_code"] == "fr"
    assert runtime.unload_calls == 1


def test_mt5_summarization_uses_checkpoint_input_format():
    runtime = EchoRuntime()
    runtime.availability = lambda model_id: {
        "model_id": model_id,
        "available": True,
        "reason": None,
    }
    detector = type(
        "Detector",
        (),
        {"detect": lambda self, text, language_hint=None: {"language": "fr"}},
    )()
    service = SummarizationService(language_detector=detector, runtime=runtime)

    result = service.summarize(
        "Le gouvernement presente un plan. Le plan finance les transports.",
        language="fr",
        method="abstractive",
        abstractive_model_id="mT5_multilingual_XLSum",
    )

    assert result["method"] == "abstractive:mT5_multilingual_XLSum"
    assert "prefix" not in runtime.calls[0][2]
    assert runtime.calls[0][2]["max_input_tokens"] == 512
    assert runtime.unload_calls == 1


def test_translation_unloads_seq2seq_runtime_after_inference_failure():
    runtime = EchoRuntime()
    runtime.availability = lambda model_id: {
        "model_id": model_id,
        "available": True,
        "reason": None,
    }

    def fail_generation(*args, **kwargs):
        raise RuntimeError("controlled inference failure")

    runtime.generate_batch = fail_generation
    detector = type(
        "Detector",
        (),
        {"detect": lambda self, text, language_hint=None: {"language": language_hint}},
    )()
    service = TranslationService(language_detector=detector, runtime=runtime)

    with pytest.raises(RuntimeError, match="controlled inference failure"):
        service.translate(
            "La ville annonce un nouveau plan.",
            source_language="fr",
            target_language="en",
            model_id="m2m100-418m",
        )

    assert runtime.unload_calls == 1


def test_summary_page_refs_chunking_limits_and_empty(client):
    client.app.state.pdfnlp.summarization.chunk_sentences = 4
    text = "--- Page 1 ---\n" + "\n".join(f"La page présente le thème numéro {i} et ses principales conséquences." for i in range(1, 14)) + "\n--- Page 2 ---\n" + "Un résultat complémentaire est observé sur le terrain."
    result = client.post("/api/summarization/text", json={"text": text, "language": "fr", "max_sentences": 4}).json()["data"]
    assert result["chunk_count"] >= 2
    assert len(result["source_sentence_refs"]) <= 4
    assert {ref["page_number"] for ref in result["source_sentence_refs"]} <= {1, 2}
    empty = client.post("/api/summarization/text", json={"text": "  ", "language": "en"}).json()["data"]
    assert empty["summary"] == "" and "EMPTY_TEXT" in empty["warnings"]
    too_long = "x" * (client.app.state.pdfnlp.settings.generation.max_summarization_chars + 1)
    assert client.post("/api/summarization/text", json={"text": too_long}).status_code == 422


def test_abstractive_summarizer_model_availability_and_model_info(client):
    info = client.get("/api/summarization/models").json()
    assert info["french_quality_validated"] is False
    response = client.post("/api/summarization/text", json={"text": "The local model is not installed.", "language": "en", "method": "abstractive"})
    model = info["abstractive_model"]
    assert response.status_code == (200 if model["available"] else 503)
    if model["available"]:
        assert model["weights_present"] and model["tokenizer_present"]
        assert response.json()["data"]["method"] == "abstractive:bart-large-cnn"
        repeated = client.post(
            "/api/summarization/text",
            json={
                "text": "The city council approved a plan for housing. The plan includes new construction.",
                "language": "en",
                "method": "abstractive",
            },
        )
        assert repeated.status_code == 200
    else:
        assert "MODEL_UNAVAILABLE" in response.json()["errors"][0]


def test_translation_language_codes_directions_paragraphs_batch_and_rtl():
    from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
    runtime = EchoRuntime()
    service = TranslationService(language_detector=LanguageDetector(), runtime=runtime, chunk_chars=35, batch_size=2)
    assert set(service.DIRECTIONS) == {("ar", "fr"), ("fr", "ar"), ("ar", "en"), ("en", "ar"), ("fr", "en"), ("en", "fr")}
    assert service.translate("Bonjour le monde.", source_language="fr", target_language="ar")["rtl"] is True
    text = "Paragraph one is long and has several useful words for a test.\n\nParagraph two has more useful words to translate."
    output = service.translate(text, source_language="en", target_language="fr", batch_size=2)
    assert output["chunk_count"] > 1
    assert "\n\n" in output["translation"]
    assert any(call[2]["source_lang_code"] == "eng_Latn" and call[2]["target_lang_code"] == "fra_Latn" for call in runtime.calls)


def test_translation_validation_and_long_text_chunk_limit():
    from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
    service = TranslationService(language_detector=LanguageDetector(), runtime=EchoRuntime(), chunk_chars=10, max_chunks=1)
    with pytest.raises(ValueError, match="different"):
        service.translate("same language", source_language="en", target_language="en")
    with pytest.raises(ValueError, match="unsupported"):
        service.translate("bonjour", source_language="fr", target_language="de")
    with pytest.raises(ValueError, match="must not be empty"):
        service.translate("", source_language="ar", target_language="fr")
    with pytest.raises(ValueError, match="limit"):
        service.translate("One long sentence has many words to split into separate chunks.", source_language="en", target_language="fr")


def test_seq2seq_weights_require_actual_local_model_files(tmp_path):
    model_dir = tmp_path / "m2m100-418m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "sentencepiece.bpe.model").write_bytes(b"tokenizer")
    assert has_transformer_weights(model_dir) is False
    (model_dir / "model.safetensors").write_bytes(b"weights")
    assert has_transformer_weights(model_dir) is True


def test_translation_api_reports_real_model_availability(client):
    info = client.get("/api/translation/models").json()
    assert info["darija_supported"] is False
    response = client.post("/api/translation/text", json={"text": "A sufficiently clear English sentence.", "source_language": "en", "target_language": "fr"})
    model = info["primary_model"]
    assert response.status_code == (200 if model["available"] else 503)
    if model["available"]:
        assert model["weights_present"] and model["tokenizer_present"]
        assert response.json()["execution_metadata"]["real_inference"] is True
        assert response.json()["data"]["translation"]
        second = client.post(
            "/api/translation/text",
            json={
                "text": "Le gouvernement a annonce un nouveau plan.",
                "source_language": "fr",
                "target_language": "ar",
            },
        )
        assert second.status_code == 200
        assert second.json()["execution_metadata"]["real_inference"] is True
    else:
        assert response.json()["status"] == "FAILED"
        assert "MODEL_UNAVAILABLE" in response.json()["errors"][0]
    assert client.post("/api/translation/text", json={"text": "bonjour", "source_language": "fr", "target_language": "de"}).status_code == 422


def test_seq2seq_uses_tokenizer_language_id_when_code_map_is_absent(monkeypatch):
    torch = pytest.importorskip("torch")
    from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime

    class Tokenizer:
        unk_token_id = 3

        def __init__(self):
            self.language_code = None

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.ones((len(texts), 2), dtype=torch.long)}

        def convert_tokens_to_ids(self, token):
            self.language_code = token
            return 256057

        def decode(self, row, **kwargs):
            return "traduction"

    class Model:
        def __init__(self):
            self.kwargs = None

        def generate(self, **kwargs):
            self.kwargs = kwargs
            return torch.ones((1, 2), dtype=torch.long)

    runtime = object.__new__(LocalSeq2SeqRuntime)
    tokenizer, model = Tokenizer(), Model()
    monkeypatch.setattr(runtime, "load", lambda model_id: (tokenizer, model))

    result = runtime.generate_batch(
        "nllb-600m",
        ["A sentence."],
        max_input_tokens=20,
        max_new_tokens=20,
        target_lang_code="fra_Latn",
    )

    assert result == ["traduction"]
    assert tokenizer.language_code == "fra_Latn"
    assert model.kwargs["forced_bos_token_id"] == 256057


def test_document_summary_api_and_dag_contract(client, monkeypatch):
    state = client.app.state.pdfnlp
    monkeypatch.setattr(state.pipeline, "extracted_text", lambda document_id: "--- Page 9 ---\nThe document covers several facts. Further details describe the results.")
    result = client.post("/api/summarization/document/doc-123", json={"language": "en"})
    assert result.status_code == 200
    assert result.json()["input_reference"] == {"document_id": "doc-123"}
    assert result.json()["data"]["source_sentence_refs"][0]["page_number"] == 9
    assert "SUMMARIZATION" in state.orchestrator.executors
    from pdf_nlp_assistant.orchestration.orchestrator import make_success_executor
    plan = state.orchestrator.plan(["SUMMARIZATION"])
    for task in plan.order:
        if task != "SUMMARIZATION":
            state.orchestrator.executors[task] = make_success_executor("test-dag")
    report = state.orchestrator.execute(plan, context={"text": "The report describes three major changes. It explains the plan and the next steps."})
    assert report.result_for("SUMMARIZATION").status.value == "SUCCESS"

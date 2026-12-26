import numpy as np
import pytest

from fastapi.testclient import TestClient

from pdf_nlp_assistant.api.app import create_app
from pdf_nlp_assistant.modules.m06_classification.classifier import ClassificationService
from pdf_nlp_assistant.modules.m07_embeddings import service as embedding_module
from pdf_nlp_assistant.modules.m07_embeddings.service import EmbeddingService


def test_dense_search_reports_the_model_that_generated_embeddings(tmp_path, monkeypatch):
    service = EmbeddingService(tmp_path)
    service.index([{"id": "a", "text": "first document"}])

    class FakeDenseModel:
        def encode(self, texts, **kwargs):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    service._dense_model = FakeDenseModel()
    service._dense_loaded_model_id = "minilm-multilingual"

    result = service.dense_search("first")

    assert result["model_id"] == embedding_module._DENSE_MODEL_NAME
    assert result["dimensions"] == 384
    assert result["results"][0]["id"] == "a"


def test_selected_e5_uses_local_assets_and_retrieval_prefixes(tmp_path, monkeypatch):
    model_path = tmp_path / "weights" / "phase2" / "e5-large"
    model_path.mkdir(parents=True)
    for filename in ("config.json", "model.safetensors", "tokenizer.json"):
        (model_path / filename).write_text("{}", encoding="utf-8")
    encoded_batches = []

    class FakeSentenceTransformer:
        def __init__(self, path, **kwargs):
            assert path == str(model_path)
            assert kwargs["local_files_only"] is True
            assert kwargs["device"] == "cpu"

        def eval(self):
            return self

        def encode(self, texts, **kwargs):
            encoded_batches.append(texts)
            vectors = np.ones((len(texts), 1024), dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", FakeSentenceTransformer
    )
    service = EmbeddingService(
        tmp_path / "unused-cache",
        weights_dir=tmp_path / "weights",
    )
    service.documents = [{"id": "doc", "text": "source passage"}]
    result = service.dense_search("search terms", model_id="e5-large")

    assert result["model_id"] == "e5-large"
    assert result["dimensions"] == 1024
    assert encoded_batches == [["query: search terms"], ["passage: source passage"]]
    assert service._dense_model is None
    assert service._dense_loaded_model_id is None


def test_dense_embedding_model_unloads_after_inference_error(tmp_path, monkeypatch):
    model_path = tmp_path / "weights" / "phase2" / "bge-m3"
    model_path.mkdir(parents=True)
    for filename in ("config.json", "model.safetensors", "tokenizer.json"):
        (model_path / filename).write_text("{}", encoding="utf-8")

    class FailingSentenceTransformer:
        def __init__(self, path, **kwargs):
            assert path == str(model_path)

        def eval(self):
            return self

        def encode(self, texts, **kwargs):
            raise RuntimeError("controlled encoding failure")

    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", FailingSentenceTransformer
    )
    service = EmbeddingService(
        tmp_path / "unused-cache",
        weights_dir=tmp_path / "weights",
    )

    with pytest.raises(RuntimeError, match="controlled encoding failure"):
        service.similarity("left", "right", method="dense", model_id="bge-m3")

    assert service._dense_model is None
    assert service._dense_loaded_model_id is None


def test_sparse_embedding_similarity_index_search_and_reload(tmp_path):
    service = EmbeddingService(tmp_path / "cache")
    assert service.similarity("chat noir", "chat noir")['similarity'] == pytest.approx(1.0)
    service.index([{"id": "a", "text": "chat noir dort"}, {"id": "b", "text": "football gagne match"}])
    assert service.search("chat noir", 1)["results"][0]["id"] == "a"
    reloaded = EmbeddingService(tmp_path / "cache")
    assert reloaded.search("football", 2)["results"][0]["id"] == "b"
    assert "sparse" in reloaded.embed(["chat noir"], method="sparse")["representation"]
    assert reloaded.embed(["chat noir"])["dimensions"] > 0


def test_embedding_resource_limits_and_empty_index(tmp_path):
    service = EmbeddingService(tmp_path)
    assert service.search("query")["results"] == []
    assert service.dense_search("query")["results"] == []
    assert service.dense_search("query")["warning"] == "index is empty"
    assert service.similarity("same text", "same text")["similarity"] == pytest.approx(1.0)
    for left, right in (("", "text"), ("text", "  ")):
        try:
            service.similarity(left, right)
        except ValueError:
            pass
        else:
            assert False, "empty text accepted for similarity"
    for bad in ([], [""]):
        try:
            service.embed(bad)
        except ValueError:
            pass
        else:
            assert False, "invalid embedding batch accepted"


def test_classification_actual_arabic_topic_training_persistence_and_prediction(tmp_path):
    from pathlib import Path
    service = ClassificationService(Path(__file__).resolve().parents[1])
    service.model_dir = tmp_path / "models"
    info = service.train("topic", "linear_svm")
    assert info["evaluation"]["test_rows"] > 0
    assert 0 <= info["evaluation"]["f1_macro"] <= 1
    prediction = service.predict("أخبار الحكومة والانتخابات والسياسة في البلاد", "topic", language="ar")
    assert prediction["predicted_label"]
    assert prediction["representation"] == "sparse TF-IDF"
    reloaded = ClassificationService(Path(__file__).resolve().parents[1])
    reloaded.model_dir = service.model_dir
    assert reloaded.predict("خبر عاجل عن البرلمان", "topic", language="ar")["predicted_label"]


def test_classification_validation_and_arabic_only_topics(tmp_path):
    service = ClassificationService(tmp_path)
    for text, lang in (("", "ar"), ("actualité française", "fr")):
        try:
            service.predict(text, "topic", language=lang)
        except ValueError:
            pass
        else:
            assert False, "invalid topic request accepted"


def test_phase064_api_similarity_info_and_invalid_input(tmp_path):
    from pdf_nlp_assistant.core.settings import AppSettings
    settings = AppSettings(project_root=tmp_path)
    (tmp_path / "configs").mkdir()
    # Use project configs for registry and graph while isolating model/index writes.
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    settings = AppSettings(project_root=root)
    client = TestClient(create_app(settings))
    assert client.get("/api/embeddings/models").status_code == 200
    response = client.post("/api/embeddings/similarity", json={"left": "hello", "right": "hello"})
    assert response.status_code == 200 and response.json()["similarity"] == 1.0
    assert client.post("/api/embeddings/search", json={"query": "hello", "top_k": 0}).status_code == 422
    assert client.get("/api/classification/models").json()["dense_xlm_roberta"]["available"] is False
    assert client.post("/api/classification/predict", json={"text": "", "task": "topic"}).status_code == 422
    classified = client.post("/api/classification/predict", json={"text": "The report describes government policy and public services.", "task": "document_type", "language": "en"})
    assert classified.status_code == 200 and classified.json()["predicted_label"]


def test_dag_has_phase064_executors(tmp_path):
    from pathlib import Path
    from pdf_nlp_assistant.core.settings import AppSettings
    state = create_app(AppSettings(project_root=Path(__file__).resolve().parents[1])).state.pdfnlp
    for task in ("CLASSIFICATION", "EMBEDDINGS", "SEMANTIC_SEARCH"):
        assert task in state.orchestrator.executors

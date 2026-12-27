# -*- coding: utf-8 -*-
"""M06 NER tests: rules, HMM, production status and academic demos."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf_nlp_assistant.modules.m06_ner import NerPipeline
from pdf_nlp_assistant.modules.m06_ner.ner import _canonical_transformer_label
from pdf_nlp_assistant.modules.m06_ner.datasets import (
    dataset_usage_report,
    french_ner_status,
    load_admin_set,
    load_aner_corp,
    openner_status,
)
from pdf_nlp_assistant.modules.m06_ner.rules import ENTITY_LABELS


@pytest.fixture(scope="module")
def pipeline(settings):
    return NerPipeline(settings)


SAMPLES = {
    "fr": "Le président Emmanuel Macron a rencontré l'ONU à Paris le 12 mai 2024 pour 1,5 milliard d'euros (30 %).",
    "en": "Apple Inc. was founded in the United States in 1976. Joe Biden visited New York on January 5, 2024 at 10:30 AM.",
    "ar": "زار الرئيس الفرنسي مدينة باريس في 12 مايو 2024. وقعت شركة أبل اتفاقا مع وزارة الخارجية في الرباط.",
}


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_rule_entities_have_exact_offsets(pipeline, language):
    text = SAMPLES[language]
    result = pipeline.analyze(text, language=language, engine="rules")
    assert result["module"] == "M06"
    assert result["engine"] == "rules"
    assert result["model"] == "rule_regex_gazetteer_v1"
    assert result["entities"]
    assert result["confidence_available"] is False
    for entity in result["entities"]:
        assert entity["label"] in ENTITY_LABELS
        assert text[entity["start"] : entity["end"]] == entity["text"]
        assert entity["confidence"] is None
        assert entity["model"] == "rule_regex_gazetteer_v1"
        assert entity["language"] == language


def test_french_entities_cover_expected_types(pipeline):
    result = pipeline.analyze(SAMPLES["fr"], language="fr", engine="production")
    labels = {entity["label"] for entity in result["entities"]}
    assert {"PERSON", "ORGANIZATION", "LOCATION"} <= labels
    assert result["model"] == "Davlan/xlm-roberta-base-ner-hrl"
    for entity in result["entities"]:
        assert SAMPLES["fr"][entity["start"] : entity["end"]] == entity["text"]
        assert any(character.isalnum() for character in entity["text"])


def test_production_status_is_explicit(pipeline):
    production = pipeline.production_status()
    assert production["candidates"]
    ready_candidates = [c for c in production["candidates"] if c["status"] == "ready"]
    dslim_candidate = next(c for c in production["candidates"] if c["model_id"] == "dslim/bert-base-NER")
    assert dslim_candidate["license_allowed"] is True
    if dslim_candidate["weights_present"]:
        assert dslim_candidate["status"] == "ready"
        assert Path(dslim_candidate["weights_path"]).is_dir()
    else:
        assert dslim_candidate["status"] == "weights_missing"
    assert production["available"] is bool(ready_candidates)
    if ready_candidates:
        assert production["ready_model"] in {
            "dslim/bert-base-NER",
            "Davlan/xlm-roberta-base-ner-hrl",
        }
    statuses = {c["model_id"]: c["status"] for c in production["candidates"]}
    assert statuses["xlm-roberta-base"] == "task_checkpoint_missing"
    for model_id in ("camelbert-msa", "camembert-base"):
        assert statuses[model_id] in {"weights_missing", "ready"}


def test_auto_uses_production_when_available(pipeline):
    result = pipeline.analyze("Paris and the United Nations.", language="en", engine="auto")
    production_model = pipeline._production_model_for_language(
        pipeline.production_status(), "en"
    )
    assert result["engine"] == ("production" if production_model else "rules")
    if production_model:
        assert result["model"] == production_model
        assert result["model_trained"] is True
        for entity in result["entities"]:
            assert "Paris and the United Nations."[
                entity["start"] : entity["end"]
            ] == entity["text"]
    else:
        assert any(
            "PRODUCTION_NER_UNAVAILABLE" in warning for warning in result["warnings"]
        )


def test_production_model_routing_respects_verified_language_scope():
    candidates = [
        {
            "model_id": "dslim/bert-base-NER",
            "status": "ready",
            "supported_languages": ["en"],
        },
        {
            "model_id": "Davlan/xlm-roberta-base-ner-hrl",
            "status": "ready",
            "supported_languages": ["ar", "fr", "en"],
        },
    ]
    production = {"candidates": candidates}

    assert NerPipeline._production_model_for_language(production, "en") == "dslim/bert-base-NER"
    assert NerPipeline._production_model_for_language(production, "fr") == "Davlan/xlm-roberta-base-ner-hrl"
    assert NerPipeline._production_model_for_language(production, "ar") == "Davlan/xlm-roberta-base-ner-hrl"


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("PER", "PERSON"),
        ("ORG", "ORGANIZATION"),
        ("LOC", "LOCATION"),
        ("PERSON", "PERSON"),
        ("ORGANIZATION", "ORGANIZATION"),
        ("LOCATION", "LOCATION"),
    ],
)
def test_transformer_entity_labels_are_canonical(raw, canonical):
    assert _canonical_transformer_label(raw) == canonical


def test_hmm_engine_is_really_trained(pipeline):
    result = pipeline.analyze(
        "Le président Emmanuel Macron visite Paris.", language="fr", engine="hmm"
    )
    assert result["engine"] == "hmm"
    assert result["model"] == "hmm_first_order_viterbi_upos" or result["model"] == "hmm_first_order_viterbi"
    assert result["model_trained"] is True
    assert result["hmm"]["trained_sequences"] > 0
    for entity in result["entities"]:
        assert entity["confidence"] is None


def test_hmm_evaluation_documents_split(pipeline):
    evaluation = pipeline.hmm_evaluation()
    for language in ("fr", "ar"):
        result = evaluation["results"][language]
        assert result["available"] is True
        assert result["metrics"]["split"]
        assert result["metrics"]["metric_scope"] == "in_domain_holdout"
        assert "micro" in result["metrics"]
    assert evaluation["datasets"]["policy"].startswith("No dataset is downloaded")


def test_academic_demos_are_separated(pipeline):
    result = pipeline.analyze(
        "Emmanuel Macron and the United Nations met in Paris.",
        language="en",
        include_academic=True,
    )
    academic = result["academic"]
    assert academic["rule_based"]["status"] == "IMPLEMENTED_AND_TESTED"
    assert academic["spacy_matcher"]["demo"]["available"] is True
    assert academic["spacy_phrase_matcher"]["demo"]["available"] is True
    assert academic["spacy_dependency_matcher"]["available"] is False
    assert academic["crf"]["available"] is False
    assert academic["bilstm_crf"]["available"] is False
    assert academic["transformer"]["available"] is False


def test_empty_text_is_safe(pipeline):
    result = pipeline.analyze("", language="fr")
    assert result["entities"] == []
    assert any("EMPTY_TEXT" in warning for warning in result["warnings"])
    assert result["statistics"]["entity_count"] == 0


def test_unknown_engine_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.analyze("Paris", engine="magic")


def test_dataset_status_is_honest():
    admin = load_admin_set("DATASETS/NER", split="train", limit=3)
    assert len(admin) == 3
    assert admin[0]["tokens"] and admin[0]["tags"]

    arabic = load_aner_corp("DATASETS/NER", limit_sentences=3)
    assert len(arabic) == 3
    assert arabic[0]["tokens"]

    french = french_ner_status("DATASETS/NER")
    assert french["available"] is True
    assert french["usable_for_supervised_eval"] is False

    openner = openner_status("DATASETS/NER")
    assert openner["available"] is True
    assert openner["usage"] == "external_benchmark_only_after_leakage_handling"

    report = dataset_usage_report("DATASETS/NER")
    assert set(report["datasets"]) == {
        "AdminSet-NER",
        "ANERCorp",
        "FrenchNER 4 Entities",
        "OpenNER 1.0",
    }

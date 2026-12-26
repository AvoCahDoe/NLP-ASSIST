# -*- coding: utf-8 -*-
"""M07 POS tests: real HMM, honest Stanza status, UD evaluation."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.modules.m07_pos import PosTagger
from pdf_nlp_assistant.modules.m07_pos.hmm import UPOS_LABELS


@pytest.fixture(scope="module")
def tagger(settings):
    return PosTagger(settings)


SAMPLES = {
    "fr": "Le président Emmanuel Macron visite Paris le 12 mai 2024.",
    "en": "The president visited New York on January 5, 2024.",
    "ar": "زار الرئيس الفرنسي مدينة باريس في 12 مايو 2024.",
}


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_hmm_tags_with_offsets(tagger, language):
    text = SAMPLES[language]
    result = tagger.analyze(text, language=language, engine="hmm")
    assert result["module"] == "M07"
    assert result["engine"] == "hmm"
    assert result["model_trained"] is True
    assert result["upos_available"] is True
    assert result["xpos_available"] is False
    assert result["feats_available"] is False
    assert result["tokens"]
    for token in result["tokens"]:
        assert token["upos"] in UPOS_LABELS or token["upos"] in {"NUM", "PUNCT", "SYM", "X"}
        assert text[token["start"] : token["end"]] == token["text"]
        assert token["xpos"] is None
        assert token["feats"] is None
        assert token["confidence"] is None
        assert token["lemma_source"] in {"wordnet", "rule_based_fallback", "none"}


def test_stanza_is_available(tagger):
    capabilities = tagger.capabilities()
    stanza = capabilities["engines"]["stanza"]
    assert stanza["available"] is True
    assert stanza["reason"] is None
    assert stanza["version"] == "1.15.1"
    assert stanza["ready_languages"] == ["ar", "fr", "en"]
    assert capabilities["engines"]["hmm"]["available"] is True
    assert capabilities["annotations_policy"]


def test_stanza_engine_uses_stanza(tagger):
    result = tagger.analyze("Le president visite Paris.", language="fr", engine="stanza")
    assert result["engine"] == "stanza"
    assert result["upos_available"] is True


def test_rule_fallback_for_unknown_language(tagger):
    result = tagger.analyze("Le président visite Paris.", language=None, engine="rules")
    assert result["engine"] == "rules"
    assert result["model"] == "heuristic_rules_v1"
    assert result["tokens"]


def test_evaluation_documents_split_and_metrics(tagger):
    evaluation = tagger.evaluate()
    for language in ("ar", "fr", "en"):
        result = evaluation["results"][language]
        assert result["available"] is True
        assert result["trained_sentences"] > 0
        assert result["metrics"]["split"]
        assert result["metrics"]["metric_scope"] == "in_domain_holdout"
        accuracy = result["metrics"]["accuracy"]
        assert 0.0 <= accuracy <= 1.0
        assert "per_label" in result["metrics"]


def test_include_eval_attaches_metrics(tagger):
    result = tagger.analyze("Le président visite Paris.", language="fr", include_eval=True)
    assert result["evaluation"] is not None
    assert result["evaluation"]["metrics"]["metric_scope"] == "in_domain_holdout"


def test_empty_text_safe(tagger):
    result = tagger.analyze("", language="fr")
    assert result["tokens"] == []
    assert any("EMPTY_TEXT" in warning for warning in result["warnings"])


def test_unknown_engine_rejected(tagger):
    with pytest.raises(ValueError):
        tagger.analyze("Paris", language="fr", engine="magic")

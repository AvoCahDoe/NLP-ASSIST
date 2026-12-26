# -*- coding: utf-8 -*-
"""M08 dependency/constituency tests: valid heuristic trees, honest refusals."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.modules.m08_parsing import (
    ConstituencyParser,
    DependencyParser,
    render_tree,
    validate_tree,
)


@pytest.fixture(scope="module")
def parser(settings):
    return DependencyParser(settings)


SAMPLES = {
    "fr": "Le président Emmanuel Macron visite Paris le 12 mai 2024.",
    "en": "The president visited New York on January 5, 2024.",
    "ar": "زار الرئيس الفرنسي مدينة باريس في 12 مايو 2024.",
}


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_heuristic_tree_is_structurally_valid(parser, language):
    text = SAMPLES[language]
    result = parser.analyze(text, language=language)
    assert result["module"] == "M08"
    assert result["engine"] == "stanza_depparse"
    assert result["model_trained"] is True
    # UAS/LAS are not computed by stanza; they are None by design
    assert result["uas"] is None
    assert result["las"] is None
    validation = result["validation"]
    assert validation["valid"] is True
    assert validation["single_root"] is True
    assert validation["acyclic"] is True
    assert validation["all_reachable"] is True
    for token in result["tokens"]:
        if token["start"] is not None:
            assert text[token["start"] : token["end"]] == token["text"]
    assert result["tree"].startswith("ROOT")
    assert "root" in result["bracket"]


def test_render_and_validate_helpers():
    tokens = [
        {"id": 1, "text": "A", "upos": "NOUN", "head": 0, "deprel": "root"},
        {"id": 2, "text": "B", "upos": "DET", "head": 1, "deprel": "det"},
    ]
    assert validate_tree(tokens)["valid"] is True
    assert "A [root]" in render_tree(tokens)
    bad = [
        {"id": 1, "text": "A", "upos": "NOUN", "head": 2, "deprel": "x"},
        {"id": 2, "text": "B", "upos": "NOUN", "head": 1, "deprel": "y"},
    ]
    assert validate_tree(bad)["valid"] is False


def test_stanza_available_and_heuristic_capabilities(parser):
    capabilities = parser.capabilities()
    assert capabilities["engines"]["stanza_depparse"]["available"] is True
    heuristic = capabilities["engines"]["academic_heuristic"]
    assert heuristic["trained"] is False
    assert heuristic["uas"] is None and heuristic["las"] is None


def test_reuses_supplied_pos_tokens(parser):
    first = parser.tagger.analyze("Le président visite Paris.", language="fr")
    result = parser.analyze("Le président visite Paris.", language="fr", tokens=first["tokens"])
    assert result["validation"]["valid"] is True


def test_empty_text_safe(parser):
    result = parser.analyze("", language="fr")
    assert result["tokens"] == []
    assert any("EMPTY_TEXT" in warning for warning in result["warnings"])


def test_constituency_real_english_and_explicit_arabic_french_refusal(settings):
    constituency = ConstituencyParser(weights_dir=settings.linguistic.constituency_weights_dir)
    english = constituency.analyze("The president visits Paris.", language="en")
    assert english["available"] is True
    assert english["tree"]
    assert english["model_trained"] is False
    assert english["warnings"] == []
    for language in ("fr", "ar"):
        result = constituency.analyze("The president visits Paris.", language=language)
        assert result["available"] is False
        assert result["tree"] is None
        assert result["model_trained"] is False
        assert "ar" in result["unsupported_languages"]
        assert "fr" in result["unsupported_languages"]
    assert any(
        "CONSTITUENCY_UNSUPPORTED_LANGUAGE" in warning
        for warning in constituency.analyze("Bonjour", language="fr")["warnings"]
    )


def test_unknown_engine_rejected(parser):
    with pytest.raises(ValueError):
        parser.analyze("Paris", language="fr", engine="magic")

# -*- coding: utf-8 -*-
"""M04 preprocessing tests: ar/fr/en/mixed, Unicode, offsets and limits."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.core.errors import TextTooLongError, UnsupportedLanguageError
from pdf_nlp_assistant.modules.m04_preprocessing import PreprocessOptions, TextPreprocessor


@pytest.fixture
def preprocessor(settings):
    return TextPreprocessor(settings)


SAMPLES = {
    "fr": "Le président Emmanuel Macron visite Paris le 12 mai 2024 à 10:30.",
    "en": "The president visited New York on January 5, 2024 at 10:30 AM.",
    "ar": "زار الرئيس الفرنسي مدينة باريس في 12 مايو 2024.",
    "mixed": "Le président a visité Paris. رئيس الوزراء يزور القاهرة.",
}


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_offsets_always_match_original(preprocessor, language):
    text = SAMPLES[language]
    result = preprocessor.run(text, language=language)
    assert result["module"] == "M04"
    assert result["original"] == text
    assert result["tokens"]
    for token in result["tokens"]:
        start, end = token["start"], token["end"]
        assert text[start:end] == token["text"]
        assert 0 <= start < end <= len(text)
    for sentence in result["sentences"]:
        assert text[sentence["start"] : sentence["end"]] == sentence["text"]


def test_layers_are_preserved(preprocessor):
    text = "  Le   PRÉSIDENT  visite  Paris.  "
    result = preprocessor.run(text, language="fr")
    assert result["original"] == text
    assert result["cleaned"] == "Le PRÉSIDENT visite Paris."
    assert result["normalized"] != result["cleaned"]
    assert "président" in result["normalized"]


def test_arabic_diacritics_and_tatweel(preprocessor):
    text = "الْكِتَابُ كـــتاب"
    result = preprocessor.run(text, language="ar")
    tokens = {token["text"]: token for token in result["tokens"]}
    assert "الْكِتَابُ" in tokens
    normalized = tokens["الْكِتَابُ"]["normalized"]
    assert "َ" not in normalized and "ِ" not in normalized
    tatweel = tokens["كـــتاب"]["normalized"]
    assert "ـ" not in tatweel
    # Original view is never mutated.
    assert text in result["original"]


def test_arabic_alef_and_ya_normalization(preprocessor):
    result = preprocessor.run("أحمد إبراهيم على", language="ar")
    normalized = [token["normalized"] for token in result["tokens"] if token["is_word"]]
    assert "احمد" in normalized
    assert "ابراهيم" in normalized
    assert "علي" in normalized


def test_arabic_indic_digits_normalized(preprocessor):
    result = preprocessor.run("عدد ١٢٣ و ٤٥٦", language="ar")
    assert "123" in result["normalized"]
    assert "456" in result["normalized"]
    assert result["statistics"]["number_count"] >= 2


def test_url_email_and_emoji_detection(preprocessor):
    text = "Contact: test@example.com ou https://example.com/a?x=1. Merci 😀"
    result = preprocessor.run(text, language="fr")
    assert result["statistics"]["url_count"] == 1
    assert result["statistics"]["email_count"] == 1
    assert result["statistics"]["emoji_count"] == 1
    assert result["urls"][0]["text"].startswith("https://example.com")
    assert result["emails"][0]["text"] == "test@example.com"


def test_punctuation_removal_option(preprocessor):
    result = preprocessor.run(
        "Bonjour, le monde !", language="fr", options=PreprocessOptions(remove_punctuation=True)
    )
    assert result["cleaned"] == "Bonjour le monde"
    assert all(not token["is_punct"] for token in result["tokens_filtered"])


def test_stopword_removal_is_opt_in(preprocessor):
    default = preprocessor.run("le président de la France", language="fr")
    filtered = preprocessor.run(
        "le président de la France",
        language="fr",
        options=PreprocessOptions(remove_stopwords=True),
    )
    assert default["statistics"]["stopword_count"] > 0
    assert len(filtered["tokens_filtered"]) < len(default["tokens_filtered"])
    assert all(not token["is_stopword"] for token in filtered["tokens_filtered"])


def test_sentence_splitting_protects_abbreviation_and_decimal(preprocessor):
    text = "Le Dr. Dupont est arrivé. Il a payé 3.14 euros."
    result = preprocessor.run(text, language="fr")
    assert result["statistics"]["sentence_count"] == 2
    assert "3.14" in text


def test_empty_and_short_text_warnings(preprocessor):
    empty = preprocessor.run("", language="auto")
    assert empty["language"] is None
    assert any("EMPTY_TEXT" in warning for warning in empty["warnings"])
    short = preprocessor.run("Bonjour", language="fr")
    assert any("SHORT_TEXT" in warning for warning in short["warnings"])


def test_unsupported_language_rejected(preprocessor):
    with pytest.raises(UnsupportedLanguageError):
        preprocessor.run("Guten Tag", language="de")


def test_text_too_long_rejected(preprocessor, settings):
    text = "a " * (settings.linguistic.max_text_chars // 2 + 10)
    with pytest.raises(TextTooLongError):
        preprocessor.run(text, language="en")


def test_stemming_and_lemmatization_provenance(preprocessor):
    english = preprocessor.run("The children are running", language="en")
    tokens = {token["text"].lower(): token for token in english["tokens"] if token["is_word"]}
    assert tokens["running"]["stems"]["snowball"] is not None
    assert tokens["running"]["stems"]["porter"] is not None
    assert tokens["children"]["lemma"] == "child"
    assert tokens["children"]["lemma_source"] in {"wordnet", "rule_based_fallback"}

    french = preprocessor.run("Les enfants sont arrivés", language="fr")
    fr_tokens = {token["text"].lower(): token for token in french["tokens"] if token["is_word"]}
    assert fr_tokens["arrivés"]["stems"]["snowball"] is not None
    assert fr_tokens["arrivés"]["stems"]["porter"] is None

    arabic = preprocessor.run("الكتاب الجديد", language="ar")
    ar_tokens = {token["text"]: token for token in arabic["tokens"] if token["is_word"]}
    assert any(token["stems"]["snowball"] for token in ar_tokens.values())


def test_mixed_language_normalizes_per_script(preprocessor):
    result = preprocessor.run(SAMPLES["mixed"], language="mixed")
    assert result["language"] == "mixed"
    assert any("MIXED_LANGUAGE" in warning for warning in result["warnings"])
    arabic_tokens = [token for token in result["tokens"] if token["kind"] == "arabic"]
    latin_tokens = [token for token in result["tokens"] if token["kind"] == "latin"]
    assert arabic_tokens and latin_tokens
    assert all(token["normalized"] for token in arabic_tokens + latin_tokens)

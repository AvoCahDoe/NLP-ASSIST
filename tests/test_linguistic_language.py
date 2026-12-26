# -*- coding: utf-8 -*-
"""M05 language detection tests."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.core.errors import TextTooLongError, UnsupportedLanguageError
from pdf_nlp_assistant.modules.m05_language import LanguageDetector


@pytest.fixture
def detector(settings):
    return LanguageDetector(settings)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Le président de la République française a visité Paris.", "fr"),
        ("The president of the United States visited Paris.", "en"),
        ("زار الرئيس الفرنسي مدينة باريس أمس.", "ar"),
    ],
)
def test_basic_detection(detector, text, expected):
    result = detector.detect(text)
    assert result["language"] == expected
    assert result["module"] == "M05"
    assert result["reliable"] is True


def test_confidence_is_not_fabricated(detector):
    result = detector.detect("Le président de la République française a visité Paris.")
    assert result["confidence"] is None
    assert result["confidence_available"] is False
    assert result["method"] == "script_stopword_heuristic_v1"
    assert result["library"] is None
    assert set(result["scores"]) >= {"ar", "fr", "en"}


def test_mixed_language_paragraphs(detector):
    text = (
        "Le président a visité Paris.\n\n"
        "رئيس الوزراء يزور القاهرة.\n\n"
        "The minister visited London."
    )
    result = detector.detect(text)
    assert result["language"] == "mixed"
    assert result["mixed"] is True
    assert result["segment_count"] == 3
    languages = {segment["language"] for segment in result["segments"]}
    assert {"fr", "ar", "en"} <= languages
    for segment in result["segments"]:
        assert text[segment["start"] : segment["end"]]


def test_short_and_empty_text(detector):
    short = detector.detect("Bonjour")
    assert short["reliable"] is False
    assert any("SHORT_TEXT" in warning for warning in short["warnings"])
    empty = detector.detect("")
    assert empty["language"] is None
    assert empty["segments"] == []
    assert any("EMPTY_TEXT" in warning for warning in empty["warnings"])


def test_unsupported_latin_language(detector):
    result = detector.detect("Der Präsident besucht die Stadt Berlin und spricht mit dem Minister.")
    assert result["unsupported"] is True or result["language"] not in {"fr", "en"}
    assert any("UNSUPPORTED_LANGUAGE" in warning for warning in result["warnings"])


def test_manual_hint_overrides_detection(detector):
    result = detector.detect("Le président visite Paris.", language_hint="en")
    assert result["language"] == "en"
    assert result["manual"] is True


def test_invalid_hint_rejected(detector):
    with pytest.raises(UnsupportedLanguageError):
        detector.detect("Bonjour", language_hint="de")


def test_darija_not_claimed_as_msa(detector):
    result = detector.detect("واش راك لباس خويا؟")
    assert result["language"] == "ar"
    assert any(
        warning.startswith("DARIJA_NOT_DISTINGUISHED_FROM_MSA")
        for warning in result["warnings"]
    )


def test_text_too_long_rejected(detector, settings):
    text = "a " * (settings.linguistic.max_text_chars // 2 + 10)
    with pytest.raises(TextTooLongError):
        detector.detect(text)

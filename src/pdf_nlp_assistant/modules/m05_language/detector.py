"""M05 - Arabic / French / English language detection.

The detector is deliberately transparent. It combines Unicode script evidence
with compact stopword and lexical-marker evidence. No language-identification
library is installed, so ``confidence`` is always ``None`` and
``confidence_available`` is false; the heuristic scores are reported separately
and are not presented as calibrated probabilities.
"""

from __future__ import annotations

import re
from typing import Any

from pdf_nlp_assistant.core.errors import TextTooLongError, UnsupportedLanguageError
from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m04_preprocessing.normalize import (
    ARABIC_LETTER_RE,
    count_arabic_letters,
    count_latin_letters,
)
from pdf_nlp_assistant.modules.m04_preprocessing.preprocessor import (
    ENGLISH_LEXICAL_MARKERS,
    FRENCH_LEXICAL_MARKERS,
)
from pdf_nlp_assistant.modules.m04_preprocessing.stopwords import stopwords_for
from pdf_nlp_assistant.modules.m04_preprocessing.tokenize import tokenize_words

SUPPORTED_LANGUAGES = ("ar", "fr", "en")

SPANISH_PORTUGUESE_GERMAN_MARKERS = {
    "el",
    "los",
    "las",
    "una",
    "unos",
    "unas",
    "del",
    "que",
    "por",
    "para",
    "con",
    "una",
    "ciudad",
    "presidente",
    "ayer",
    "hoy",
    "mañana",
    "también",
    "tambien",
    "pero",
    "como",
    "más",
    "mas",
    "muy",
    "está",
    "esta",
    "están",
    "estan",
    "fue",
    "são",
    "sao",
    "não",
    "nao",
    "uma",
    "dos",
    "das",
    "com",
    "para",
    "cidade",
    "presidente",
    "hoje",
    "ontem",
    "amanhã",
    "amanha",
    "der",
    "die",
    "das",
    "und",
    "ist",
    "nicht",
    "mit",
    "von",
    "für",
    "fur",
    "auch",
    "stadt",
    "präsident",
    "praesident",
    "heute",
    "gestern",
    "morgen",
}

LATIN_UNSUPPORTED_CHARS = set("ñ¿¡ßãõ")


def _word_list(text: str) -> list[str]:
    return [
        str(token["text"]).casefold()
        for token in tokenize_words(text, None)
        if token["is_word"]
    ]


def _ratio(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def _detect_segment(text: str, *, min_chars: int) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {
            "language": None,
            "mixed": False,
            "unsupported": False,
            "scores": {"ar": 0.0, "fr": 0.0, "en": 0.0, "unsupported": 0.0},
            "reliable": False,
            "script_ratios": {"arabic": 0.0, "latin": 0.0},
            "evidence": {
                "arabic_letters": 0,
                "latin_letters": 0,
                "word_count": 0,
                "arabic_word_count": 0,
                "latin_word_count": 0,
                "french_stopword_or_marker_hits": 0,
                "english_stopword_or_marker_hits": 0,
                "unsupported_marker_hits": 0,
                "unsupported_special_chars": 0,
            },
            "warnings": ["EMPTY_TEXT"],
        }

    arabic_letters = count_arabic_letters(stripped)
    latin_letters = count_latin_letters(stripped)
    total_letters = arabic_letters + latin_letters
    words = _word_list(stripped)
    latin_words = [word for word in words if re.search(r"[a-zà-ÿœæ]", word)]
    arabic_words = [word for word in words if ARABIC_LETTER_RE.search(word)]
    fr_hits = sum(1 for word in latin_words if word in stopwords_for("fr")) + sum(
        1 for word in latin_words if word in FRENCH_LEXICAL_MARKERS
    )
    en_hits = sum(1 for word in latin_words if word in stopwords_for("en")) + sum(
        1 for word in latin_words if word in ENGLISH_LEXICAL_MARKERS
    )
    unsupported_hits = sum(1 for word in latin_words if word in SPANISH_PORTUGUESE_GERMAN_MARKERS)
    special_chars = sum(1 for char in stripped if char in LATIN_UNSUPPORTED_CHARS)
    fr_ratio = _ratio(fr_hits, len(latin_words))
    en_ratio = _ratio(en_hits, len(latin_words))
    ar_ratio = _ratio(arabic_letters, total_letters)
    latin_ratio = _ratio(latin_letters, total_letters)

    scores = {
        "ar": round(ar_ratio, 4),
        "fr": round(fr_ratio * latin_ratio, 4),
        "en": round(en_ratio * latin_ratio, 4),
        "unsupported": round(
            min(1.0, (unsupported_hits + special_chars) / max(1, len(latin_words))), 4
        ),
    }

    warnings: list[str] = []
    mixed = ar_ratio >= 0.15 and latin_ratio >= 0.15
    unsupported = False

    if mixed:
        language = "mixed"
    elif ar_ratio >= 0.5:
        language = "ar"
    elif latin_letters > 0:
        if (
            len(latin_words) >= 2
            and max(fr_ratio, en_ratio) < 0.35
            and (
                (unsupported_hits >= 2 and unsupported_hits >= max(fr_hits, en_hits))
                or special_chars >= 1
            )
        ):
            language = "unsupported"
            unsupported = True
        elif fr_ratio > en_ratio:
            language = "fr"
        elif en_ratio > fr_ratio:
            language = "en"
        elif any(char in stripped for char in "àâäçéèêëîïôöùûüÿœæ"):
            language = "fr"
        else:
            language = "en"
    else:
        language = None

    reliable = len(stripped) >= min_chars and language is not None
    if mixed:
        reliable = ar_ratio >= 0.15 and latin_ratio >= 0.15 and len(stripped) >= min_chars
    if len(stripped) < min_chars:
        warnings.append("SHORT_TEXT_LOW_EVIDENCE: texte court, detection fragile.")
    if mixed:
        warnings.append("MIXED_LANGUAGE_DETECTED: plusieurs scripts sont presents.")
    if unsupported:
        warnings.append(
            "UNSUPPORTED_LANGUAGE: le texte latin ne correspond pas a fr/en; "
            "aucune langue supportee n'est revendiquee."
        )
    if language == "ar":
        warnings.append(
            "DARIJA_NOT_DISTINGUISHED_FROM_MSA: la darija marocaine n'est pas "
            "distinguee de l'arabe standard par cette methode."
        )

    return {
        "language": language,
        "mixed": mixed,
        "unsupported": unsupported,
        "scores": scores,
        "reliable": reliable,
        "script_ratios": {"arabic": round(ar_ratio, 4), "latin": round(latin_ratio, 4)},
        "evidence": {
            "arabic_letters": arabic_letters,
            "latin_letters": latin_letters,
            "word_count": len(words),
            "arabic_word_count": len(arabic_words),
            "latin_word_count": len(latin_words),
            "french_stopword_or_marker_hits": fr_hits,
            "english_stopword_or_marker_hits": en_hits,
            "unsupported_marker_hits": unsupported_hits,
            "unsupported_special_chars": special_chars,
        },
        "warnings": warnings,
    }


def _split_paragraphs(text: str, max_paragraphs: int) -> tuple[list[dict[str, Any]], str]:
    if not text.strip():
        return [], "paragraph"
    blank_line_matches = list(re.finditer(r"\n\s*\n", text))
    level = "paragraph"
    spans: list[tuple[int, int]] = []
    if blank_line_matches:
        start = 0
        for match in blank_line_matches:
            spans.append((start, match.start()))
            start = match.end()
        spans.append((start, len(text)))
    elif "\n" in text:
        level = "line"
        start = 0
        for match in re.finditer(r"\n", text):
            spans.append((start, match.start()))
            start = match.end()
        spans.append((start, len(text)))
    else:
        spans.append((0, len(text)))

    paragraphs: list[dict[str, Any]] = []
    for start, end in spans:
        segment = text[start:end]
        left = len(segment) - len(segment.lstrip())
        right = len(segment.rstrip())
        if right <= left:
            continue
        paragraphs.append(
            {
                "index": len(paragraphs),
                "start": start + left,
                "end": start + right,
                "text": text[start + left : start + right],
                "text_preview": text[start + left : start + right][:300],
                "char_count": right - left,
            }
        )
        if len(paragraphs) >= max_paragraphs:
            break
    return paragraphs, level


class LanguageDetector:
    """Transparent ar/fr/en detector with paragraph segments."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        limits: LinguisticSettings | None = None,
    ) -> None:
        self.settings = settings
        self.limits = limits or (settings.linguistic if settings is not None else LinguisticSettings())

    def detect(
        self,
        text: str | None,
        *,
        language_hint: str | None = None,
        paragraphs: bool = True,
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        if len(original) > self.limits.max_text_chars:
            raise TextTooLongError(
                f"Texte trop long pour la detection de langue: {len(original)} caracteres "
                f"(limite {self.limits.max_text_chars}).",
                details={
                    "char_count": len(original),
                    "max_text_chars": self.limits.max_text_chars,
                },
            )
        if language_hint not in (None, "auto", *SUPPORTED_LANGUAGES):
            raise UnsupportedLanguageError(
                f"Langue non supportee: {language_hint!r}. Langues disponibles: ar, fr, en.",
                details={
                    "language": language_hint,
                    "supported": list(SUPPORTED_LANGUAGES),
                },
            )

        segment = _detect_segment(
            original,
            min_chars=self.limits.min_language_chars,
        )
        warnings = list(segment["warnings"])
        language = segment["language"]
        manual = False
        if language_hint in SUPPORTED_LANGUAGES:
            language = language_hint
            manual = True
            segment["language"] = language
            warnings = [
                warning for warning in warnings if not warning.startswith("UNSUPPORTED_LANGUAGE")
            ]

        paragraphs_payload: list[dict[str, Any]] = []
        paragraph_level = "paragraph"
        if paragraphs and original.strip():
            raw_paragraphs, paragraph_level = _split_paragraphs(
                original, self.limits.max_paragraphs
            )
            for paragraph in raw_paragraphs:
                detected = _detect_segment(
                    str(paragraph["text"]), min_chars=self.limits.min_language_chars
                )
                paragraphs_payload.append(
                    {
                        "index": paragraph["index"],
                        "start": paragraph["start"],
                        "end": paragraph["end"],
                        "char_count": paragraph["char_count"],
                        "text_preview": paragraph["text_preview"],
                        "language": detected["language"],
                        "mixed": detected["mixed"],
                        "scores": detected["scores"],
                        "reliable": detected["reliable"],
                        "warnings": detected["warnings"],
                    }
                )
            if len(raw_paragraphs) >= self.limits.max_paragraphs:
                warnings.append(
                    "PARAGRAPH_LIMIT_REACHED: seuls les premiers paragraphes sont analyses."
                )

        languages = []
        if language == "mixed":
            for code in ("ar", "fr", "en"):
                score = float(segment["scores"].get(code, 0.0))
                if score > 0:
                    languages.append({"language": code, "score": score})
        elif language in SUPPORTED_LANGUAGES:
            languages.append(
                {
                    "language": language,
                    "score": float(segment["scores"].get(language, 0.0)),
                }
            )

        if not original.strip():
            if not any(warning.startswith("EMPTY_TEXT") for warning in warnings):
                warnings.append("EMPTY_TEXT: aucun texte a analyser.")
        elif len(original.strip()) < self.limits.min_language_chars:
            if not any(warning.startswith("SHORT_TEXT_LOW_EVIDENCE") for warning in warnings):
                warnings.append("SHORT_TEXT_LOW_EVIDENCE: texte court, detection fragile.")
        if language == "ar" and not any(
            warning.startswith("DARIJA_NOT_DISTINGUISHED_FROM_MSA") for warning in warnings
        ):
            warnings.append(
                "DARIJA_NOT_DISTINGUISHED_FROM_MSA: la darija n'est pas distinguee de l'arabe standard."
            )
        if language == "mixed":
            warnings.append("MIXED_LANGUAGE_DETECTED: plusieurs scripts sont presents.")

        return {
            "schema_version": "1.0",
            "module": "M05",
            "language": language,
            "language_hint": language_hint,
            "manual": manual,
            "mixed": bool(segment["mixed"]),
            "unsupported": bool(segment.get("unsupported", False)),
            "reliable": bool(segment["reliable"]),
            "confidence": None,
            "confidence_available": False,
            "confidence_note": (
                "Aucune bibliotheque de detection de langue n'est installee; "
                "les scores heuristiques ne sont pas des probabilites calibrees."
            ),
            "method": "script_stopword_heuristic_v1",
            "library": None,
            "supported_languages": list(SUPPORTED_LANGUAGES),
            "languages": languages,
            "scores": segment["scores"],
            "script_ratios": segment["script_ratios"],
            "evidence": segment["evidence"],
            "segments": paragraphs_payload,
            "segment_level": paragraph_level if paragraphs_payload else "document",
            "segment_count": len(paragraphs_payload),
            "statistics": {
                "char_count": len(original),
                "word_count": int(segment["evidence"]["word_count"]),
            },
            "warnings": sorted(set(warnings)),
        }


__all__ = ["LanguageDetector", "SUPPORTED_LANGUAGES"]

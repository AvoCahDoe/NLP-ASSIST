"""Language-aware word and sentence tokenisation with exact offsets.

Offsets always refer to the original string. Cleaning and normalisation are
separate views, so NER/POS character offsets remain usable by the UI and API.
"""

from __future__ import annotations

import re
import unicodedata

from pdf_nlp_assistant.modules.m04_preprocessing.normalize import (
    ABBREVIATIONS_BY_LANGUAGE,
    ARABIC_LETTER_RE,
    EMAIL_RE,
    URL_RE,
    is_punctuation_char,
)

URL_TOKEN_RE = URL_RE
EMAIL_TOKEN_RE = EMAIL_RE
NUMBER_TOKEN_RE = re.compile(r"[0-9٠-٩۰-۹]+(?:[.,][0-9٠-٩۰-۹]+)*(?:%|٪)?")
ARABIC_TOKEN_RE = re.compile(
    r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FF"
    r"\u0750-\u077F\u08A0-\u08FF\u064B-\u0652\u0670\u0640\u06D6-\u06ED]+"
)
LATIN_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+(?:[’'\-][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+)*")
EMOJI_TOKEN_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F]"
)

FRENCH_ELISIONS = {
    "l",
    "d",
    "j",
    "m",
    "t",
    "s",
    "c",
    "n",
    "qu",
    "jusqu",
    "lorsqu",
    "puisqu",
    "quoiqu",
}

_URL_TRAILING = ".,;:!?)]}»”’"


def _token(
    text: str,
    start: int,
    end: int,
    kind: str,
    *,
    is_elision: bool = False,
) -> dict[str, object]:
    value = text[start:end]
    return {
        "index": -1,
        "text": value,
        "start": start,
        "end": end,
        "kind": kind,
        "normalized": value,
        "is_word": kind in {"arabic", "latin", "word"},
        "is_punct": kind == "punct",
        "is_number": kind == "number",
        "is_url": kind == "url",
        "is_email": kind == "email",
        "is_emoji": kind == "emoji",
        "is_elision": is_elision,
        "is_stopword": False,
    }


def tokenize_words(text: str, language: str | None = None) -> list[dict[str, object]]:
    """Tokenise ``text`` without changing it.

    URLs, e-mails, numbers, Arabic words, Latin words and emoji are recognised
    explicitly; remaining non-space characters become single punctuation/other
    tokens. French elisions (``l'``, ``d'``, ``qu'``) are split when safe.
    """

    tokens: list[dict[str, object]] = []
    i = 0
    length = len(text)
    while i < length:
        char = text[i]
        if char.isspace():
            i += 1
            continue

        match = URL_TOKEN_RE.match(text, i)
        if match:
            raw = match.group(0)
            trimmed = raw.rstrip(_URL_TRAILING)
            if trimmed:
                end = match.start() + len(trimmed)
                tokens.append(_token(text, match.start(), end, "url"))
                i = end
                continue

        match = EMAIL_TOKEN_RE.match(text, i)
        if match:
            tokens.append(_token(text, match.start(), match.end(), "email"))
            i = match.end()
            continue

        match = NUMBER_TOKEN_RE.match(text, i)
        if match:
            tokens.append(_token(text, match.start(), match.end(), "number"))
            i = match.end()
            continue

        match = ARABIC_TOKEN_RE.match(text, i)
        if match:
            tokens.append(_token(text, match.start(), match.end(), "arabic"))
            i = match.end()
            continue

        match = LATIN_TOKEN_RE.match(text, i)
        if match:
            raw = match.group(0)
            apostrophe = -1
            for index, candidate in enumerate(raw):
                if candidate in {"'", "’"}:
                    apostrophe = index
                    break
            if language == "fr" and apostrophe > 0 and apostrophe < len(raw) - 1:
                prefix = raw[:apostrophe].lower()
                if prefix in FRENCH_ELISIONS:
                    end = match.start() + apostrophe + 1
                    tokens.append(_token(text, match.start(), end, "word", is_elision=True))
                    i = end
                    continue
            tokens.append(_token(text, match.start(), match.end(), "latin"))
            i = match.end()
            continue

        match = EMOJI_TOKEN_RE.match(text, i)
        if match:
            tokens.append(_token(text, match.start(), match.end(), "emoji"))
            i = match.end()
            continue

        if is_punctuation_char(char):
            tokens.append(_token(text, i, i + 1, "punct"))
        else:
            tokens.append(_token(text, i, i + 1, "other"))
        i += 1

    for index, token in enumerate(tokens):
        token["index"] = index
    return tokens


def _next_nonspace(text: str, index: int) -> tuple[int, str]:
    while index < len(text) and text[index].isspace():
        index += 1
    return index, text[index] if index < len(text) else ""


def _is_abbreviation_at(text: str, dot_index: int, language: str | None) -> bool:
    known = ABBREVIATIONS_BY_LANGUAGE.get(language or "", set())
    lookback = max(0, dot_index - 24)
    segment = text[lookback : dot_index + 1]
    lowered = segment.lower()
    for abbreviation in known:
        if lowered.endswith(abbreviation):
            return True
    # Single-letter initials (U.S.A., J. K. Rowling).
    if re.search(r"(?:^|[\s(])([A-Za-z]\.)$", segment):
        return True
    return False


def split_sentences(text: str, language: str | None = None) -> list[dict[str, object]]:
    """Split text into sentence spans without external corpora.

    Abbreviations, decimals and URLs are protected. Blank lines are always
    boundaries; a single newline is a boundary before a capitalised line for
    fr/en or before a short Arabic line.
    """

    if not text or not text.strip():
        return []

    protected = [(m.start(), m.end()) for m in URL_RE.finditer(text)]
    protected.extend((m.start(), m.end()) for m in EMAIL_RE.finditer(text))
    boundaries: list[int] = []

    for match in re.finditer(r"[.!?؟…]+", text):
        if any(start < match.start() < end for start, end in protected):
            continue
        punctuation = match.group(0)
        if punctuation == ".":
            previous = text[match.start() - 1] if match.start() > 0 else ""
            nxt = text[match.end()] if match.end() < len(text) else ""
            if previous.isdigit() and nxt.isdigit():
                continue
            if _is_abbreviation_at(text, match.start(), language):
                continue
        _, next_char = _next_nonspace(text, match.end())
        if not next_char:
            boundaries.append(match.end())
            continue
        if language in {"fr", "en"} and next_char.islower():
            continue
        boundaries.append(match.end())

    for match in re.finditer(r"\n\s*\n", text):
        boundaries.append(match.end())

    for match in re.finditer(r"\n", text):
        previous = text[match.start() - 1] if match.start() > 0 else ""
        if previous in {",", ";", ":", "\n"}:
            continue
        _, next_char = _next_nonspace(text, match.end())
        if not next_char:
            continue
        if language in {"fr", "en"} and next_char.isupper():
            boundaries.append(match.end())
        elif language == "ar" and ARABIC_LETTER_RE.match(next_char):
            line_start = text.rfind("\n", 0, match.start()) + 1
            if match.start() - line_start < 80:
                boundaries.append(match.end())

    boundaries = sorted({boundary for boundary in boundaries if boundary > 0})
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in boundaries:
        if boundary <= start:
            continue
        segment = text[start:boundary]
        left = len(segment) - len(segment.lstrip())
        right = len(segment.rstrip())
        if right > left:
            spans.append((start + left, start + right))
        start = boundary
    tail = text[start:]
    left = len(tail) - len(tail.lstrip())
    right = len(tail.rstrip())
    if right > left:
        spans.append((start + left, start + right))
    if not spans and text.strip():
        left = len(text) - len(text.lstrip())
        right = len(text.rstrip())
        spans.append((left, right))

    sentences: list[dict[str, object]] = []
    for index, (span_start, span_end) in enumerate(spans):
        sentences.append(
            {
                "index": index,
                "text": text[span_start:span_end],
                "start": span_start,
                "end": span_end,
            }
        )
    return sentences


def attach_tokens_to_sentences(
    sentences: list[dict[str, object]], tokens: list[dict[str, object]]
) -> None:
    """Attach inclusive token index ranges to sentence dictionaries."""

    for sentence in sentences:
        start = int(sentence["start"])
        end = int(sentence["end"])
        indices = [
            int(token["index"])
            for token in tokens
            if int(token["start"]) >= start and int(token["end"]) <= end
        ]
        if indices:
            sentence["token_start"] = min(indices)
            sentence["token_end"] = max(indices) + 1
        else:
            sentence["token_start"] = 0
            sentence["token_end"] = 0


def sentence_count(text: str, language: str | None = None) -> int:
    return len(split_sentences(text, language))


def is_unicode_normalized(text: str) -> bool:
    return unicodedata.is_normalized("NFC", text)


__all__ = [
    "tokenize_words",
    "split_sentences",
    "attach_tokens_to_sentences",
    "sentence_count",
    "is_unicode_normalized",
]

"""Arabic / RTL text handling.

Three representations are deliberately kept separate:

* ``original_text`` - exactly what the extractor or OCR engine returned;
* ``normalized_text`` - NFC + whitespace normalisation only (no reordering,
  no diacritic removal unless explicitly requested);
* ``display_text`` - optional visual order produced by ``python-bidi`` for a
  UI that cannot render RTL itself.

The original text is never reversed character by character, never stripped of
Arabic letters, digits or punctuation, and never replaced by a normalised
version. Unicode logical order is the source of truth.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_ARABIC_RANGES = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)
_LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _is_arabic(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in _ARABIC_RANGES)


def contains_arabic(text: str | None) -> bool:
    return bool(text) and any(_is_arabic(char) for char in text or "")


def script_profile(text: str | None) -> dict[str, Any]:
    """Count scripts without altering the text."""

    value = text or ""
    arabic = sum(1 for char in value if _is_arabic(char))
    latin = len(_LATIN_RE.findall(value))
    digits = len(_DIGIT_RE.findall(value))
    letters = sum(1 for char in value if char.isalpha())
    if arabic == 0 and latin == 0:
        dominant = "none"
    elif arabic >= latin:
        dominant = "arabic"
    else:
        dominant = "latin"
    return {
        "arabic_chars": arabic,
        "latin_chars": latin,
        "digit_chars": digits,
        "letter_chars": letters,
        "dominant": dominant,
        "mixed_direction": arabic > 0 and latin > 0,
        "contains_arabic": arabic > 0,
    }


def unknown_character_count(text: str | None) -> int:
    """Count replacement/control/private-use/unassigned characters."""

    count = 0
    for char in text or "":
        if char in {"\ufffd", "\ufeff"}:
            count += 1
            continue
        category = unicodedata.category(char)
        if category in {"Co", "Cn"}:
            count += 1
        elif category == "Cc" and char not in "\n\t\r":
            count += 1
    return count


def normalize_text(text: str, *, collapse_whitespace: bool = True) -> str:
    """NFC + whitespace normalisation; preserves Arabic letters and digits."""

    value = unicodedata.normalize("NFC", text or "")
    value = _CONTROL_RE.sub(" ", value)
    if collapse_whitespace:
        value = _WHITESPACE_RE.sub(" ", value)
    return value.strip()


def to_display(text: str) -> tuple[str, bool]:
    """Return a visual-order representation when ``python-bidi`` is available.

    The result is only for display. It must never replace the original text in
    storage or in a ``ModuleResult``.
    """

    try:
        from bidi.algorithm import get_display

        return get_display(text), True
    except Exception:  # noqa: BLE001 - optional dependency / malformed text
        return text, False


def analyze_text(text: str, *, include_display: bool = True) -> dict[str, Any]:
    """Build the RTL metadata block stored next to the original text."""

    profile = script_profile(text)
    normalized = normalize_text(text)
    display, display_available = (to_display(normalized) if include_display else (text, False))
    return {
        "original_text": text,
        "normalized_text": normalized,
        "display_text": display,
        "display_available": display_available,
        "rtl": {
            **profile,
            "unknown_characters": unknown_character_count(text),
            "unicode_normalization": "NFC",
            "visual_reordering_applied_to_original": False,
        },
    }


__all__ = [
    "analyze_text",
    "contains_arabic",
    "normalize_text",
    "script_profile",
    "to_display",
    "unknown_character_count",
]

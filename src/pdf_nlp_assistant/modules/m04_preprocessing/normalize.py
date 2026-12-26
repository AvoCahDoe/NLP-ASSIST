"""Unicode, whitespace, punctuation, number and Arabic normalisation.

The original text is never mutated by the public helpers: every function
returns a new string. ``TextPreprocessor`` keeps the original, cleaned and
normalised views side by side.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

#: Arabic combining marks (harakat, Quranic marks) and tatweel.
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640")
ARABIC_LETTER_RE = re.compile(
    r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FF"
    r"\u0750-\u077F\u08A0-\u08FF]"
)
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")

PUNCTUATION_CHARS = set(
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "،؛؟٪۔«»“”‘’…–—ـ"
)

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F]"
)

FRENCH_ABBREVIATIONS = {
    "m.",
    "mm.",
    "mme.",
    "mmes.",
    "mlle.",
    "dr.",
    "pr.",
    "me.",
    "st.",
    "ste.",
    "etc.",
    "cf.",
    "p.",
    "pp.",
    "av.",
    "bd.",
    "approx.",
    "env.",
    "ex.",
    "fig.",
    "vol.",
    "no.",
    "n°.",
    "art.",
    "réf.",
    "ref.",
}
ENGLISH_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "cf.",
    "fig.",
    "no.",
    "vol.",
    "p.",
    "pp.",
    "approx.",
    "inc.",
    "ltd.",
    "co.",
    "corp.",
}
ARABIC_ABBREVIATIONS = {"د.", "أ.", "م.", "ص.", "ج."}

ABBREVIATIONS_BY_LANGUAGE: dict[str, set[str]] = {
    "fr": FRENCH_ABBREVIATIONS,
    "en": ENGLISH_ABBREVIATIONS,
    "ar": ARABIC_ABBREVIATIONS,
}

#: Conservative expansions used only when the caller explicitly asks for them.
ABBREVIATION_EXPANSIONS: dict[str, str] = {
    "m.": "Monsieur",
    "mm.": "Messieurs",
    "mme.": "Madame",
    "mmes.": "Mesdames",
    "mlle.": "Mademoiselle",
    "dr.": "Docteur",
    "pr.": "Professeur",
    "etc.": "et cetera",
    "mr.": "Mister",
    "mrs.": "Missus",
    "ms.": "Miss",
    "prof.": "Professor",
}


def normalize_unicode(text: str) -> str:
    """Return the NFC form of ``text`` (safe for offsets only as a view)."""

    return unicodedata.normalize("NFC", text)


def strip_control_chars(text: str) -> str:
    """Remove C0 control characters except tab, newline and carriage return."""

    return CONTROL_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Normalise line endings and collapse horizontal whitespace."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        lines.append(re.sub(r"[ \t\f\v]+", " ", line).strip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_numbers(text: str) -> str:
    """Convert Arabic-Indic and Persian digits to ASCII digits."""

    return text.translate(ARABIC_INDIC_DIGITS)


def normalize_arabic(
    text: str,
    *,
    remove_diacritics: bool = True,
    normalize_alef: bool = True,
    normalize_ya: bool = True,
    normalize_ta_marbuta: bool = False,
    normalize_hamza: bool = False,
) -> str:
    """Apply reversible-looking but documented Arabic normalisation rules.

    The transformations are lexical canonicalisation, not a claim that the
    original orthography is wrong. The original text is always preserved by
    the preprocessor.
    """

    if remove_diacritics:
        text = ARABIC_DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    if normalize_alef:
        # Alef with hamza above/below, alef with madda, alef wasla -> bare alef.
        text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    if normalize_ya:
        text = text.replace("ى", "ي")
    if normalize_ta_marbuta:
        text = text.replace("ة", "ه")
    if normalize_hamza:
        text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


def fold_case(text: str, language: str | None) -> str:
    """Case-fold French/English; Arabic has no case distinction."""

    if language in {"fr", "en"}:
        return text.casefold()
    return text


def remove_punctuation_chars(text: str) -> str:
    """Remove characters classified as punctuation or in the local set."""

    kept = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("P") or char in PUNCTUATION_CHARS:
            continue
        kept.append(char)
    return "".join(kept)


def is_punctuation_char(char: str) -> bool:
    return bool(char) and (unicodedata.category(char).startswith("P") or char in PUNCTUATION_CHARS)


def find_urls(text: str) -> list[dict[str, object]]:
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in URL_RE.finditer(text)
    ]


def find_emails(text: str) -> list[dict[str, object]]:
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in EMAIL_RE.finditer(text)
    ]


def find_emojis(text: str) -> list[dict[str, object]]:
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in EMOJI_RE.finditer(text)
    ]


def count_arabic_letters(text: str) -> int:
    return len(ARABIC_LETTER_RE.findall(text))


def count_latin_letters(text: str) -> int:
    return sum(1 for char in text if ("a" <= char.lower() <= "z") or char in "àâäçéèêëîïôöùûüÿœæ")


@dataclass(slots=True)
class AbbreviationMatch:
    text: str
    start: int
    end: int
    expansion: str | None = None


def find_abbreviations(text: str, language: str | None) -> list[AbbreviationMatch]:
    """Detect known abbreviations, including the optional terminal dot."""

    known = ABBREVIATIONS_BY_LANGUAGE.get(language or "", set())
    if not known:
        return []
    matches: list[AbbreviationMatch] = []
    for match in re.finditer(r"[\w\u0600-\u06FF]+\.", text):
        value = match.group(0)
        if value.lower() in known:
            matches.append(
                AbbreviationMatch(
                    text=value,
                    start=match.start(),
                    end=match.end(),
                    expansion=ABBREVIATION_EXPANSIONS.get(value.lower()),
                )
            )
    return matches


def expand_abbreviations(text: str, language: str | None) -> tuple[str, list[str]]:
    """Expand a conservative list of fr/en abbreviations.

    Arabic abbreviations are left untouched because expansions are context
    dependent. The original text is never modified in place.
    """

    if language not in {"fr", "en"}:
        return text, []
    applied: list[str] = []
    output = text
    for match in reversed(find_abbreviations(text, language)):
        expansion = match.expansion
        if not expansion:
            continue
        output = output[: match.start] + expansion + output[match.end :]
        applied.append(f"{match.text}->{expansion}")
    return output, applied


def normalize_for_language(
    text: str,
    language: str | None,
    *,
    case_fold: bool = True,
    remove_diacritics: bool = True,
    normalize_alef: bool = True,
    normalize_ya: bool = True,
    normalize_ta_marbuta: bool = False,
    normalize_hamza: bool = False,
    numbers: bool = True,
) -> str:
    """Build the normalised lexical view for one language."""

    output = text
    if numbers:
        output = normalize_numbers(output)
    if language == "ar":
        output = normalize_arabic(
            output,
            remove_diacritics=remove_diacritics,
            normalize_alef=normalize_alef,
            normalize_ya=normalize_ya,
            normalize_ta_marbuta=normalize_ta_marbuta,
            normalize_hamza=normalize_hamza,
        )
    elif case_fold:
        output = fold_case(output, language)
    return output


__all__ = [
    "ARABIC_DIACRITICS_RE",
    "ARABIC_LETTER_RE",
    "PUNCTUATION_CHARS",
    "URL_RE",
    "EMAIL_RE",
    "EMOJI_RE",
    "ABBREVIATIONS_BY_LANGUAGE",
    "normalize_unicode",
    "strip_control_chars",
    "normalize_whitespace",
    "normalize_numbers",
    "normalize_arabic",
    "fold_case",
    "remove_punctuation_chars",
    "is_punctuation_char",
    "find_urls",
    "find_emails",
    "find_emojis",
    "find_abbreviations",
    "expand_abbreviations",
    "normalize_for_language",
    "count_arabic_letters",
    "count_latin_letters",
]

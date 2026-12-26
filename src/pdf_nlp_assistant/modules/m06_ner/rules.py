"""Deterministic rule / regular-expression / gazetteer NER baseline.

This is a real extraction engine, not a fake model. It is labelled
``rule_regex_gazetteer_v1`` and its confidence is ``None`` because rules do not
produce calibrated probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from pdf_nlp_assistant.modules.m06_ner.gazetteers import (
    GAZETTEERS,
    PERSON_FIRST_NAMES,
    PERSON_TITLES,
)

ENTITY_LABELS = (
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "DATE",
    "TIME",
    "MONEY",
    "PERCENT",
    "PRODUCT",
    "EVENT",
    "MISC",
)

FR_MONTHS = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    "septembre|octobre|novembre|décembre|decembre"
)
EN_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)
AR_MONTHS = (
    "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|"
    "سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
)
MONTHS = f"(?:{FR_MONTHS}|{EN_MONTHS}|{AR_MONTHS})"
CURRENCIES = r"(?:euros?|dollars?|dirhams?|dinars?|riyals?|livres?|جنيه|درهم|دينار|ريال|دولار|يورو)"


@dataclass(frozen=True, slots=True)
class PatternSpec:
    label: str
    pattern: re.Pattern[str]
    source: str
    priority: int


def _compile(pattern: str, *, flags: int = re.IGNORECASE | re.UNICODE) -> re.Pattern[str]:
    return re.compile(pattern, flags)


def _gazetteer_pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    ordered = sorted({phrase for phrase in phrases if phrase}, key=len, reverse=True)
    body = "|".join(re.escape(phrase) for phrase in ordered)
    return _compile(rf"(?<!\w)(?:{body})(?!\w)")


def build_patterns() -> list[PatternSpec]:
    person_title = "|".join(re.escape(title) for title in PERSON_TITLES)
    first_names = "|".join(re.escape(name) for name in PERSON_FIRST_NAMES)
    specs = [
        # MISC: URLs and e-mails.
        PatternSpec(
            "MISC",
            _compile(r"(?:https?://|www\.)[^\s<>\"']+", flags=re.IGNORECASE),
            "regex:url",
            10,
        ),
        PatternSpec(
            "MISC",
            _compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
            "regex:email",
            10,
        ),
        # DATE.
        PatternSpec(
            "DATE",
            _compile(r"(?<!\d)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?!\d)"),
            "regex:date_iso",
            20,
        ),
        PatternSpec(
            "DATE",
            _compile(rf"(?<!\d)\d{{1,2}}(?:er|e|st|nd|rd|th)?\s+{MONTHS}\s+\d{{4}}(?!\d)"),
            "regex:date_day_month_year",
            20,
        ),
        PatternSpec(
            "DATE",
            _compile(rf"(?<!\d){MONTHS}\s+\d{{1,2}}(?:er|e|st|nd|rd|th)?,?\s+\d{{4}}(?!\d)"),
            "regex:date_month_day_year",
            21,
        ),
        PatternSpec(
            "DATE",
            _compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)"),
            "regex:year",
            22,
        ),
        # TIME.
        PatternSpec(
            "TIME",
            _compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)"),
            "regex:time_hhmm",
            20,
        ),
        PatternSpec(
            "TIME",
            _compile(r"(?<!\d)\d{1,2}\s?(?:h|heures?|hrs?)\s?\d{0,2}(?!\d)"),
            "regex:time_h",
            21,
        ),
        PatternSpec(
            "TIME",
            _compile(r"(?<!\d)\d{1,2}\s?(?:am|pm)(?!\w)"),
            "regex:time_ampm",
            21,
        ),
        # MONEY.
        PatternSpec(
            "MONEY",
            _compile(r"(?:€|EUR|\$|USD|£|GBP|دولار|يورو|درهم|دينار|ريال|جنيه)\s?\d[\d.,]*"),
            "regex:money_symbol_before",
            20,
        ),
        PatternSpec(
            "MONEY",
            _compile(rf"(?<!\d)\d[\d.,]*\s?(?:{CURRENCIES})"),
            "regex:money_symbol_after",
            21,
        ),
        PatternSpec(
            "MONEY",
            _compile(
                rf"(?<!\d)\d+(?:[.,]\d+)?\s+(?:million|milliard|billion|مليون|مليار)"
                rf"(?:\s+(?:de\s+|d['’]\s*)?{CURRENCIES})?"
            ),
            "regex:money_scale",
            21,
        ),
        # PERCENT.
        PatternSpec(
            "PERCENT",
            _compile(r"(?<!\d)\d+(?:[.,]\d+)?\s?(?:%|٪)"),
            "regex:percent_symbol",
            20,
        ),
        PatternSpec(
            "PERCENT",
            _compile(r"(?<!\d)\d+(?:[.,]\d+)?\s+pour\s?cent"),
            "regex:percent_words",
            21,
        ),
        # PERSON: title + capitalised name (case-sensitive on purpose).
        PatternSpec(
            "PERSON",
            _compile(
                rf"(?<!\w)(?:{person_title})\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*"
                rf"(?:\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*){{0,2}}(?!\w)",
                flags=re.UNICODE,
            ),
            "regex:person_title",
            35,
        ),
        # PERSON: known first name + capitalised surname(s) (case-sensitive).
        PatternSpec(
            "PERSON",
            _compile(
                rf"(?<!\w)(?:{first_names})\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*"
                rf"(?:\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*){{0,2}}(?!\w)",
                flags=re.UNICODE,
            ),
            "regex:person_first_name",
            40,
        ),
        # ORGANIZATION: capitalised name + legal/institutional suffix.
        PatternSpec(
            "ORGANIZATION",
            _compile(
                r"(?<!\w)(?:[A-ZÀ-ÖØ-Þ][\w&.'’\-]*\s+){0,4}"
                r"(?:Inc|Ltd|Corp|Corporation|Company|University|Université|Bank|Banque|"
                r"Organization|Organisation|Association|Ministry|Ministère|Council|Conseil|"
                r"Group|Groupe|Agency|Agence)\.?(?!\w)",
                flags=re.UNICODE,
            ),
            "regex:organization_suffix",
            45,
        ),
        # ORGANIZATION: Arabic institutional head word. Connectors stop the span
        # so that "شركة أبل اتفاقا مع وزارة" does not become one entity.
        PatternSpec(
            "ORGANIZATION",
            _compile(
                r"(?<![\u0600-\u06FF])(?:وزارة|جامعة|شركة|منظمة|بنك|مجلس|هيئة)\s+"
                r"[\u0621-\u064A]+"
                r"(?:\s+(?!(?:مع|في|من|على|إلى|الى|عن|أن|ان|التي|الذي|و|اتفاقا|اتفاق|عقد|وقعت|أعلنت|اعلنت)\b)"
                r"[\u0621-\u064A]+){0,1}(?![\u0600-\u06FF])",
                flags=re.UNICODE,
            ),
            "regex:organization_arabic",
            45,
        ),
        # EVENT: explicit numeric conference names.
        PatternSpec(
            "EVENT",
            _compile(r"(?<!\w)COP\s?\d{1,2}(?!\w)"),
            "regex:event_cop",
            50,
        ),
    ]
    for label, phrases in GAZETTEERS.items():
        specs.append(
            PatternSpec(
                label,
                _gazetteer_pattern(phrases),
                f"gazetteer:{label.lower()}",
                30 if label in {"LOCATION", "ORGANIZATION"} else 35 if label == "PERSON" else 50,
            )
        )
    return specs


PATTERNS = build_patterns()


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    while end > start and text[end - 1] in {",", ";", ":"}:
        end -= 1
    return start, end


def extract_entities(text: str, language: str | None = None) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for spec in PATTERNS:
        for match in spec.pattern.finditer(text):
            start, end = _trim_span(text, match.start(), match.end())
            if end <= start:
                continue
            candidates.append(
                {
                    "text": text[start:end],
                    "label": spec.label,
                    "start": start,
                    "end": end,
                    "priority": spec.priority,
                    "source": spec.source,
                }
            )

    candidates.sort(key=lambda item: (int(item["start"]), -int(item["end"]), int(item["priority"])))
    accepted: list[dict[str, object]] = []
    for candidate in candidates:
        start = int(candidate["start"])
        end = int(candidate["end"])
        if any(start < int(other["end"]) and end > int(other["start"]) for other in accepted):
            continue
        accepted.append(candidate)
    accepted.sort(key=lambda item: int(item["start"]))

    entities: list[dict[str, object]] = []
    for item in accepted:
        entities.append(
            {
                "text": item["text"],
                "label": item["label"],
                "start": item["start"],
                "end": item["end"],
                "confidence": None,
                "confidence_available": False,
                "model": "rule_regex_gazetteer_v1",
                "language": language,
                "engine": "rules",
                "source": item["source"],
            }
        )
    return entities


def entity_statistics(entities: list[dict[str, object]], text_length: int) -> dict[str, object]:
    counts = {label: 0 for label in ENTITY_LABELS}
    for entity in entities:
        label = str(entity["label"])
        counts[label] = counts.get(label, 0) + 1
    return {
        "entity_count": len(entities),
        "by_label": counts,
        "text_length": text_length,
    }


__all__ = ["ENTITY_LABELS", "extract_entities", "entity_statistics", "PATTERNS"]

"""Page-level quality detection for native extraction.

No confidence score is invented. The module only reports observable facts:
character/word counts, image presence, replacement/control characters and
explicit quality labels with reasons. A page is flagged for OCR when it has
little or no text *and* contains images, which is the only defensible signal
without running OCR yet.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .rtl import script_profile, unknown_character_count

PAGE_NATIVE = "NATIVE"
PAGE_LOW_TEXT = "LOW_TEXT"
PAGE_SPARSE_TEXT = "SPARSE_TEXT"
PAGE_SCANNED = "SCANNED"
PAGE_EMPTY = "EMPTY"
PAGE_ENCODING_SUSPECT = "ENCODING_SUSPECT"
PAGE_EXTRACTION_ERROR = "EXTRACTION_ERROR"

DOCUMENT_NATIVE = "NATIVE"
DOCUMENT_SCANNED = "SCANNED"
DOCUMENT_HYBRID = "HYBRID"
DOCUMENT_EMPTY = "EMPTY"
DOCUMENT_ERROR = "ERROR"
DOCUMENT_UNKNOWN = "UNKNOWN"


class PageQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    needs_ocr: bool
    reasons: list[str] = Field(default_factory=list)
    char_count: int = 0
    word_count: int = 0
    image_count: int = 0
    table_count: int = 0
    unknown_characters: int = 0
    scripts: dict[str, Any] = Field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def classify_page(
    text: str,
    *,
    image_count: int = 0,
    table_count: int = 0,
    error: str | None = None,
    min_native_chars: int = 25,
    scanned_max_chars: int = 20,
) -> PageQuality:
    """Classify one page from measurable signals only."""

    stripped = (text or "").strip()
    char_count = len(stripped)
    word_count = len(stripped.split()) if stripped else 0
    unknown = unknown_character_count(stripped)
    profile = script_profile(stripped)
    base = {
        "char_count": char_count,
        "word_count": word_count,
        "image_count": image_count,
        "table_count": table_count,
        "unknown_characters": unknown,
        "scripts": profile,
    }

    if error:
        return PageQuality(
            **base,
            label=PAGE_EXTRACTION_ERROR,
            needs_ocr=bool(image_count),
            reasons=[f"EXTRACTION_ERROR: {error}"],
        )

    reasons: list[str] = []
    encoding_suspect = unknown > 0 or "\ufffd" in stripped
    if encoding_suspect:
        reasons.append(
            f"ENCODING_SUSPECT: {unknown} caractere(s) inconnu(s) ou de remplacement."
        )

    if char_count == 0:
        if image_count > 0:
            return PageQuality(
                **base,
                label=PAGE_SCANNED,
                needs_ocr=True,
                reasons=reasons + ["NO_TEXT_LAYER", "IMAGE_ONLY_PAGE"],
            )
        return PageQuality(
            **base,
            label=PAGE_EMPTY,
            needs_ocr=False,
            reasons=reasons + ["NO_TEXT_AND_NO_IMAGE"],
        )

    if char_count <= scanned_max_chars:
        if image_count > 0:
            return PageQuality(
                **base,
                label=PAGE_SCANNED,
                needs_ocr=True,
                reasons=reasons + ["SPARSE_TEXT", "IMAGE_DOMINANT_PAGE"],
            )
        return PageQuality(
            **base,
            label=PAGE_SPARSE_TEXT,
            needs_ocr=False,
            reasons=reasons + ["SPARSE_TEXT_NO_IMAGE: OCR ne peut pas aider sans image."],
        )

    if char_count < min_native_chars:
        return PageQuality(
            **base,
            label=PAGE_LOW_TEXT,
            needs_ocr=image_count > 0,
            reasons=reasons + ["LOW_TEXT_VOLUME"],
        )

    if encoding_suspect:
        return PageQuality(
            **base,
            label=PAGE_ENCODING_SUSPECT,
            needs_ocr=image_count > 0,
            reasons=reasons,
        )

    return PageQuality(**base, label=PAGE_NATIVE, needs_ocr=False, reasons=reasons)


def classify_document(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive NATIVE / SCANNED / HYBRID from per-page labels."""

    labels = [
        str(page.get("quality", {}).get("label", PAGE_EMPTY))
        for page in pages
        if page.get("page_number")
    ]
    if not labels:
        return {
            "type": DOCUMENT_UNKNOWN,
            "native_pages": 0,
            "scanned_pages": 0,
            "empty_pages": 0,
            "error_pages": 0,
            "pages_needing_ocr": [],
        }

    native_labels = {PAGE_NATIVE, PAGE_LOW_TEXT, PAGE_ENCODING_SUSPECT}
    scanned_labels = {PAGE_SCANNED}
    native_pages = sum(1 for label in labels if label in native_labels)
    scanned_pages = sum(1 for label in labels if label in scanned_labels)
    empty_pages = sum(1 for label in labels if label == PAGE_EMPTY)
    error_pages = sum(1 for label in labels if label == PAGE_EXTRACTION_ERROR)
    sparse_pages = sum(1 for label in labels if label == PAGE_SPARSE_TEXT)

    if native_pages and scanned_pages:
        document_type = DOCUMENT_HYBRID
    elif scanned_pages:
        document_type = DOCUMENT_SCANNED
    elif native_pages:
        document_type = DOCUMENT_NATIVE
    elif error_pages == len(labels):
        document_type = DOCUMENT_ERROR
    elif empty_pages == len(labels):
        document_type = DOCUMENT_EMPTY
    elif sparse_pages:
        document_type = DOCUMENT_UNKNOWN
    else:
        document_type = DOCUMENT_UNKNOWN

    needing = [
        int(page["page_number"])
        for page in pages
        if page.get("page_number")
        and bool(page.get("quality", {}).get("needs_ocr"))
    ]
    return {
        "type": document_type,
        "native_pages": native_pages,
        "scanned_pages": scanned_pages,
        "empty_pages": empty_pages,
        "sparse_pages": sparse_pages,
        "error_pages": error_pages,
        "pages_needing_ocr": needing,
    }


__all__ = [
    "PageQuality",
    "classify_page",
    "classify_document",
    "PAGE_NATIVE",
    "PAGE_SCANNED",
    "PAGE_EMPTY",
    "DOCUMENT_NATIVE",
    "DOCUMENT_SCANNED",
    "DOCUMENT_HYBRID",
    "DOCUMENT_EMPTY",
    "DOCUMENT_ERROR",
    "DOCUMENT_UNKNOWN",
]

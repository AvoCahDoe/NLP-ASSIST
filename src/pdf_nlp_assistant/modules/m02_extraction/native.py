"""M02 - real native text extraction with ``pdfplumber``.

Each page is processed independently so one damaged page cannot destroy the
rest of the document. The extractor:

* preserves the original Unicode text (accents, Arabic, digits, punctuation);
* records character/word counts, blocks, bounding boxes and page dimensions;
* flushes pdfplumber's per-page cache after use to bound memory;
* detects pages that need OCR without pretending they were OCRed;
* stores only references in the database, never the text itself.

Phase 06.2 deliberately does not use PyMuPDF (AGPL) as decided in the
architecture phase.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

import pdfplumber
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import PDFExtractionError
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.storage.files import DocumentRecord, DocumentStore

from .quality import classify_document, classify_page
from .rtl import analyze_text

logger = get_logger("m02_native")


class NativePage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    page_number: int
    width: float
    height: float
    rotation: int = 0
    extraction_method: str = "native"
    text: str = ""
    text_normalized: str = ""
    text_display: str = ""
    char_count: int = 0
    word_count: int = 0
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    words: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    images: list[dict[str, Any]] = Field(default_factory=list)
    quality: dict[str, Any] = Field(default_factory=dict)
    rtl: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "extraction_method": self.extraction_method,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "quality": self.quality.get("label"),
            "needs_ocr": self.quality.get("needs_ocr", False),
            "block_count": len(self.blocks),
            "image_count": len(self.images),
            "error": self.error,
            "warnings": list(self.warnings),
        }


def _select_pages(page_count: int, pages: Iterable[int] | None) -> list[int]:
    if pages is None:
        return list(range(1, page_count + 1))
    selected: list[int] = []
    for value in pages:
        number = int(value)
        if number < 1 or number > page_count:
            raise PDFExtractionError(
                f"Page {number} hors limites (1..{page_count}).",
                details={"page": number, "page_count": page_count},
            )
        if number not in selected:
            selected.append(number)
    if not selected:
        raise PDFExtractionError("Aucune page selectionnee.")
    return selected


def _bbox(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [round(float(item), 2) for item in value]
    except (TypeError, ValueError):
        return None


def _extract_page(
    page: Any,
    *,
    document_id: str,
    page_number: int,
    settings: AppSettings,
) -> NativePage:
    started = time.perf_counter()
    warnings: list[str] = []
    text = ""
    error: str | None = None
    blocks: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []

    try:
        text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
    except Exception as exc:  # noqa: BLE001 - page isolation boundary
        error = f"{type(exc).__name__}: {exc}"
        warnings.append(f"PAGE_TEXT_EXTRACTION_FAILED: {error}")

    try:
        raw_words = page.extract_words(
            keep_blank_chars=False,
            use_text_flow=False,
            extra_attrs=["size"],
        )
        limit = settings.pdf.max_words_per_page
        if len(raw_words) > limit:
            warnings.append(
                f"WORDS_TRUNCATED: {len(raw_words)} mots, limite {limit} conservee."
            )
            raw_words = raw_words[:limit]
        for word in raw_words:
            words.append(
                {
                    "text": word.get("text", ""),
                    "bbox": _bbox(
                        (
                            word.get("x0"),
                            word.get("top"),
                            word.get("x1"),
                            word.get("bottom"),
                        )
                    ),
                    "direction": word.get("direction"),
                    "size": round(float(word.get("size") or 0.0), 2),
                }
            )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"WORDS_EXTRACTION_FAILED: {type(exc).__name__}: {exc}")

    try:
        lines = page.extract_text_lines() or []
        limit = settings.pdf.max_layout_elements_per_page
        for line in lines[:limit]:
            blocks.append(
                {
                    "type": "TEXT",
                    "content": line.get("text", ""),
                    "bbox": _bbox(
                        (
                            line.get("x0"),
                            line.get("top"),
                            line.get("x1"),
                            line.get("bottom"),
                        )
                    ),
                    "source": "native_extraction",
                    "char_count": len(line.get("text", "")),
                }
            )
        if len(lines) > limit:
            warnings.append(
                f"BLOCKS_TRUNCATED: {len(lines)} lignes, limite {limit} conservee."
            )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"BLOCKS_EXTRACTION_FAILED: {type(exc).__name__}: {exc}")

    try:
        for index, image in enumerate(page.images or []):
            images.append(
                {
                    "index": index,
                    "bbox": _bbox(
                        (
                            image.get("x0"),
                            image.get("top"),
                            image.get("x1"),
                            image.get("bottom"),
                        )
                    ),
                    "width": image.get("srcsize", (None, None))[0]
                    if image.get("srcsize")
                    else None,
                    "height": image.get("srcsize", (None, None))[1]
                    if image.get("srcsize")
                    else None,
                }
            )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"IMAGES_EXTRACTION_FAILED: {type(exc).__name__}: {exc}")

    quality = classify_page(
        text,
        image_count=len(images),
        table_count=0,
        error=error,
        min_native_chars=settings.pdf.min_native_chars,
        scanned_max_chars=settings.pdf.scanned_max_chars,
    )
    warnings.extend(quality.reasons)
    variants = analyze_text(text)
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return NativePage(
        document_id=document_id,
        page_number=page_number,
        width=float(getattr(page, "width", 0.0) or 0.0),
        height=float(getattr(page, "height", 0.0) or 0.0),
        rotation=int(getattr(page, "rotation", 0) or 0),
        extraction_method="native" if error is None else "native_partial",
        text=text,
        text_normalized=variants["normalized_text"],
        text_display=variants["display_text"],
        char_count=quality.char_count,
        word_count=quality.word_count,
        blocks=blocks,
        words=words,
        images=images,
        quality=quality.to_public_dict(),
        rtl=variants["rtl"],
        warnings=warnings,
        error=error,
        duration_ms=duration_ms,
    )


def extract_native(
    path: str | Path,
    *,
    document_id: str,
    settings: AppSettings,
    pages: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Extract native text/coordinates for the selected pages."""

    source = Path(path)
    try:
        pdf = pdfplumber.open(str(source))
    except Exception as exc:  # noqa: BLE001
        raise PDFExtractionError(
            f"Ouverture pdfplumber impossible: {type(exc).__name__}: {exc}",
            details={"document_id": document_id},
        ) from exc

    try:
        page_count = len(pdf.pages)
        selected = _select_pages(page_count, pages)
        extracted: list[NativePage] = []
        for page_number in selected:
            page = pdf.pages[page_number - 1]
            try:
                extracted.append(
                    _extract_page(
                        page,
                        document_id=document_id,
                        page_number=page_number,
                        settings=settings,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - page isolation
                logger.exception("Page %s isolee en echec", page_number)
                extracted.append(
                    NativePage(
                        document_id=document_id,
                        page_number=page_number,
                        width=float(getattr(page, "width", 0.0) or 0.0),
                        height=float(getattr(page, "height", 0.0) or 0.0),
                        extraction_method="native_failed",
                        text="",
                        quality={
                            "label": "EXTRACTION_ERROR",
                            "needs_ocr": False,
                            "reasons": [f"PAGE_EXCEPTION: {type(exc).__name__}: {exc}"],
                        },
                        warnings=[f"PAGE_EXCEPTION: {type(exc).__name__}: {exc}"],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            finally:
                try:
                    page.flush_cache()
                except Exception:  # noqa: BLE001 - cache flush is best effort
                    pass
    finally:
        pdf.close()

    pages_payload = [page.model_dump(mode="json") for page in extracted]
    document_type = classify_document(pages_payload)
    total_chars = sum(page.char_count for page in extracted)
    total_words = sum(page.word_count for page in extracted)
    failed_pages = [page.page_number for page in extracted if page.error]
    warnings: list[str] = []
    if failed_pages:
        warnings.append(
            "PARTIAL_EXTRACTION: pages en echec "
            + ", ".join(str(number) for number in failed_pages)
            + "; les autres pages sont conservees."
        )
    if document_type["type"] == "HYBRID":
        warnings.append("HYBRID_DOCUMENT: certaines pages necessitent un OCR.")
    if document_type["type"] == "SCANNED":
        warnings.append("SCANNED_DOCUMENT: aucune couche texte exploitable detectee.")

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "source_sha256": None,
        "page_count": page_count,
        "selected_pages": selected,
        "extraction_method": "native",
        "document_type": document_type,
        "summary": {
            "pages_extracted": len(extracted),
            "pages_failed": len(failed_pages),
            "failed_pages": failed_pages,
            "total_characters": total_chars,
            "total_words": total_words,
            "pages_needing_ocr": document_type["pages_needing_ocr"],
        },
        "pages": pages_payload,
        "warnings": warnings,
    }


class NativeExtractor:
    """Thin object wrapper used by the pipeline and API."""

    def __init__(self, settings: AppSettings, store: DocumentStore) -> None:
        self.settings = settings
        self.store = store

    def extract(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        artifact = extract_native(
            self.store.document_path(record.id),
            document_id=record.id,
            settings=self.settings,
            pages=pages,
        )
        artifact["source_sha256"] = record.sha256
        return artifact

    def run(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        """Extract and persist the ``extraction`` artefact."""

        artifact = self.extract(record, pages=pages)
        self.store.write_artifact(
            record.id,
            "extraction",
            artifact,
            metadata={
                "page_count": artifact["page_count"],
                "document_type": artifact["document_type"]["type"],
            },
        )
        return artifact


__all__ = ["NativeExtractor", "NativePage", "extract_native"]

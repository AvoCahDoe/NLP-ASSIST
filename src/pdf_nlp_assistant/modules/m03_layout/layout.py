"""M03 - real layout and table extraction with pdfplumber heuristics.

What is real in Phase 06.2:

* page dimensions, text blocks, bounding boxes and word positions;
* tables detected by pdfplumber only (aligned text is not called a table);
* optional PyMuPDF block extraction, license-gated by the configured mode;
* figures from embedded image bounding boxes;
* evidence-based TITLE / LIST / HEADER / FOOTER classification;
* a documented reading-order heuristic (columns, RTL aware).

What is *not* invented: no layout class is assigned without a measurable signal, and
  unsupported categories become ``UNKNOWN``. Docling and Table Transformer
  are optional adapters that refuse explicitly when unavailable.
"""

from __future__ import annotations

import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import pdfplumber
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import LayoutEngineUnavailableError, PDFExtractionError
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.storage.files import DocumentRecord, DocumentStore

from .docling_adapter import DoclingAdapter
from .table_transformer import TableTransformerAdapter

logger = get_logger("m03_layout")

LAYOUT_TYPES = {
    "TITLE",
    "TEXT",
    "TABLE",
    "FIGURE",
    "LIST",
    "HEADER",
    "FOOTER",
    "UNKNOWN",
}
_LIST_RE = re.compile(r"^\s*(?:[-•*·]|\(?\d{1,3}[.)])\s+")


class LayoutElement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    element_id: str
    type: str
    content: Any = ""
    bbox: list[float] | None = None
    source: str = "native_extraction"
    reading_order: int = 0
    column: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class LayoutPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    page_number: int
    page_width: float
    page_height: float
    rotation: int = 0
    reading_direction: str = "ltr"
    elements: list[LayoutElement] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


def normalize_element_type(value: str | None) -> str:
    """Map an engine-specific type to the supported vocabulary or ``UNKNOWN``."""

    candidate = str(value or "").strip().upper()
    aliases = {
        "PARAGRAPH": "TEXT",
        "SECTION_HEADER": "TITLE",
        "PAGE_HEADER": "HEADER",
        "PAGE_FOOTER": "FOOTER",
        "PICTURE": "FIGURE",
        "IMAGE": "FIGURE",
        "TABLE_CELL": "TABLE",
        "CAPTION": "TEXT",
    }
    candidate = aliases.get(candidate, candidate)
    return candidate if candidate in LAYOUT_TYPES else "UNKNOWN"


def _bbox(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [round(float(item), 2) for item in value]
    except (TypeError, ValueError):
        return None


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
        raise PDFExtractionError("Aucune page selectionnee pour le layout.")
    return selected


def _table_elements(
    page: Any,
    *,
    page_number: int,
    settings: AppSettings,
    warnings: list[str],
) -> list[LayoutElement]:
    elements: list[LayoutElement] = []
    try:
        tables = page.find_tables() or []
    except Exception as exc:  # noqa: BLE001 - table extraction is best effort
        warnings.append(f"TABLE_DETECTION_FAILED: {type(exc).__name__}: {exc}")
        return elements

    if len(tables) > settings.pdf.max_tables_per_page:
        warnings.append(
            f"TABLES_TRUNCATED: {len(tables)} detectees, "
            f"limite {settings.pdf.max_tables_per_page}."
        )
        tables = tables[: settings.pdf.max_tables_per_page]

    for index, table in enumerate(tables):
        table_id = f"p{page_number}-t{index + 1}"
        try:
            raw_rows = table.extract() or []
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"TABLE_EXTRACTION_FAILED:{table_id}: {type(exc).__name__}: {exc}")
            continue
        rows: list[list[str | None]] = []
        incomplete = False
        for row in raw_rows[: settings.pdf.max_table_rows]:
            values = [None if cell is None else str(cell).strip() for cell in row]
            if any(cell is None for cell in values):
                incomplete = True
            rows.append(values[: settings.pdf.max_table_columns])
        if len(raw_rows) > settings.pdf.max_table_rows:
            warnings.append(
                f"TABLE_ROWS_TRUNCATED:{table_id}: {len(raw_rows)} -> "
                f"{settings.pdf.max_table_rows}."
            )
        column_count = max((len(row) for row in rows), default=0)
        if any(len(row) != column_count for row in rows):
            incomplete = True
        if incomplete:
            warnings.append(
                f"TABLE_PARTIAL:{table_id}: cellules vides ou lignes irregulieres."
            )
        elements.append(
            LayoutElement(
                element_id=table_id,
                type="TABLE",
                content=rows,
                bbox=_bbox(getattr(table, "bbox", None)),
                source="pdfplumber",
                metadata={
                    "table_id": table_id,
                    "rows": len(rows),
                    "columns": column_count,
                    "incomplete": incomplete,
                },
            )
        )
        if incomplete:
            elements[-1].metadata["warning"] = "TABLE_PARTIAL"
    return elements


def _text_elements(
    page: Any,
    *,
    page_number: int,
    settings: AppSettings,
    warnings: list[str],
) -> list[LayoutElement]:
    elements: list[LayoutElement] = []
    try:
        lines = page.extract_text_lines() or []
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"TEXT_LINES_FAILED: {type(exc).__name__}: {exc}")
        return elements

    try:
        sizes = [
            float(char.get("size", 0.0))
            for char in (page.chars or [])
            if char.get("size")
        ]
    except Exception:  # noqa: BLE001
        sizes = []
    median_size = sorted(sizes)[len(sizes) // 2] if sizes else 0.0
    page_height = float(getattr(page, "height", 0.0) or 0.0)
    page_width = float(getattr(page, "width", 0.0) or 0.0)
    # Split a visual line when a wide horizontal gap separates two text runs
    # (typical of two-column pages). The threshold is conservative so normal
    # word spacing is never split.
    gap_threshold = max(12.0, page_width * 0.05) if page_width else 12.0
    element_index = 0

    def segments(line: dict[str, Any]) -> list[tuple[str, list[float]]]:
        chars = sorted(line.get("chars", []), key=lambda item: item.get("x0", 0.0))
        if not chars:
            bbox = _bbox(
                (line.get("x0"), line.get("top"), line.get("x1"), line.get("bottom"))
            )
            text = str(line.get("text", "")).strip()
            return [(text, bbox)] if text and bbox else []
        runs: list[list[dict[str, Any]]] = [[chars[0]]]
        for char in chars[1:]:
            previous = runs[-1][-1]
            if float(char.get("x0", 0.0)) - float(previous.get("x1", 0.0)) > gap_threshold:
                runs.append([char])
            else:
                runs[-1].append(char)
        if len(runs) == 1:
            bbox = _bbox(
                (line.get("x0"), line.get("top"), line.get("x1"), line.get("bottom"))
            )
            text = str(line.get("text", "")).strip()
            return [(text, bbox)] if text and bbox else []

        output: list[tuple[str, list[float]]] = []
        for run in runs:
            pieces: list[str] = []
            previous: dict[str, Any] | None = None
            for char in run:
                if previous is not None:
                    gap = float(char.get("x0", 0.0)) - float(previous.get("x1", 0.0))
                    space_threshold = max(1.5, float(char.get("size", 10.0)) * 0.18)
                    if gap > space_threshold:
                        pieces.append(" ")
                pieces.append(str(char.get("text", "")))
                previous = char
            text = "".join(pieces).strip()
            box = _bbox(
                (
                    min(float(char.get("x0", 0.0)) for char in run),
                    min(float(char.get("top", 0.0)) for char in run),
                    max(float(char.get("x1", 0.0)) for char in run),
                    max(float(char.get("bottom", 0.0)) for char in run),
                )
            )
            if text and box:
                output.append((text, box))
        return output

    for line in lines:
        for text, bbox in segments(line):
            line_chars = line.get("chars", [])
            line_sizes = [
                float(char.get("size", 0.0))
                for char in line_chars
                if char.get("size")
            ]
            average_size = sum(line_sizes) / len(line_sizes) if line_sizes else 0.0
            element_type = "TEXT"
            metadata: dict[str, Any] = {
                "font_size": round(average_size, 2),
                "median_font_size": round(median_size, 2),
            }
            if (
                median_size > 0
                and average_size >= median_size * 1.3
                and average_size >= 12
                and bbox is not None
                and page_height > 0
                and bbox[1] <= page_height * 0.45
                and len(text) <= 160
            ):
                element_type = "TITLE"
                metadata["title_evidence"] = "font_size >= 1.3 * median"
            elif _LIST_RE.match(text):
                element_type = "LIST"
                metadata["list_evidence"] = "bullet_or_number_prefix"
            element_index += 1
            elements.append(
                LayoutElement(
                    element_id=f"p{page_number}-e{element_index}",
                    type=element_type,
                    content=text,
                    bbox=bbox,
                    source="native_extraction",
                    metadata=metadata,
                )
            )
            if len(elements) >= settings.pdf.max_layout_elements_per_page:
                warnings.append(
                    f"LAYOUT_ELEMENTS_TRUNCATED: limite "
                    f"{settings.pdf.max_layout_elements_per_page}."
                )
                return elements
    return elements


def _figure_elements(page: Any, *, page_number: int) -> list[LayoutElement]:
    elements: list[LayoutElement] = []
    for index, image in enumerate(page.images or []):
        bbox = _bbox(
            (image.get("x0"), image.get("top"), image.get("x1"), image.get("bottom"))
        )
        if bbox is None:
            elements.append(
                LayoutElement(
                    element_id=f"p{page_number}-fig{index + 1}",
                    type="UNKNOWN",
                    content="",
                    source="image",
                    metadata={"reason": "IMAGE_WITHOUT_BBOX"},
                )
            )
            continue
        elements.append(
            LayoutElement(
                element_id=f"p{page_number}-fig{index + 1}",
                type="FIGURE",
                content="",
                bbox=bbox,
                source="image",
                metadata={"image_index": index},
            )
        )
    return elements


def _mark_repeated_headers_footers(
    pages: list[LayoutPage], *, page_height_by_page: dict[int, float]
) -> None:
    """Mark HEADER/FOOTER only when the same text repeats on >= 2 pages."""

    if len(pages) < 2:
        return
    candidates: dict[tuple[str, str], list[tuple[LayoutPage, LayoutElement]]] = {}
    for page in pages:
        height = page_height_by_page.get(page.page_number, page.page_height)
        if height <= 0:
            continue
        for element in page.elements:
            if element.bbox is None or not isinstance(element.content, str):
                continue
            top, bottom = element.bbox[1], element.bbox[3]
            zone = None
            if bottom <= height * 0.08:
                zone = "HEADER"
            elif top >= height * 0.92:
                zone = "FOOTER"
            if not zone:
                continue
            key = (zone, " ".join(element.content.lower().split()))
            if key[1]:
                candidates.setdefault(key, []).append((page, element))
    for (zone, _), occurrences in candidates.items():
        pages_seen = {page.page_number for page, _ in occurrences}
        if len(pages_seen) >= 2:
            for _, element in occurrences:
                element.type = zone
                element.metadata["repetition_pages"] = sorted(pages_seen)


def _order_elements(
    elements: list[LayoutElement], *, page_width: float, rtl: bool
) -> tuple[list[LayoutElement], int]:
    with_bbox = [element for element in elements if element.bbox is not None]
    without_bbox = [element for element in elements if element.bbox is None]
    if not with_bbox:
        for index, element in enumerate(without_bbox):
            element.reading_order = index
        return without_bbox, 0

    tolerance = max(12.0, page_width * 0.04)
    positions = sorted(float(element.bbox[0]) for element in with_bbox)  # type: ignore[index]
    clusters: list[list[float]] = []
    for position in positions:
        if not clusters or position - clusters[-1][-1] > tolerance:
            clusters.append([position])
        else:
            clusters[-1].append(position)
    # A single outlier (for example a centred title on an otherwise left
    # aligned page) is not a column. Keep clusters supported by >= 2 elements.
    columns = [
        round(sum(cluster) / len(cluster), 2)
        for cluster in clusters
        if len(cluster) >= 2 or len(with_bbox) <= 2
    ]
    if len(columns) <= 1:
        ordered = sorted(
            with_bbox,
            key=lambda item: (item.bbox[1], item.bbox[0]),  # type: ignore[index]
        )
        for index, element in enumerate(ordered):
            element.column = 0
            element.reading_order = index
        for offset, element in enumerate(without_bbox, start=len(ordered)):
            element.reading_order = offset
        return ordered + without_bbox, 1

    def column_index(element: LayoutElement) -> int:
        assert element.bbox is not None
        nearest = min(
            range(len(columns)), key=lambda index: abs(float(element.bbox[0]) - columns[index])
        )
        return nearest

    ordered_columns = list(range(len(columns)))
    if rtl:
        ordered_columns.reverse()
    ordering = {column: position for position, column in enumerate(ordered_columns)}
    ordered = sorted(
        with_bbox,
        key=lambda item: (
            ordering[column_index(item)],
            item.bbox[1],  # type: ignore[index]
            item.bbox[0],  # type: ignore[index]
        ),
    )
    for index, element in enumerate(ordered):
        element.column = ordering[column_index(element)]
        element.reading_order = index
    for offset, element in enumerate(without_bbox, start=len(ordered)):
        element.reading_order = offset
    return ordered + without_bbox, len(columns)


def _page_layout(
    page: Any,
    *,
    document_id: str,
    page_number: int,
    settings: AppSettings,
) -> LayoutPage:
    started = time.perf_counter()
    warnings: list[str] = []
    elements: list[LayoutElement] = []
    elements.extend(
        _text_elements(page, page_number=page_number, settings=settings, warnings=warnings)
    )
    elements.extend(
        _table_elements(page, page_number=page_number, settings=settings, warnings=warnings)
    )
    elements.extend(_figure_elements(page, page_number=page_number))
    page_width = float(getattr(page, "width", 0.0) or 0.0)
    page_text = " ".join(
        element.content for element in elements if isinstance(element.content, str)
    )
    from ..m02_extraction.rtl import script_profile

    profile = script_profile(page_text)
    rtl = profile.get("dominant") == "arabic"
    ordered, column_count = _order_elements(
        elements, page_width=page_width, rtl=rtl
    )
    if column_count > 1:
        warnings.append(
            f"READING_ORDER_HEURISTIC: {column_count} colonnes detectees, "
            f"direction={('rtl' if rtl else 'ltr')}."
        )
    if any(element.type == "UNKNOWN" for element in ordered):
        warnings.append("LAYOUT_UNKNOWN_ELEMENTS: certains elements restent UNKNOWN.")
    return LayoutPage(
        document_id=document_id,
        page_number=page_number,
        page_width=round(page_width, 2),
        page_height=round(float(getattr(page, "height", 0.0) or 0.0), 2),
        rotation=int(getattr(page, "rotation", 0) or 0),
        reading_direction="rtl" if rtl else "ltr",
        elements=ordered,
        warnings=warnings,
        duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
    )


def analyze_layout(
    path: str | Path,
    *,
    document_id: str,
    settings: AppSettings,
    pages: Iterable[int] | None = None,
    engine: str = "native",
    table_transformer: TableTransformerAdapter | None = None,
) -> dict[str, Any]:
    """Extract layout elements page by page."""

    if engine not in {"native", "pymupdf", "docling", "table-transformer"}:
        raise LayoutEngineUnavailableError(
            f"Moteur de layout inconnu: {engine!r}",
            details={
                "engine": engine,
                "supported": ["native", "pymupdf", "docling", "table-transformer"],
            },
        )
    if engine == "pymupdf":
        adapter = table_transformer or TableTransformerAdapter(settings)
        return _analyze_pymupdf(
            path,
            document_id=document_id,
            pages=pages,
            settings=settings,
            registry=adapter.registry,
            gate=adapter.gate,
        )
    if engine == "docling":
        adapter = DoclingAdapter(settings)
        adapter.ensure_available()
        raise LayoutEngineUnavailableError(
            "Docling est installe mais son integration 06.2 n'est pas validee; "
            "utilisez engine=native.",
            details={"engine": "docling", "validated": False},
        )
    if engine == "table-transformer":
        return _analyze_table_transformer(
            path,
            document_id=document_id,
            pages=pages,
            adapter=table_transformer or TableTransformerAdapter(settings),
        )

    try:
        pdf = pdfplumber.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise PDFExtractionError(
            f"Ouverture du PDF pour layout impossible: {type(exc).__name__}: {exc}",
            details={"document_id": document_id},
        ) from exc

    try:
        page_count = len(pdf.pages)
        selected = _select_pages(page_count, pages)
        layout_pages: list[LayoutPage] = []
        for page_number in selected:
            page = pdf.pages[page_number - 1]
            try:
                layout_pages.append(
                    _page_layout(
                        page,
                        document_id=document_id,
                        page_number=page_number,
                        settings=settings,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - page isolation
                logger.exception("Layout page %s en echec", page_number)
                layout_pages.append(
                    LayoutPage(
                        document_id=document_id,
                        page_number=page_number,
                        page_width=float(getattr(page, "width", 0.0) or 0.0),
                        page_height=float(getattr(page, "height", 0.0) or 0.0),
                        elements=[],
                        warnings=[f"PAGE_LAYOUT_FAILED: {type(exc).__name__}: {exc}"],
                    )
                )
            finally:
                try:
                    page.flush_cache()
                except Exception:  # noqa: BLE001
                    pass
    finally:
        pdf.close()

    _mark_repeated_headers_footers(
        layout_pages,
        page_height_by_page={page.page_number: page.page_height for page in layout_pages},
    )
    type_counts: dict[str, int] = {}
    for page in layout_pages:
        for element in page.elements:
            type_counts[element.type] = type_counts.get(element.type, 0) + 1
    warnings: list[str] = []
    if type_counts.get("UNKNOWN"):
        warnings.append(
            f"UNKNOWN_ELEMENTS: {type_counts['UNKNOWN']} element(s) non classes."
        )
    if type_counts.get("TABLE"):
        warnings.append(
            "TABLE_EXTRACTION: les tableaux proviennent de pdfplumber; les "
            "cellules vides signalent une extraction partielle."
        )
    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "engine": "native",
        "page_count": page_count,
        "selected_pages": selected,
        "summary": {
            "pages": len(layout_pages),
            "elements": sum(len(page.elements) for page in layout_pages),
            "type_counts": type_counts,
            "pages_with_tables": sum(
                1
                for page in layout_pages
                if any(element.type == "TABLE" for element in page.elements)
            ),
            "pages_rtl": sum(
                1 for page in layout_pages if page.reading_direction == "rtl"
            ),
        },
        "pages": [page.model_dump(mode="json") for page in layout_pages],
        "warnings": warnings,
    }


def _analyze_pymupdf(
    path: str | Path,
    *,
    document_id: str,
    pages: Iterable[int] | None,
    settings: AppSettings,
    registry: ModelRegistry | None,
    gate: LicenseGate | None,
) -> dict[str, Any]:
    if registry is None or gate is None:
        raise LayoutEngineUnavailableError(
            "PyMuPDF requiert le registre et le gate de licence configurés.",
            details={"engine": "pymupdf", "reason": "LICENSE_CONTEXT_MISSING"},
        )
    record = registry.maybe_get("pymupdf")
    if record is None:
        raise LayoutEngineUnavailableError(
            "PyMuPDF n'est pas déclaré dans le registre des modèles.",
            details={"engine": "pymupdf", "reason": "MODEL_NOT_REGISTERED"},
        )
    decision = gate.evaluate(record)
    if not decision.allowed:
        raise LayoutEngineUnavailableError(
            f"PyMuPDF refuse par le gate de licence : {decision.reason}",
            details={
                "engine": "pymupdf",
                "reason": decision.reason,
                "license": decision.to_public_dict(),
            },
        )

    try:
        import fitz
    except ImportError as exc:
        raise LayoutEngineUnavailableError(
            "PyMuPDF est absent; moteur autonome indisponible.",
            details={"engine": "pymupdf", "dependency": str(exc)},
        ) from exc

    started = time.perf_counter()
    try:
        pdf = fitz.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise PDFExtractionError(
            f"Ouverture du PDF avec PyMuPDF impossible: {type(exc).__name__}: {exc}",
            details={"document_id": document_id},
        ) from exc

    try:
        page_count = len(pdf)
        selected = _select_pages(page_count, pages)
        layout_pages: list[LayoutPage] = []
        for page_number in selected:
            page_started = time.perf_counter()
            page = pdf[page_number - 1]
            blocks = page.get_text("dict").get("blocks", [])
            elements: list[LayoutElement] = []
            warnings: list[str] = []
            for block in blocks:
                block_type = block.get("type")
                bbox = _bbox(block.get("bbox"))
                if block_type == 0:
                    content = "".join(
                        str(span.get("text", ""))
                        for line in block.get("lines", [])
                        for span in line.get("spans", [])
                    ).strip()
                    if content:
                        if len(elements) >= settings.pdf.max_layout_elements_per_page:
                            warnings.append(
                                "LAYOUT_ELEMENTS_TRUNCATED: limite par page atteinte."
                            )
                            break
                        elements.append(
                            LayoutElement(
                                element_id=f"p{page_number}-text-{len(elements) + 1}",
                                type="TEXT",
                                content=content,
                                bbox=bbox,
                                source="pymupdf",
                                reading_order=len(elements),
                            )
                        )
                elif block_type == 1 and bbox is not None:
                    if len(elements) >= settings.pdf.max_layout_elements_per_page:
                        warnings.append(
                            "LAYOUT_ELEMENTS_TRUNCATED: limite par page atteinte."
                        )
                        break
                    elements.append(
                        LayoutElement(
                            element_id=f"p{page_number}-figure-{len(elements) + 1}",
                            type="FIGURE",
                            bbox=bbox,
                            source="pymupdf",
                            reading_order=len(elements),
                            metadata={"image_extension": block.get("ext")},
                        )
                    )
            layout_pages.append(
                LayoutPage(
                    document_id=document_id,
                    page_number=page_number,
                    page_width=round(float(page.rect.width), 2),
                    page_height=round(float(page.rect.height), 2),
                    rotation=int(page.rotation),
                    elements=elements,
                    warnings=warnings,
                    duration_ms=round(
                        (time.perf_counter() - page_started) * 1000.0, 2
                    ),
                )
            )
    finally:
        pdf.close()

    type_counts: dict[str, int] = {}
    for page in layout_pages:
        for element in page.elements:
            type_counts[element.type] = type_counts.get(element.type, 0) + 1
    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "engine": "pymupdf",
        "page_count": page_count,
        "selected_pages": selected,
        "summary": {
            "pages": len(layout_pages),
            "elements": sum(len(page.elements) for page in layout_pages),
            "type_counts": type_counts,
            "pages_with_tables": 0,
            "pages_rtl": 0,
        },
        "pages": [page.model_dump(mode="json") for page in layout_pages],
        "warnings": [
            "PYMUPDF_LAYOUT_LIMITATION: extraction de blocs et géométrie; "
            "pas de détection sémantique de tables."
        ],
        "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _analyze_table_transformer(
    path: str | Path,
    *,
    document_id: str,
    pages: Iterable[int] | None,
    adapter: TableTransformerAdapter,
) -> dict[str, Any]:
    status = adapter.status()
    if not status.available:
        raise LayoutEngineUnavailableError(
            status.message,
            details={
                "engine": "table-transformer",
                "weights_dir": status.weights_dir,
                "automatic_download": False,
                "license": status.license,
                "dependency_licenses": status.dependency_licenses,
                "resource": status.resource,
            },
        )
    try:
        import fitz
        from PIL import Image
    except ImportError as exc:
        raise LayoutEngineUnavailableError(
            "PyMuPDF et Pillow sont requis pour rendre les pages au Table Transformer.",
            details={"engine": "table-transformer", "dependency": str(exc)},
        ) from exc

    try:
        pdf = fitz.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise PDFExtractionError(
            f"Ouverture du PDF pour layout impossible: {type(exc).__name__}: {exc}",
            details={"document_id": document_id},
        ) from exc

    try:
        page_count = len(pdf)
        selected = _select_pages(page_count, pages)
        layout_pages: list[LayoutPage] = []
        for page_number in selected:
            page = pdf[page_number - 1]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
            with Image.open(BytesIO(pixmap.tobytes("png"))) as rendered:
                image = rendered.convert("RGB")
            try:
                detection = adapter.detect(image, page_number=page_number)
            finally:
                image.close()
            scale_x = float(page.rect.width) / image.width
            scale_y = float(page.rect.height) / image.height
            elements = []
            for index, table in enumerate(detection["tables"], start=1):
                x0, y0, x1, y1 = table["bbox"]
                elements.append(
                    LayoutElement(
                        element_id=f"p{page_number}-table-{index}",
                        type="TABLE",
                        bbox=[
                            round(x0 * scale_x, 2),
                            round(y0 * scale_y, 2),
                            round(x1 * scale_x, 2),
                            round(y1 * scale_y, 2),
                        ],
                        source="table-transformer",
                        reading_order=index - 1,
                        metadata={"label": table["label"], "score": table["score"]},
                    )
                )
            layout_pages.append(
                LayoutPage(
                    document_id=document_id,
                    page_number=page_number,
                    page_width=round(float(page.rect.width), 2),
                    page_height=round(float(page.rect.height), 2),
                    elements=elements,
                )
            )
    finally:
        pdf.close()
        adapter.unload()

    table_count = sum(len(page.elements) for page in layout_pages)
    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "engine": "table-transformer",
        "page_count": page_count,
        "selected_pages": selected,
        "summary": {
            "pages": len(layout_pages),
            "elements": table_count,
            "type_counts": {"TABLE": table_count} if table_count else {},
            "pages_with_tables": sum(bool(page.elements) for page in layout_pages),
            "pages_rtl": 0,
        },
        "pages": [page.model_dump(mode="json") for page in layout_pages],
        "warnings": [
            "TABLE_TRANSFORMER_DETECTION_ONLY: les zones sont detectees; "
            "l'extraction des cellules reste disponible via le moteur natif."
        ],
    }


class LayoutAnalyzer:
    def __init__(
        self,
        settings: AppSettings,
        store: DocumentStore,
        table_transformer: TableTransformerAdapter | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.docling = DoclingAdapter(settings)
        self.table_transformer = table_transformer or TableTransformerAdapter(settings)

    def analyze(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None = None,
        engine: str = "native",
    ) -> dict[str, Any]:
        return analyze_layout(
            self.store.document_path(record.id),
            document_id=record.id,
            settings=self.settings,
            pages=pages,
            engine=engine,
            table_transformer=self.table_transformer,
        )

    def run(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None = None,
        engine: str = "native",
    ) -> dict[str, Any]:
        artifact = self.analyze(record, pages=pages, engine=engine)
        self.store.write_artifact(
            record.id,
            "layout",
            artifact,
            metadata={
                "engine": artifact.get("engine"),
                "pages": artifact.get("summary", {}).get("pages"),
                "tables": artifact.get("summary", {}).get("type_counts", {}).get("TABLE", 0),
            },
        )
        return artifact


__all__ = [
    "LayoutAnalyzer",
    "LayoutElement",
    "LayoutPage",
    "analyze_layout",
    "normalize_element_type",
]

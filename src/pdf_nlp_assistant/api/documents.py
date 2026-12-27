"""Phase 06.2 document endpoints.

All endpoints are synchronous functions: FastAPI runs them in its worker
threadpool, so CPU-heavy pdfplumber/Tesseract work never blocks the event loop.
PDF bytes are streamed to a temporary file, validated, then moved to UUID
storage; they are never loaded entirely in memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import (
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidPDFError,
    OCRLanguageMissingError,
    OCRUnavailableError,
)
from pdf_nlp_assistant.modules.m02_extraction.preprocess import PreprocessOptions

router = APIRouter(prefix="/documents", tags=["documents"])

CHUNK_SIZE = 1024 * 1024


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pages: list[int] | None = None
    force: bool = False

    @field_validator("pages")
    @classmethod
    def _valid_pages(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        cleaned: list[int] = []
        for number in value:
            if number < 1:
                raise ValueError("les numeros de page commencent a 1")
            if number not in cleaned:
                cleaned.append(number)
        if not cleaned:
            raise ValueError("la selection de pages ne peut pas etre vide")
        return cleaned


class OcrRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pages: list[int] | None = None
    languages: list[str] = Field(default_factory=lambda: ["fra"])
    dpi: int | None = Field(default=None, ge=72, le=600)
    psm: int = Field(default=3, ge=0, le=13)
    preprocessing: PreprocessOptions = Field(default_factory=PreprocessOptions)
    auto_languages: bool = False
    engine: Literal["tesseract", "paddleocr"] = "tesseract"
    timeout_seconds: float | None = Field(default=None, gt=0, le=3600)

    @field_validator("pages")
    @classmethod
    def _valid_pages(cls, value: list[int] | None) -> list[int] | None:
        return ExtractRequest._valid_pages(value)

    @field_validator("languages")
    @classmethod
    def _non_empty_languages(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("au moins une langue OCR est requise")
        return value


class LayoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pages: list[int] | None = None
    engine: Literal["native", "pymupdf", "docling", "table-transformer"] = "native"

    @field_validator("pages")
    @classmethod
    def _valid_pages(cls, value: list[int] | None) -> list[int] | None:
        return ExtractRequest._valid_pages(value)


class ProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pages: list[int] | None = None
    run_ocr: bool = True
    ocr_languages: list[str] = Field(default_factory=lambda: ["fra"])
    ocr_dpi: int | None = Field(default=None, ge=72, le=600)
    ocr_psm: int = Field(default=3, ge=0, le=13)
    ocr_auto_languages: bool = False
    preprocessing: PreprocessOptions = Field(default_factory=PreprocessOptions)
    layout_engine: Literal["native", "pymupdf", "docling", "table-transformer"] = "native"

    @field_validator("pages")
    @classmethod
    def _valid_pages(cls, value: list[int] | None) -> list[int] | None:
        return ExtractRequest._valid_pages(value)


def _state(request: Request):
    return request.app.state.pdfnlp


def _document_payload(record) -> dict[str, Any]:
    return record.to_public_dict()


def _module_payload(result: ModuleResult, **extra: Any) -> dict[str, Any]:
    return {
        "module_result": result.model_dump(mode="json"),
        **extra,
    }


@router.post("/upload", status_code=201)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    declared_language: str | None = Form(default=None),
) -> JSONResponse:
    state = _state(request)
    settings = state.settings
    max_bytes = settings.limits.max_upload_size_mb * 1024 * 1024
    temporary = state.store.temporary_path()
    size = 0
    try:
        with temporary.open("wb") as handle:
            while True:
                chunk = file.file.read(CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLargeError(
                        f"Fichier trop volumineux: limite "
                        f"{settings.limits.max_upload_size_mb} Mo.",
                        details={
                            "max_upload_size_mb": settings.limits.max_upload_size_mb,
                            "received_bytes": size,
                        },
                    )
                handle.write(chunk)
        if size == 0:
            raise InvalidPDFError("Fichier vide: aucun contenu PDF.")
        record, duplicate, inspection = state.pipeline.ingest(
            temporary,
            original_filename=file.filename,
            declared_language=declared_language,
        )
    finally:
        temporary.unlink(missing_ok=True)
        file.file.close()

    result = ModuleResult.success(
        "PDF_UPLOAD",
        "M01",
        input_reference={"document_id": record.id, "sha256": record.sha256},
        data={
            "document_id": record.id,
            "page_count": record.page_count,
            "duplicate": duplicate,
            "pdf_version": record.pdf_version,
            "metadata": {
                "title": record.title,
                "author": record.author,
                "creation_date": record.creation_date,
                "modification_date": record.modification_date,
            },
        },
        warnings=inspection.metadata_warnings,
        execution_metadata={"real_inference": False, "validator": "pypdf"},
    )
    return JSONResponse(
        status_code=201,
        content=_module_payload(
            result,
            document=_document_payload(record),
            duplicate=duplicate,
            metadata_warnings=inspection.metadata_warnings,
            warnings=inspection.warnings,
        ),
    )


@router.get("")
def list_documents(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    state = _state(request)
    records = state.store.list_documents(limit=limit, offset=offset)
    return {
        "schema_version": "1.0",
        "storage": state.store.storage_summary(),
        "documents": [_document_payload(record) for record in records],
        "count": len(records),
    }


@router.get("/{document_id}")
def get_document(request: Request, document_id: str) -> dict[str, Any]:
    state = _state(request)
    return {
        "schema_version": "1.0",
        "document": _document_payload(state.store.get(document_id)),
        "artifacts": state.store.artifacts(document_id),
        "native_dependencies": state.pipeline.native_dependencies(),
    }


@router.get("/{document_id}/file")
def download_original(request: Request, document_id: str) -> FileResponse:
    state = _state(request)
    record = state.store.get(document_id)
    path = state.store.document_path(document_id)
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=record.original_filename,
    )


@router.get("/{document_id}/text", response_class=PlainTextResponse)
def download_text(request: Request, document_id: str) -> PlainTextResponse:
    state = _state(request)
    record = state.store.get(document_id)
    text = state.pipeline.extracted_text(document_id)
    return PlainTextResponse(
        text,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{Path(record.original_filename).stem}.txt"'
        },
    )


@router.post("/{document_id}/extract")
def extract_document(
    request: Request, document_id: str, payload: ExtractRequest | None = None
) -> dict[str, Any]:
    state = _state(request)
    payload = payload or ExtractRequest()
    artifact = state.pipeline.extract(document_id, pages=payload.pages)
    failed = artifact["summary"]["pages_failed"]
    result = (
        ModuleResult.partial_success(
            "PDF_EXTRACTION",
            "M02",
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "document_type": artifact["document_type"],
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "engine": "pdfplumber"},
        )
        if failed
        else ModuleResult.success(
            "PDF_EXTRACTION",
            "M02",
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "document_type": artifact["document_type"],
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "engine": "pdfplumber"},
        )
    )
    return _module_payload(
        result,
        document=_document_payload(state.store.get(document_id)),
        summary=artifact["summary"],
        document_type=artifact["document_type"],
        pages=[
            {
                "page_number": page["page_number"],
                "char_count": page["char_count"],
                "word_count": page["word_count"],
                "quality": page["quality"],
                "block_count": len(page["blocks"]),
                "error": page["error"],
                "warnings": page["warnings"],
            }
            for page in artifact["pages"]
        ],
        warnings=artifact["warnings"],
    )


@router.post("/{document_id}/ocr")
def ocr_document(
    request: Request, document_id: str, payload: OcrRequest | None = None
) -> dict[str, Any]:
    state = _state(request)
    payload = payload or OcrRequest()
    artifact = state.pipeline.ocr_pages(
        document_id,
        pages=payload.pages,
        languages=payload.languages,
        dpi=payload.dpi,
        preprocessing=payload.preprocessing,
        psm=payload.psm,
        auto_languages=payload.auto_languages,
        timeout_seconds=payload.timeout_seconds,
        engine=payload.engine,
    )
    processed = artifact["summary"]["pages_processed"]
    failed = artifact["summary"]["pages_failed"]
    if processed == 0:
        result = ModuleResult.skipped(
            "OCR",
            "M02",
            data={"document_id": document_id, "summary": artifact["summary"]},
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "engine": payload.engine},
        )
    elif failed:
        result = ModuleResult.partial_success(
            "OCR",
            "M02",
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "languages": artifact["languages"],
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": True, "engine": payload.engine},
        )
    else:
        result = ModuleResult.success(
            "OCR",
            "M02",
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "languages": artifact["languages"],
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": True, "engine": payload.engine},
        )
    return _module_payload(
        result,
        document=_document_payload(state.store.get(document_id)),
        engine=artifact.get("engine"),
        engine_version=artifact.get("engine_version"),
        languages=artifact.get("languages"),
        parameters=artifact.get("parameters"),
        summary=artifact["summary"],
        pages=[
            {
                "page_number": page["page_number"],
                "status": page["status"],
                "languages": page["languages"],
                "char_count": page["char_count"],
                "word_count": page["word_count"],
                "engine_confidence_mean": page["engine_confidence_mean"],
                "duration_ms": page["duration_ms"],
                "error": page["error"],
                "warnings": page["warnings"],
            }
            for page in artifact.get("pages", [])
        ],
        warnings=artifact["warnings"],
    )


@router.post("/{document_id}/layout")
def layout_document(
    request: Request, document_id: str, payload: LayoutRequest | None = None
) -> dict[str, Any]:
    state = _state(request)
    payload = payload or LayoutRequest()
    artifact = state.pipeline.layout_pages(
        document_id, pages=payload.pages, engine=payload.engine
    )
    result = ModuleResult.success(
        "LAYOUT_EXTRACTION",
        "M03",
        data={
            "document_id": document_id,
            "summary": artifact["summary"],
            "engine": artifact["engine"],
        },
        warnings=artifact["warnings"],
        execution_metadata={
            "real_inference": artifact["engine"] in {"docling", "table-transformer"},
            "engine": artifact["engine"],
        },
    )
    return _module_payload(
        result,
        document=_document_payload(state.store.get(document_id)),
        engine=artifact["engine"],
        summary=artifact["summary"],
        pages=[
            {
                "page_number": page["page_number"],
                "page_width": page["page_width"],
                "page_height": page["page_height"],
                "reading_direction": page["reading_direction"],
                "element_count": len(page["elements"]),
                "type_counts": _type_counts(page["elements"]),
                "warnings": page["warnings"],
            }
            for page in artifact["pages"]
        ],
        warnings=artifact["warnings"],
    )


def _type_counts(elements: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for element in elements:
        key = str(element.get("type", "UNKNOWN"))
        counts[key] = counts.get(key, 0) + 1
    return counts


@router.post("/{document_id}/process")
def process_document(
    request: Request, document_id: str, payload: ProcessRequest | None = None
) -> dict[str, Any]:
    state = _state(request)
    payload = payload or ProcessRequest()
    extraction = state.pipeline.extract(document_id, pages=payload.pages)
    ocr_artifact: dict[str, Any] | None = None
    ocr_warning: str | None = None
    if payload.run_ocr:
        try:
            ocr_artifact = state.pipeline.ocr_pages(
                document_id,
                pages=payload.pages,
                languages=payload.ocr_languages,
                dpi=payload.ocr_dpi,
                preprocessing=payload.preprocessing,
                psm=payload.ocr_psm,
                auto_languages=payload.ocr_auto_languages,
            )
            state.pipeline.integrate_ocr(document_id)
        except (OCRUnavailableError, OCRLanguageMissingError) as exc:
            ocr_warning = f"{exc.code}: {exc.message}"
    layout = state.pipeline.layout_pages(
        document_id, pages=payload.pages, engine=payload.layout_engine
    )
    result = state.pipeline.document_result(document_id)
    warnings = list(extraction["warnings"]) + list(layout["warnings"])
    if ocr_warning:
        warnings.append(ocr_warning)
    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "document": _document_payload(state.store.get(document_id)),
        "extraction": extraction["summary"],
        "document_type": extraction["document_type"],
        "ocr": (ocr_artifact or {}).get("summary"),
        "layout": layout["summary"],
        "result": result,
        "warnings": sorted(set(warnings)),
    }


@router.get("/{document_id}/pages")
def list_pages(request: Request, document_id: str) -> dict[str, Any]:
    state = _state(request)
    record = state.store.get(document_id)
    extraction = state.store.read_artifact(document_id, "extraction")
    if extraction is None:
        raise DocumentNotFoundError(document_id)
    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "page_count": record.page_count,
        "pages": [
            {
                "page_number": page["page_number"],
                "char_count": page["char_count"],
                "word_count": page["word_count"],
                "quality": page["quality"],
                "needs_ocr": page["quality"].get("needs_ocr", False),
                "error": page["error"],
            }
            for page in extraction.get("pages", [])
        ],
    }


@router.get("/{document_id}/pages/{page_number}")
def get_page(request: Request, document_id: str, page_number: int) -> dict[str, Any]:
    state = _state(request)
    return state.pipeline.page(document_id, page_number)


@router.delete("/{document_id}")
def delete_document(request: Request, document_id: str) -> dict[str, Any]:
    state = _state(request)
    return state.pipeline.delete(document_id)


__all__ = ["router"]

"""End-to-end Phase 06.2 pipeline built on the Phase 06.1 foundation.

The API calls these methods directly. The orchestrator executors are thin
adapters over the same methods, so planning and execution cannot diverge.

Only M01/M02/M03 are real. Later modules remain explicit placeholders from the
foundation and are never presented as working NLP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from pdf_nlp_assistant.contracts.module_result import ModuleResult, ModuleStatus
from pdf_nlp_assistant.core.errors import (
    DocumentNotFoundError,
    OCRLanguageMissingError,
    OCRUnavailableError,
    PdfNlpError,
)
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.modules.m01_ingestion.ingestion import PdfInspection, ingest_pdf, inspect_pdf
from pdf_nlp_assistant.modules.m02_extraction.native import NativeExtractor
from pdf_nlp_assistant.modules.m02_extraction.ocr import OcrEngine, detect_paddleocr
from pdf_nlp_assistant.modules.m02_extraction.preprocess import PreprocessOptions
from pdf_nlp_assistant.modules.m03_layout.docling_adapter import DoclingAdapter
from pdf_nlp_assistant.modules.m03_layout.layoutlmv3_adapter import LayoutLMv3Adapter
from pdf_nlp_assistant.modules.m03_layout.layout import LayoutAnalyzer
from pdf_nlp_assistant.modules.m03_layout.table_transformer import TableTransformerAdapter
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.storage.files import DocumentRecord, DocumentStore

logger = get_logger("pipeline")


class PdfPipeline:
    def __init__(
        self,
        settings: AppSettings,
        store: DocumentStore,
        *,
        ocr_engine: OcrEngine | None = None,
        registry: ModelRegistry | None = None,
        gate: LicenseGate | None = None,
        resources: ResourceManager | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.native = NativeExtractor(settings, store)
        self.ocr = ocr_engine or OcrEngine(settings, store)
        self.table_transformer = TableTransformerAdapter(
            settings, registry=registry, gate=gate, resources=resources
        )
        self.layout = LayoutAnalyzer(settings, store, self.table_transformer)
        self.docling = DoclingAdapter(settings)
        self.layoutlmv3 = LayoutLMv3Adapter(settings)

    # -- M01 ----------------------------------------------------------
    def ingest(
        self,
        temp_path: str | Path,
        *,
        original_filename: str | None,
        declared_language: str | None = None,
    ) -> tuple[DocumentRecord, bool, PdfInspection]:
        return ingest_pdf(
            temp_path,
            original_filename=original_filename,
            settings=self.settings,
            store=self.store,
            declared_language=declared_language,
        )

    def inspect(self, document_id: str) -> PdfInspection:
        record = self.store.get(document_id)
        return inspect_pdf(
            self.store.document_path(record.id),
            original_filename=record.original_filename,
            settings=self.settings,
        )

    def metadata(self, document_id: str) -> dict[str, Any]:
        record = self.store.get(document_id)
        return {
            "document": record.to_public_dict(),
            "artifacts": self.store.artifacts(record.id),
            "native_dependencies": self.native_dependencies(),
        }

    def native_dependencies(self) -> dict[str, Any]:
        status = self.ocr.status()
        docling = self.docling.status().model_dump(mode="json")
        table_transformer = self.table_transformer.status().model_dump(mode="json")
        layoutlmv3 = self.layoutlmv3.status()
        return {
            "tesseract": status.to_public_dict(),
            "paddleocr": detect_paddleocr().to_public_dict(),
            "docling": docling,
            "table_transformer": table_transformer,
            "layoutlmv3": layoutlmv3,
        }

    # -- M02 extraction ----------------------------------------------
    def extract(
        self,
        document_id: str,
        *,
        pages: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        record = self.store.get(document_id)
        artifact = self.native.run(record, pages=pages)
        status = "SUCCESS"
        if artifact["summary"]["pages_failed"]:
            status = "PARTIAL_SUCCESS"
        self.store.mark_status(document_id, "extraction_status", status.lower())
        self.store.mark_status(document_id, "status", "extracted")
        return artifact

    def detect_scanned(
        self, document_id: str, *, artifact: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        extraction = artifact or self.store.read_artifact(document_id, "extraction")
        if extraction is None:
            extraction = self.extract(document_id)
        return {
            "schema_version": "1.0",
            "document_id": document_id,
            "document_type": extraction.get("document_type", {}),
            "summary": extraction.get("summary", {}),
            "pages_needing_ocr": extraction.get("summary", {}).get("pages_needing_ocr", []),
            "warnings": extraction.get("warnings", []),
        }

    def ocr_pages(
        self,
        document_id: str,
        *,
        pages: Iterable[int] | None = None,
        languages: Iterable[str] | None = None,
        dpi: int | None = None,
        preprocessing: PreprocessOptions | dict[str, Any] | None = None,
        psm: int = 3,
        auto_languages: bool = False,
        timeout_seconds: float | None = None,
        engine: str = "tesseract",
    ) -> dict[str, Any]:
        record = self.store.get(document_id)
        options = (
            preprocessing
            if isinstance(preprocessing, PreprocessOptions)
            else PreprocessOptions.model_validate(preprocessing or {})
        )
        artifact = self.ocr.run(
            record,
            pages=pages,
            languages=languages,
            dpi=dpi,
            preprocessing=options,
            psm=psm,
            auto_languages=auto_languages,
            timeout_seconds=timeout_seconds,
            engine=engine,
        )
        failed = artifact.get("summary", {}).get("pages_failed", 0)
        processed = artifact.get("summary", {}).get("pages_processed", 0)
        status = "success" if not failed and processed else ("partial_success" if processed else "skipped")
        self.store.mark_status(document_id, "ocr_status", status)
        if processed:
            self.store.mark_status(document_id, "status", "ocr_processed")
        return artifact

    def integrate_ocr(self, document_id: str) -> dict[str, Any]:
        record = self.store.get(document_id)
        return self.ocr.integrate(record)

    # -- M03 layout ---------------------------------------------------
    def layout_pages(
        self,
        document_id: str,
        *,
        pages: Iterable[int] | None = None,
        engine: str = "native",
    ) -> dict[str, Any]:
        record = self.store.get(document_id)
        artifact = self.layout.run(record, pages=pages, engine=engine)
        failed = any(
            warning.startswith("PAGE_LAYOUT_FAILED")
            for page in artifact.get("pages", [])
            for warning in page.get("warnings", [])
        )
        self.store.mark_status(
            document_id, "layout_status", "partial_success" if failed else "success"
        )
        self.store.mark_status(document_id, "status", "layout_extracted")
        return artifact

    # -- aggregate result --------------------------------------------
    def document_result(self, document_id: str) -> dict[str, Any]:
        record = self.store.get(document_id)
        extraction = self.store.read_artifact(document_id, "extraction")
        ocr = self.store.read_artifact(document_id, "ocr")
        layout = self.store.read_artifact(document_id, "layout")
        pages: list[dict[str, Any]] = []
        if extraction:
            layout_by_page = {
                int(page["page_number"]): page
                for page in (layout or {}).get("pages", [])
            }
            ocr_by_page = {
                int(page["page_number"]): page
                for page in (ocr or {}).get("pages", [])
            }
            for page in extraction.get("pages", []):
                number = int(page.get("page_number", 0))
                pages.append(
                    {
                        "page_number": number,
                        "extraction_method": page.get("extraction_method"),
                        "quality": page.get("quality", {}).get("label"),
                        "needs_ocr": page.get("quality", {}).get("needs_ocr", False),
                        "char_count": page.get("char_count", 0),
                        "word_count": page.get("word_count", 0),
                        "has_layout": number in layout_by_page,
                        "has_ocr": number in ocr_by_page,
                        "error": page.get("error"),
                        "warnings": page.get("warnings", []),
                    }
                )
        warnings: list[str] = []
        if extraction is None:
            warnings.append("EXTRACTION_MISSING: executez l'extraction native.")
        if extraction and extraction.get("summary", {}).get("pages_needing_ocr"):
            if ocr is None:
                warnings.append(
                    "OCR_NOT_RUN: pages sans couche texte detectees; resultat partiel."
                )
            elif ocr.get("summary", {}).get("pages_failed"):
                warnings.append("OCR_PARTIAL: certaines pages OCR ont echoue.")
        if layout is None and extraction is not None:
            warnings.append("LAYOUT_NOT_RUN: structure non analysee.")
        artifact = {
            "schema_version": "1.0",
            "document_id": document_id,
            "document": record.to_public_dict(),
            "artifacts": self.store.artifacts(document_id),
            "document_type": (extraction or {}).get("document_type", {}),
            "summary": {
                "page_count": record.page_count,
                "pages": pages,
                "extraction_pages": len((extraction or {}).get("pages", [])),
                "ocr_pages": len((ocr or {}).get("pages", [])),
                "layout_pages": len((layout or {}).get("pages", [])),
                "tables": (layout or {}).get("summary", {}).get("type_counts", {}).get("TABLE", 0),
                "pages_with_errors": sum(1 for page in pages if page.get("error")),
                "partial": bool(warnings),
            },
            "warnings": warnings,
        }
        self.store.write_artifact(
            document_id,
            "document",
            artifact,
            metadata={"partial": artifact["summary"]["partial"]},
        )
        self.store.mark_status(
            document_id,
            "status",
            "partial" if warnings else "processed",
        )
        return artifact

    # -- page retrieval ----------------------------------------------
    def page(self, document_id: str, page_number: int) -> dict[str, Any]:
        record = self.store.get(document_id)
        if page_number < 1 or page_number > record.page_count:
            raise DocumentNotFoundError(f"{document_id}/pages/{page_number}")
        extraction = self.store.read_artifact(document_id, "extraction") or {}
        ocr = self.store.read_artifact(document_id, "ocr") or {}
        layout = self.store.read_artifact(document_id, "layout") or {}
        native_page = next(
            (
                page
                for page in extraction.get("pages", [])
                if int(page.get("page_number", 0)) == page_number
            ),
            None,
        )
        ocr_page = next(
            (
                page
                for page in ocr.get("pages", [])
                if int(page.get("page_number", 0)) == page_number
            ),
            None,
        )
        layout_page = next(
            (
                page
                for page in layout.get("pages", [])
                if int(page.get("page_number", 0)) == page_number
            ),
            None,
        )
        if native_page is None and ocr_page is None and layout_page is None:
            raise DocumentNotFoundError(f"{document_id}/pages/{page_number}")
        warnings: list[str] = []
        if native_page:
            warnings.extend(native_page.get("warnings", []))
        if ocr_page:
            warnings.extend(ocr_page.get("warnings", []))
        if layout_page:
            warnings.extend(layout_page.get("warnings", []))
        return {
            "schema_version": "1.0",
            "document_id": document_id,
            "page_number": page_number,
            "page_count": record.page_count,
            "extraction": native_page,
            "ocr": ocr_page,
            "layout": layout_page,
            "text": (native_page or {}).get("text", ""),
            "warnings": sorted(set(warnings)),
        }

    def extracted_text(self, document_id: str) -> str:
        extraction = self.store.read_artifact(document_id, "extraction")
        if extraction is None:
            raise DocumentNotFoundError(document_id)
        parts: list[str] = []
        for page in extraction.get("pages", []):
            parts.append(f"--- Page {page.get('page_number')} ---\n{page.get('text', '')}")
        return "\n\n".join(parts)

    def delete(self, document_id: str) -> dict[str, Any]:
        return self.store.delete_document(document_id)


# ---------------------------------------------------------------------------
# Orchestrator executors
# ---------------------------------------------------------------------------
def _document_id(context: dict[str, Any]) -> str | None:
    value = context.get("document_id")
    return str(value) if value else None


def _missing_context(task) -> ModuleResult:
    return ModuleResult.skipped(
        task_id=task.name,
        module_name=task.module,
        warnings=[
            "DOCUMENT_CONTEXT_MISSING: aucun document_id dans le contexte; "
            "cette tache PDF ne s'execute pas en planification."
        ],
        execution_metadata={"placeholder": False, "real_inference": False},
    )


def build_pdf_executors(pipeline: PdfPipeline) -> dict[str, Callable[..., ModuleResult]]:
    """Real executors for M01/M02/M03 tasks."""

    def uploaded(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        record = pipeline.store.get(document_id)
        return ModuleResult.success(
            task.name,
            task.module,
            input_reference={"document_id": document_id, "sha256": record.sha256},
            data={"document_id": document_id, "page_count": record.page_count, "already_uploaded": True},
            execution_metadata={"real_inference": False, "source": "validated_document_store"},
        )

    def validation(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        inspection = pipeline.inspect(document_id)
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "page_count": inspection.page_count,
                "pdf_version": inspection.pdf_version,
                "encrypted": inspection.is_encrypted,
                "metadata": inspection.metadata,
            },
            warnings=inspection.warnings,
            execution_metadata={"real_inference": False, "validator": "pypdf"},
        )

    def metadata(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        payload = pipeline.metadata(document_id)
        return ModuleResult.success(
            task.name,
            task.module,
            data=payload,
            warnings=payload["document"].get("metadata_warnings", []),
            execution_metadata={"real_inference": False},
        )

    def page_analysis(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        record = pipeline.store.get(document_id)
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "page_count": record.page_count,
                "selected_pages": context.get("pages") or list(range(1, record.page_count + 1)),
            },
            execution_metadata={"real_inference": False},
        )

    def extraction(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.extract(document_id, pages=context.get("pages"))
        failed = artifact["summary"]["pages_failed"]
        return (
            ModuleResult.partial_success(
                task.name,
                task.module,
                data={
                    "document_id": document_id,
                    "summary": artifact["summary"],
                    "document_type": artifact["document_type"],
                    "artifact": "extraction",
                },
                warnings=artifact["warnings"],
                execution_metadata={"real_inference": False, "engine": "pdfplumber"},
            )
            if failed
            else ModuleResult.success(
                task.name,
                task.module,
                data={
                    "document_id": document_id,
                    "summary": artifact["summary"],
                    "document_type": artifact["document_type"],
                    "artifact": "extraction",
                },
                warnings=artifact["warnings"],
                execution_metadata={"real_inference": False, "engine": "pdfplumber"},
            )
        )

    def native_text(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.store.read_artifact(document_id, "extraction")
        if artifact is None:
            artifact = pipeline.extract(document_id, pages=context.get("pages"))
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "document_type": artifact["document_type"],
                "artifact": "extraction",
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "alias_of": "PDF_EXTRACTION"},
        )

    def scanned(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        payload = pipeline.detect_scanned(document_id)
        return ModuleResult.success(
            task.name,
            task.module,
            data=payload,
            warnings=payload["warnings"],
            execution_metadata={"real_inference": False, "method": "page_quality_heuristic"},
        )

    def ocr(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        try:
            artifact = pipeline.ocr_pages(
                document_id,
                pages=context.get("pages"),
                languages=context.get("ocr_languages"),
                dpi=context.get("ocr_dpi"),
                preprocessing=context.get("ocr_preprocessing"),
                psm=int(context.get("ocr_psm", 3)),
                auto_languages=bool(context.get("ocr_auto_languages", False)),
                timeout_seconds=context.get("ocr_timeout_seconds"),
            )
        except (OCRUnavailableError, OCRLanguageMissingError) as exc:
            return ModuleResult.skipped(
                task.name,
                task.module,
                warnings=[f"{exc.code}: {exc.message}"],
                execution_metadata={
                    "real_inference": False,
                    "refusal_code": exc.code,
                    "details": exc.details,
                },
            )
        processed = artifact["summary"]["pages_processed"]
        failed = artifact["summary"]["pages_failed"]
        if not processed:
            return ModuleResult.skipped(
                task.name,
                task.module,
                warnings=artifact["warnings"],
                data={"document_id": document_id, "summary": artifact["summary"]},
                execution_metadata={"real_inference": False, "engine": "tesseract"},
            )
        return (
            ModuleResult.partial_success(
                task.name,
                task.module,
                data={
                    "document_id": document_id,
                    "summary": artifact["summary"],
                    "languages": artifact["languages"],
                    "artifact": "ocr",
                },
                warnings=artifact["warnings"],
                execution_metadata={"real_inference": True, "engine": "tesseract"},
            )
            if failed
            else ModuleResult.success(
                task.name,
                task.module,
                data={
                    "document_id": document_id,
                    "summary": artifact["summary"],
                    "languages": artifact["languages"],
                    "artifact": "ocr",
                },
                warnings=artifact["warnings"],
                execution_metadata={"real_inference": True, "engine": "tesseract"},
            )
        )

    def integration(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.integrate_ocr(document_id)
        integrated = artifact.get("ocr_integration", {}).get("pages_integrated", 0)
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "pages_integrated": integrated,
                "native_text_preserved": True,
            },
            warnings=[] if integrated else ["NO_OCR_PAGE_TO_INTEGRATE"],
            execution_metadata={"real_inference": False},
        )

    def layout(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.layout_pages(
            document_id,
            pages=context.get("pages"),
            engine=str(context.get("layout_engine", "native")),
        )
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "artifact": "layout",
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "engine": "pdfplumber_heuristics"},
        )

    def layout_alias(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.store.read_artifact(document_id, "layout")
        if artifact is None:
            artifact = pipeline.layout_pages(
                document_id,
                pages=context.get("pages"),
                engine=str(context.get("layout_engine", "native")),
            )
        return ModuleResult.success(
            task.name,
            task.module,
            data={
                "document_id": document_id,
                "summary": artifact["summary"],
                "artifact": "layout",
            },
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "alias_of": "LAYOUT_EXTRACTION"},
        )

    def document_result(task, context):
        document_id = _document_id(context)
        if not document_id:
            return _missing_context(task)
        artifact = pipeline.document_result(document_id)
        status = (
            ModuleResult.partial_success
            if artifact["summary"]["partial"]
            else ModuleResult.success
        )
        return status(
            task.name,
            task.module,
            data=artifact,
            warnings=artifact["warnings"],
            execution_metadata={"real_inference": False, "artifact": "document"},
        )

    return {
        "PDF_UPLOAD": uploaded,
        "PDF_VALIDATION": validation,
        "PDF_METADATA": metadata,
        "PDF_PAGE_ANALYSIS": page_analysis,
        "PDF_EXTRACTION": extraction,
        "NATIVE_TEXT_EXTRACTION": native_text,
        "SCANNED_PAGE_DETECTION": scanned,
        "OCR": ocr,
        "OCR_TEXT_INTEGRATION": integration,
        "LAYOUT_EXTRACTION": layout,
        "PDF_LAYOUT": layout_alias,
        "DOCUMENT_RESULT": document_result,
    }


__all__ = ["PdfPipeline", "build_pdf_executors"]

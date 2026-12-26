"""Typed error hierarchy shared by every layer of the application."""

from __future__ import annotations

from typing import Any


class PdfNlpError(Exception):
    """Base class for every application error.

    Each subclass carries a stable machine readable ``code`` and an HTTP
    status so the API layer can translate errors without string matching.
    """

    code: str = "INTERNAL_ERROR"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class ConfigurationError(PdfNlpError):
    code = "CONFIGURATION_ERROR"
    http_status = 500


class ModelNotFoundError(PdfNlpError):
    code = "MODEL_NOT_FOUND"
    http_status = 404

    def __init__(self, model_id: str) -> None:
        super().__init__(
            f"Modele inconnu dans le registre: {model_id!r}",
            details={"model_id": model_id},
        )


class LicenseRestrictionError(PdfNlpError):
    code = "LICENSE_RESTRICTION"
    http_status = 403

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class ResourceUnavailableError(PdfNlpError):
    code = "RESOURCE_UNAVAILABLE"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class TaskDependencyError(PdfNlpError):
    code = "TASK_DEPENDENCY_ERROR"
    http_status = 422

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class ModuleExecutionError(PdfNlpError):
    code = "MODULE_EXECUTION_ERROR"
    http_status = 500


class CapabilityUnavailableError(ModuleExecutionError):
    """Raised when a capability is deliberately refused (TTS, constituency)."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)
        self.code = code


# ---------------------------------------------------------------------------
# Phase 06.2 - PDF processing errors
# ---------------------------------------------------------------------------
class DocumentNotFoundError(PdfNlpError):
    code = "DOCUMENT_NOT_FOUND"
    http_status = 404

    def __init__(self, document_id: str) -> None:
        super().__init__(
            f"Document inconnu: {document_id!r}",
            details={"document_id": document_id},
        )


class InvalidPDFError(PdfNlpError):
    code = "INVALID_PDF"
    http_status = 400


class CorruptedPDFError(PdfNlpError):
    code = "PDF_CORRUPT"
    http_status = 422


class EncryptedPDFError(PdfNlpError):
    code = "PDF_ENCRYPTED"
    http_status = 422

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details={"encrypted": True, **(details or {})})


class FileTooLargeError(PdfNlpError):
    code = "PDF_TOO_LARGE"
    http_status = 413


class PageLimitExceededError(PdfNlpError):
    code = "PDF_TOO_MANY_PAGES"
    http_status = 422


class PDFExtractionError(PdfNlpError):
    code = "PDF_EXTRACTION_ERROR"
    http_status = 500


class OCRUnavailableError(PdfNlpError):
    code = "OCR_UNAVAILABLE"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class OCRLanguageMissingError(PdfNlpError):
    code = "OCR_LANG_MISSING"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class LayoutEngineUnavailableError(PdfNlpError):
    code = "LAYOUT_ENGINE_UNAVAILABLE"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class ProcessingTimeoutError(PdfNlpError):
    code = "PROCESSING_TIMEOUT"
    http_status = 504


class InsufficientMemoryError(PdfNlpError):
    code = "INSUFFICIENT_MEMORY"
    http_status = 503


# ---------------------------------------------------------------------------
# Phase 06.3 - linguistic analysis errors
# ---------------------------------------------------------------------------
class LinguisticInputError(PdfNlpError):
    code = "LINGUISTIC_INVALID_INPUT"
    http_status = 400


class TextTooLongError(PdfNlpError):
    code = "TEXT_TOO_LONG"
    http_status = 413

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class UnsupportedLanguageError(PdfNlpError):
    code = "LANGUAGE_UNSUPPORTED"
    http_status = 422

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class ModelWeightsMissingError(PdfNlpError):
    code = "MODEL_WEIGHTS_MISSING"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class LinguisticResourceMissingError(PdfNlpError):
    code = "LINGUISTIC_RESOURCE_MISSING"
    http_status = 503

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


class LinguisticExecutionError(PdfNlpError):
    code = "LINGUISTIC_EXECUTION_ERROR"
    http_status = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)


__all__ = [
    "PdfNlpError",
    "ConfigurationError",
    "ModelNotFoundError",
    "LicenseRestrictionError",
    "ResourceUnavailableError",
    "TaskDependencyError",
    "ModuleExecutionError",
    "CapabilityUnavailableError",
    "DocumentNotFoundError",
    "InvalidPDFError",
    "CorruptedPDFError",
    "EncryptedPDFError",
    "FileTooLargeError",
    "PageLimitExceededError",
    "PDFExtractionError",
    "OCRUnavailableError",
    "OCRLanguageMissingError",
    "LayoutEngineUnavailableError",
    "ProcessingTimeoutError",
    "InsufficientMemoryError",
    "LinguisticInputError",
    "TextTooLongError",
    "UnsupportedLanguageError",
    "ModelWeightsMissingError",
    "LinguisticResourceMissingError",
    "LinguisticExecutionError",
]

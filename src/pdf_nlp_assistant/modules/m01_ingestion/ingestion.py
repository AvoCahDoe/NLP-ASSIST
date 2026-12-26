"""M01 - real PDF validation and metadata extraction.

Validation never trusts the extension alone. It checks:

1. the ``.pdf`` extension (fast rejection of obvious mistakes);
2. the ``%PDF-`` signature within the first 1024 bytes;
3. the real document structure with ``pypdf``;
4. encryption state;
5. page count and configured limits.

PDF metadata is reported as untrusted: it is parsed defensively, bounded in
length and any inconsistency becomes a warning instead of an exception.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from pdf_nlp_assistant.core.errors import (
    CorruptedPDFError,
    EncryptedPDFError,
    FileTooLargeError,
    InvalidPDFError,
    PageLimitExceededError,
)
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.storage.files import DocumentRecord, DocumentStore, safe_filename

logger = get_logger("m01_ingestion")

_PDF_SIGNATURE = b"%PDF-"
_PDF_DATE_RE = re.compile(
    r"^(?:D:)?(?P<year>\d{4})(?P<month>\d{2})?(?P<day>\d{2})?"
    r"(?P<hour>\d{2})?(?P<minute>\d{2})?(?P<second>\d{2})?"
)


class PdfInspection(BaseModel):
    """Result of the real validation/metadata pass."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    size_bytes: int
    page_count: int
    pdf_version: str | None = None
    is_encrypted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    metadata_warnings: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _parse_pdf_date(value: Any) -> str | None:
    """Convert a PDF date (``D:20240131120000+01'00'``) to ISO-8601."""

    if value is None:
        return None
    text = str(value).strip()
    match = _PDF_DATE_RE.match(text)
    if not match:
        return None
    values = []
    for key, default in (
        ("year", 1970),
        ("month", 1),
        ("day", 1),
        ("hour", 0),
        ("minute", 0),
        ("second", 0),
    ):
        raw = match.group(key)
        values.append(int(raw) if raw else default)
    try:
        parsed = datetime(*values[:3], *values[3:], tzinfo=timezone.utc)
    except ValueError:
        return None
    return parsed.isoformat()


def _metadata_value(metadata: Any, key: str) -> str | None:
    if metadata is None:
        return None
    try:
        value = metadata.get(key)
    except (AttributeError, TypeError):
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _read_metadata(reader: PdfReader) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    metadata: dict[str, Any] = {}
    try:
        raw = reader.metadata
    except Exception as exc:  # noqa: BLE001 - metadata is untrusted
        return {}, [f"METADATA_UNREADABLE: {type(exc).__name__}: {exc}"]

    if raw is None:
        warnings.append("METADATA_ABSENT: aucune metadonnee PDF declaree.")
        return metadata, warnings

    title = _metadata_value(raw, "/Title")
    author = _metadata_value(raw, "/Author")
    creation = _metadata_value(raw, "/CreationDate")
    modification = _metadata_value(raw, "/ModDate")
    if title:
        metadata["title"] = title[:500]
    if author:
        metadata["author"] = author[:500]
    if creation:
        metadata["creation_date"] = _parse_pdf_date(creation) or creation[:100]
        if metadata["creation_date"] == creation[:100]:
            warnings.append("METADATA_DATE_UNPARSED: CreationDate non standard.")
    if modification:
        metadata["modification_date"] = _parse_pdf_date(modification) or modification[:100]
    if not any(metadata.get(key) for key in ("title", "author")):
        warnings.append(
            "METADATA_INCOMPLETE: titre et auteur absents; les metadonnees PDF "
            "ne sont pas une source fiable a 100%."
        )
    return metadata, warnings


def inspect_pdf(
    path: str | Path,
    *,
    original_filename: str | None = None,
    settings: AppSettings,
) -> PdfInspection:
    """Validate a real PDF file and extract its metadata.

    Raises:
        InvalidPDFError: wrong extension, empty file, missing signature.
        FileTooLargeError: configured size limit exceeded.
        EncryptedPDFError: encrypted document (unless allowed).
        CorruptedPDFError: unreadable structure.
        PageLimitExceededError: configured page limit exceeded.
    """

    source = Path(path)
    raw_name = str(original_filename or source.name)
    if Path(raw_name).suffix.lower() != ".pdf":
        raise InvalidPDFError(
            "Extension refusee: seul le format .pdf est accepte.",
            details={"filename": raw_name, "expected": ".pdf"},
        )
    filename = safe_filename(raw_name)

    try:
        size_bytes = source.stat().st_size
    except OSError as exc:
        raise InvalidPDFError(
            f"Fichier illisible: {exc}", details={"filename": filename}
        ) from exc

    if size_bytes == 0:
        raise InvalidPDFError(
            "Fichier vide: aucun contenu PDF.", details={"filename": filename}
        )

    max_bytes = settings.limits.max_upload_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"Fichier trop volumineux: {size_bytes} octets > "
            f"{settings.limits.max_upload_size_mb} Mo.",
            details={
                "size_bytes": size_bytes,
                "max_size_bytes": max_bytes,
                "max_upload_size_mb": settings.limits.max_upload_size_mb,
            },
        )

    try:
        with source.open("rb") as handle:
            header = handle.read(1024)
    except OSError as exc:  # pragma: no cover - defensive
        raise InvalidPDFError(f"Lecture impossible: {exc}") from exc

    if _PDF_SIGNATURE not in header:
        raise InvalidPDFError(
            "Signature PDF absente: le fichier n'est pas un PDF valide "
            "(l'extension seule ne suffit pas).",
            details={"filename": filename, "signature_expected": "%PDF-"},
        )

    warnings: list[str] = []
    try:
        reader = PdfReader(str(source), strict=False)
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise CorruptedPDFError(
            f"Structure PDF illisible: {type(exc).__name__}: {exc}",
            details={"filename": filename},
        ) from exc

    is_encrypted = bool(reader.is_encrypted)
    if is_encrypted:
        if not settings.pdf.allow_encrypted:
            raise EncryptedPDFError(
                "PDF chiffre: le dechiffrement n'est pas autorise par la "
                "configuration (pdf.allow_encrypted=false).",
                details={"filename": filename},
            )
        try:
            # Accept only documents openable with an empty user password.
            result = reader.decrypt("")
        except Exception as exc:  # noqa: BLE001 - encryption backends vary
            raise EncryptedPDFError(
                f"PDF chiffre non dechiffrable: {type(exc).__name__}",
                details={"filename": filename},
            ) from exc
        if not result:
            raise EncryptedPDFError(
                "PDF chiffre protege par mot de passe: dechiffrement impossible.",
                details={"filename": filename},
            )
        warnings.append("PDF_ENCRYPTED_EMPTY_PASSWORD: document dechiffre avec un mot de passe vide.")
        # Keep the original encrypted flag: the document is still encrypted at rest.

    try:
        page_count = len(reader.pages)
    except (PdfReadError, FileNotDecryptedError, ValueError, KeyError) as exc:
        raise CorruptedPDFError(
            f"Arbre de pages illisible: {type(exc).__name__}: {exc}",
            details={"filename": filename},
        ) from exc

    if page_count <= 0:
        raise CorruptedPDFError(
            "PDF sans page: document invalide.", details={"filename": filename}
        )
    if page_count > settings.limits.max_pages:
        raise PageLimitExceededError(
            f"PDF trop long: {page_count} pages > {settings.limits.max_pages}.",
            details={
                "page_count": page_count,
                "max_pages": settings.limits.max_pages,
            },
        )

    metadata, metadata_warnings = _read_metadata(reader)
    warnings.extend(metadata_warnings)

    pdf_header = getattr(reader, "pdf_header", None)
    pdf_version = None
    if pdf_header:
        pdf_version = str(pdf_header).replace("%PDF-", "").strip() or None

    logger.info(
        "PDF valide: %s (%s pages, %s octets, chiffre=%s)",
        filename,
        page_count,
        size_bytes,
        is_encrypted,
    )
    return PdfInspection(
        filename=filename,
        size_bytes=size_bytes,
        page_count=page_count,
        pdf_version=pdf_version,
        is_encrypted=is_encrypted,
        metadata=metadata,
        metadata_warnings=metadata_warnings,
        warnings=warnings,
    )


def ingest_pdf(
    path: str | Path,
    *,
    original_filename: str | None,
    settings: AppSettings,
    store: DocumentStore,
    declared_language: str | None = None,
) -> tuple[DocumentRecord, bool, PdfInspection]:
    """Validate then persist a PDF; returns ``(record, duplicate, inspection)``."""

    inspection = inspect_pdf(
        path, original_filename=original_filename, settings=settings
    )
    record, duplicate = store.register_document(
        path,
        original_filename=inspection.filename,
        page_count=inspection.page_count,
        pdf_version=inspection.pdf_version,
        is_encrypted=inspection.is_encrypted,
        metadata=inspection.metadata,
        metadata_warnings=inspection.metadata_warnings,
        declared_language=declared_language,
    )
    return record, duplicate, inspection


__all__ = ["PdfInspection", "inspect_pdf", "ingest_pdf"]

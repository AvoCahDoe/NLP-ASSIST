"""SQLite-backed document store with atomic JSON artefacts.

Design rules (Phase 06.2):

* the original PDF is never stored under its user-provided name;
* every document is addressed by a UUID and kept under ``storage/uploads``;
* derived artefacts live under ``storage/processed`` and ``storage/results``;
* temporary files live under ``storage/temp`` and are cleaned explicitly;
* SQLite runs in WAL mode so reads do not block writers;
* no PDF content is duplicated in the database.

The database only stores references and small metadata. Full text and layout
live in JSON artefacts that are streamed by the API page by page.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import (
    ConfigurationError,
    DocumentNotFoundError,
    PDFExtractionError,
)
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings

logger = get_logger("storage")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

ARTIFACT_KINDS = ("extraction", "ocr", "layout", "document")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def safe_filename(filename: str | None, *, fallback: str = "document.pdf") -> str:
    """Return a display-safe basename, never a path.

    ``../../etc/passwd.pdf`` becomes ``passwd.pdf``. Control characters are
    removed, the basename is taken and only a conservative character set is
    kept. The value is only used as metadata, never as the storage path.
    """

    raw = _CONTROL_RE.sub("", str(filename or "")).strip()
    raw = raw.replace("\\", "/").split("/")[-1]
    raw = _SAFE_NAME_RE.sub("_", raw).strip("._-")
    if not raw:
        raw = fallback
    if not raw.lower().endswith(".pdf"):
        raw = f"{raw}.pdf"
    # Bound the metadata length, keeping the extension.
    stem, _, extension = raw.rpartition(".")
    stem = stem[:180] or "document"
    return f"{stem}.{extension.lower()}"


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class DocumentRecord(BaseModel):
    """Persisted document metadata (no PDF bytes, no extracted text)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    original_filename: str
    stored_path: str
    sha256: str
    size_bytes: int
    page_count: int
    pdf_version: str | None = None
    title: str | None = None
    author: str | None = None
    creation_date: str | None = None
    modification_date: str | None = None
    is_encrypted: bool = False
    metadata_warnings: list[str] = Field(default_factory=list)
    uploaded_at: datetime
    status: str = "uploaded"
    extraction_status: str = "pending"
    ocr_status: str = "pending"
    layout_status: str = "pending"
    declared_language: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["stored_path"] = Path(self.stored_path).as_posix()
        return payload


class DocumentStore:
    """Thread-safe document repository and artefact writer."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.root = settings.storage_dir("root")
        self.uploads_dir = settings.storage_dir("uploads")
        self.processed_dir = settings.storage_dir("processed")
        self.results_dir = settings.storage_dir("results")
        self.temp_dir = settings.storage_dir("temp")
        for directory in (
            self.root,
            self.uploads_dir,
            self.processed_dir,
            self.results_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "documents.db"
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        self._configure_sqlite()
        self._create_schema()

    # -- database -----------------------------------------------------
    def _configure_sqlite(self) -> None:
        with self._lock:
            cursor = self._connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")

    def _create_schema(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    pdf_version TEXT,
                    title TEXT,
                    author TEXT,
                    creation_date TEXT,
                    modification_date TEXT,
                    is_encrypted INTEGER NOT NULL DEFAULT 0,
                    metadata_warnings TEXT NOT NULL DEFAULT '[]',
                    uploaded_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    extraction_status TEXT NOT NULL DEFAULT 'pending',
                    ocr_status TEXT NOT NULL DEFAULT 'pending',
                    layout_status TEXT NOT NULL DEFAULT 'pending',
                    declared_language TEXT
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    document_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (document_id, kind),
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_documents_uploaded_at
                    ON documents(uploaded_at DESC);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    # -- document lifecycle -------------------------------------------
    def register_document(
        self,
        source: str | Path,
        *,
        original_filename: str,
        page_count: int,
        pdf_version: str | None,
        is_encrypted: bool,
        metadata: dict[str, Any] | None = None,
        metadata_warnings: Iterable[str] | None = None,
        declared_language: str | None = None,
    ) -> tuple[DocumentRecord, bool]:
        """Copy a validated PDF into UUID storage and persist its metadata.

        Returns ``(record, duplicate)``. A duplicate SHA-256 returns the
        already stored document without writing a second copy.
        """

        source_path = Path(source)
        digest = sha256_file(source_path)
        size_bytes = source_path.stat().st_size

        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (digest,)
            ).fetchone()
            if row is not None:
                logger.info("Upload duplique detecte: %s", row["id"])
                return self._row_to_record(row), True

        document_id = uuid.uuid4().hex
        prefix = document_id[:2]
        relative_path = Path("uploads") / prefix / f"{document_id}.pdf"
        destination = self.root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)

        metadata = dict(metadata or {})
        record = DocumentRecord(
            id=document_id,
            original_filename=safe_filename(original_filename),
            stored_path=relative_path.as_posix(),
            sha256=digest,
            size_bytes=size_bytes,
            page_count=page_count,
            pdf_version=pdf_version,
            title=_clean_metadata(metadata.get("title")),
            author=_clean_metadata(metadata.get("author")),
            creation_date=_clean_metadata(metadata.get("creation_date")),
            modification_date=_clean_metadata(metadata.get("modification_date")),
            is_encrypted=is_encrypted,
            metadata_warnings=list(metadata_warnings or []),
            uploaded_at=utc_now(),
            declared_language=declared_language,
        )
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO documents (
                    id, original_filename, stored_path, sha256, size_bytes,
                    page_count, pdf_version, title, author, creation_date,
                    modification_date, is_encrypted, metadata_warnings,
                    uploaded_at, status, extraction_status, ocr_status,
                    layout_status, declared_language
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.original_filename,
                    record.stored_path,
                    record.sha256,
                    record.size_bytes,
                    record.page_count,
                    record.pdf_version,
                    record.title,
                    record.author,
                    record.creation_date,
                    record.modification_date,
                    int(record.is_encrypted),
                    json.dumps(record.metadata_warnings, ensure_ascii=False),
                    record.uploaded_at.isoformat(),
                    record.status,
                    record.extraction_status,
                    record.ocr_status,
                    record.layout_status,
                    record.declared_language,
                ),
            )
        logger.info(
            "Document enregistre: %s (%s pages, %s octets)",
            record.id,
            record.page_count,
            record.size_bytes,
        )
        return record, False

    def get(self, document_id: str) -> DocumentRecord:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None:
            raise DocumentNotFoundError(document_id)
        return self._row_to_record(row)

    def maybe_get(self, document_id: str) -> DocumentRecord | None:
        try:
            return self.get(document_id)
        except DocumentNotFoundError:
            return None

    def list_documents(self, *, limit: int = 100, offset: int = 0) -> list[DocumentRecord]:
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def document_path(self, document_id: str) -> Path:
        record = self.get(document_id)
        path = (self.root / record.stored_path).resolve()
        uploads_root = self.uploads_dir.resolve()
        if uploads_root not in path.parents:
            # The database is authoritative but defence-in-depth still applies.
            raise PDFExtractionError(
                "Chemin de stockage hors du dossier uploads",
                details={"document_id": document_id},
            )
        if not path.is_file():
            raise PDFExtractionError(
                "Fichier PDF original introuvable",
                details={"document_id": document_id},
            )
        return path

    def delete_document(self, document_id: str) -> dict[str, Any]:
        record = self.get(document_id)
        removed_files = 0
        targets = [
            self.root / record.stored_path,
            self.processed_dir / document_id,
            self.results_dir / document_id,
        ]
        for target in targets:
            if target.is_dir():
                removed_files += sum(1 for item in target.rglob("*") if item.is_file())
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink(missing_ok=True)
                removed_files += 1
        with self._lock:
            self._connection.execute(
                "DELETE FROM artifacts WHERE document_id = ?", (document_id,)
            )
            self._connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        logger.info("Document supprime: %s (%s fichiers)", document_id, removed_files)
        return {
            "document_id": document_id,
            "deleted": True,
            "files_removed": removed_files,
            "original_filename": record.original_filename,
        }

    # -- artefacts ----------------------------------------------------
    def artifact_path(self, document_id: str, kind: str) -> Path:
        self.get(document_id)
        if kind not in ARTIFACT_KINDS:
            raise ValueError(f"type d'artefact inconnu: {kind!r}")
        directory = self.processed_dir / document_id
        if kind == "document":
            directory = self.results_dir / document_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{kind}.json.gz"

    def write_artifact(
        self,
        document_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        path = self.artifact_path(document_id, kind)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with gzip.open(temporary, "wt", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, default=str)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        relative = path.relative_to(self.root).as_posix()
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO artifacts (document_id, kind, path, created_at, metadata)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(document_id, kind) DO UPDATE SET
                    path = excluded.path,
                    created_at = excluded.created_at,
                    metadata = excluded.metadata
                """,
                (
                    document_id,
                    kind,
                    relative,
                    utc_now().isoformat(),
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                ),
            )
        return path

    def read_artifact(self, document_id: str, kind: str) -> dict[str, Any] | None:
        path = self.artifact_path(document_id, kind)
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Artefact illisible %s/%s: %s", document_id, kind, exc)
            return None
        return data if isinstance(data, dict) else None

    def artifacts(self, document_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT kind, path, created_at, metadata FROM artifacts WHERE document_id = ?",
                (document_id,),
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}
            path = self.root / row["path"]
            result[row["kind"]] = {
                "available": path.is_file(),
                "path": row["path"],
                "created_at": row["created_at"],
                "metadata": metadata,
            }
        return result

    def mark_status(self, document_id: str, field: str, status: str) -> DocumentRecord:
        allowed = {
            "status",
            "extraction_status",
            "ocr_status",
            "layout_status",
        }
        if field not in allowed:
            raise ValueError(f"champ de statut inconnu: {field!r}")
        self.get(document_id)
        with self._lock:
            self._connection.execute(
                f"UPDATE documents SET {field} = ? WHERE id = ?", (status, document_id)
            )
        return self.get(document_id)

    # -- temporary files ----------------------------------------------
    def temporary_path(self, suffix: str = ".pdf") -> Path:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.temp_dir / f"upload-{uuid.uuid4().hex}{suffix}"

    def cleanup_temp(self, *, max_age_hours: int | None = None) -> dict[str, Any]:
        hours = (
            self.settings.pdf.temp_retention_hours
            if max_age_hours is None
            else max(0, int(max_age_hours))
        )
        cutoff = utc_now() - timedelta(hours=hours)
        removed: list[str] = []
        freed = 0
        if self.temp_dir.is_dir():
            for item in self.temp_dir.iterdir():
                try:
                    if not item.is_file():
                        continue
                    modified = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc)
                    if modified >= cutoff:
                        continue
                    freed += item.stat().st_size
                    item.unlink(missing_ok=True)
                    removed.append(item.name)
                except OSError:  # pragma: no cover - defensive
                    continue
        return {
            "removed": removed,
            "count": len(removed),
            "freed_bytes": freed,
            "retention_hours": hours,
        }

    def storage_summary(self) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS total, COALESCE(SUM(size_bytes), 0) AS bytes FROM documents"
            ).fetchone()
        return {
            "documents": int(row["total"]),
            "total_bytes": int(row["bytes"]),
            "root": str(self.root),
            "database": str(self.db_path),
        }

    # -- helpers ------------------------------------------------------
    @staticmethod
    def _clean_metadata(value: Any) -> str | None:
        return _clean_metadata(value)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        try:
            warnings = json.loads(row["metadata_warnings"])
        except (TypeError, json.JSONDecodeError):
            warnings = []
        return DocumentRecord(
            id=row["id"],
            original_filename=row["original_filename"],
            stored_path=row["stored_path"],
            sha256=row["sha256"],
            size_bytes=int(row["size_bytes"]),
            page_count=int(row["page_count"]),
            pdf_version=row["pdf_version"],
            title=row["title"],
            author=row["author"],
            creation_date=row["creation_date"],
            modification_date=row["modification_date"],
            is_encrypted=bool(row["is_encrypted"]),
            metadata_warnings=warnings if isinstance(warnings, list) else [],
            uploaded_at=datetime.fromisoformat(row["uploaded_at"]),
            status=row["status"],
            extraction_status=row["extraction_status"],
            ocr_status=row["ocr_status"],
            layout_status=row["layout_status"],
            declared_language=row["declared_language"],
        )


def _clean_metadata(value: Any, *, limit: int = 500) -> str | None:
    if value is None:
        return None
    text = _CONTROL_RE.sub(" ", str(value)).strip()
    if not text:
        return None
    return text[:limit]


def build_document_store(settings: AppSettings) -> DocumentStore:
    if settings is None:  # pragma: no cover - defensive
        raise ConfigurationError("settings est obligatoire pour le stockage")
    return DocumentStore(settings)

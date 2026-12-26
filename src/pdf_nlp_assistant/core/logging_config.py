"""Logging setup and log-safe payload summarisation.

Full PDF content must never reach the logs. ``summarize_for_log`` truncates
strings, limits collection sizes and redacts content-bearing keys.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from pdf_nlp_assistant.core.settings import AppSettings

LOGGER_NAME = "pdf_nlp_assistant"

_SENSITIVE_KEYS = {
    "content",
    "raw_text",
    "text",
    "pdf_bytes",
    "document_text",
    "page_text",
    "full_text",
}
_MAX_STRING = 160
_MAX_ITEMS = 10
_MAX_DEPTH = 4


class _SafeStreamHandler(logging.StreamHandler):
    """Stream handler that never crashes on non-UTF8 Windows consoles."""

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - io defence
        try:
            super().emit(record)
        except UnicodeEncodeError:
            try:
                message = self.format(record).encode("ascii", "replace").decode("ascii")
                self.stream.write(message + self.terminator)
                self.flush()
            except Exception:
                self.handleError(record)


def summarize_for_log(value: Any, *, depth: int = 0) -> Any:
    """Return a bounded, content-free representation suitable for logs."""

    if depth > _MAX_DEPTH:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= _MAX_STRING:
            return value
        return value[:_MAX_STRING] + f"...<{len(value)} chars>"
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_ITEMS:
                result["..."] = f"<{len(value)} keys>"
                break
            if str(key).lower() in _SENSITIVE_KEYS:
                result[str(key)] = "<redacted>"
            else:
                result[str(key)] = summarize_for_log(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        truncated = [summarize_for_log(item, depth=depth + 1) for item in items[:_MAX_ITEMS]]
        if len(items) > _MAX_ITEMS:
            truncated.append(f"<{len(items) - _MAX_ITEMS} more>")
        return truncated
    return f"<{type(value).__name__}>"


def configure_logging(settings: AppSettings, *, force: bool = False) -> logging.Logger:
    """Configure the package logger once and return it."""

    logger = logging.getLogger(LOGGER_NAME)
    if getattr(logger, "_pdfnlp_configured", False) and not force:
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(settings.logging.level)
    logger.propagate = False
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    if settings.logging.console:
        console = _SafeStreamHandler(stream=sys.stderr)
        console.setFormatter(formatter)
        console.setLevel(settings.logging.level)
        logger.addHandler(console)

    try:
        log_dir = settings.log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            Path(log_dir) / "pdf_nlp_assistant.log",
            maxBytes=settings.logging.max_bytes,
            backupCount=settings.logging.backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(settings.logging.level)
        logger.addHandler(file_handler)
    except OSError:  # pragma: no cover - read-only filesystem defence
        logger.warning("Repertoire de logs inaccessible, journalisation fichier desactivee")

    logger._pdfnlp_configured = True  # type: ignore[attr-defined]
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    suffix = f".{name}" if name else ""
    return logging.getLogger(f"{LOGGER_NAME}{suffix}")

"""M02 - native text extraction, page by page."""

from __future__ import annotations

from .native import NativeExtractor, extract_native
from .quality import classify_document, classify_page

__all__ = ["NativeExtractor", "extract_native", "classify_page", "classify_document"]

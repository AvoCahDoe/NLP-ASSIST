"""Native dependencies, test PDFs and measured environment facts."""

from __future__ import annotations

import sys
from pathlib import Path

from pdf_nlp_assistant.core.test_assets import (
    EXPECTED_CATEGORIES,
    discover_test_pdfs,
)
from pdf_nlp_assistant.runtime.dependencies import (
    detect_native_dependencies,
    native_summary,
)


def test_python_version_is_supported():
    assert sys.version_info[:2] == (3, 12)


def test_test_pdf_discovery_is_non_blocking(project_root: Path):
    report = discover_test_pdfs(project_root)
    assert set(report.by_category) == set(EXPECTED_CATEGORIES)
    assert len(report.searched_roots) == 4
    assert report.message
    if not report.all_present:
        assert "absents" in report.message
        assert report.missing_categories


def test_no_pdf_is_downloaded_by_discovery(project_root: Path):
    def _pdfs() -> set[Path]:
        roots = [project_root / "tests", project_root / "data", project_root / "storage"]
        return {
            path
            for root in roots
            if root.exists()
            for path in root.rglob("*.pdf")
        }

    before = _pdfs()
    discover_test_pdfs(project_root)
    assert _pdfs() == before


def test_native_dependencies_are_detected_without_crashing():
    dependencies = detect_native_dependencies()
    assert [dependency.name for dependency in dependencies] == [
        "tesseract",
        "ffmpeg",
        "gtk-pango-harfbuzz",
    ]
    for dependency in dependencies:
        assert isinstance(dependency.available, bool)
        assert dependency.required_for_foundation is False
        assert dependency.message


def test_native_summary_is_never_blocking_for_foundation():
    summary = native_summary()
    assert summary["required_for_foundation"] is True  # vacuously true: no required dep
    assert isinstance(summary["missing"], list)
    assert isinstance(summary["available"], list)

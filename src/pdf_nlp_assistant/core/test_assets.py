"""Discovery of the three optional test PDFs (never downloaded)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

EXPECTED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "native_text": ("native", "texte", "text", "digital"),
    "scanned": ("scanned", "scan", "image", "ocr"),
    "arabic_rtl": ("arabic", "arabe", "ar_", "rtl", "darija"),
}

DEFAULT_SEARCH_ROOTS = (
    "tests/fixtures/pdfs",
    "tests/fixtures",
    "data/test_pdfs",
    "storage/test_pdfs",
)


class TestAssetReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    searched_roots: list[str] = Field(default_factory=list)
    found_pdfs: list[str] = Field(default_factory=list)
    by_category: dict[str, list[str]] = Field(default_factory=dict)
    missing_categories: list[str] = Field(default_factory=list)
    all_present: bool = False
    message: str = ""

    def to_public_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


def _classify(path: Path) -> str | None:
    lowered = path.name.lower()
    for category, tokens in EXPECTED_CATEGORIES.items():
        if any(token in lowered for token in tokens):
            return category
    return None


def discover_test_pdfs(project_root: Path | None = None) -> TestAssetReport:
    root = Path(project_root) if project_root is not None else Path.cwd()
    roots = [root / relative for relative in DEFAULT_SEARCH_ROOTS]
    found: list[Path] = []
    searched: list[str] = []
    for directory in roots:
        searched.append(str(directory))
        if not directory.is_dir():
            continue
        try:
            found.extend(sorted(directory.glob("*.pdf")))
        except OSError:  # pragma: no cover - defensive
            continue

    unique = sorted({str(path.resolve()) for path in found})
    by_category: dict[str, list[str]] = {category: [] for category in EXPECTED_CATEGORIES}
    unclassified: list[str] = []
    for item in unique:
        category = _classify(Path(item))
        if category is None:
            unclassified.append(item)
        else:
            by_category[category].append(item)

    missing = [category for category, paths in by_category.items() if not paths]
    all_present = not missing
    if all_present:
        message = "Les trois PDF de test attendus sont presents."
    else:
        message = (
            "PDF de test absents (aucun telechargement effectue): "
            + ", ".join(missing)
            + ". La fondation reste testable sans eux."
        )

    return TestAssetReport(
        searched_roots=searched,
        found_pdfs=unique,
        by_category=by_category,
        missing_categories=missing,
        all_present=all_present,
        message=message,
    )

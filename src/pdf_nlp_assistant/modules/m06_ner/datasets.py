"""Real, local NER dataset access (no download, no training of transformers).

Only the datasets already present under ``DATASETS/`` are read. Everything is
bounded by explicit row/sentence limits so that a demo or a test can never load
an unbounded corpus into memory. Schemas are inspected before use; a dataset is
never assumed to contain labels that are not actually present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ADMIN_SET_DIR = "AdminSet-NER"
ANER_CORP_DIR = "ANERCorp"
FRENCH_NER_DIR = "FrenchNER 4 Entities"
OPENNER_DIR = "OpenNER 1.0"

CANONICAL_FROM_ANER = {
    "PERS": "PERSON",
    "PER": "PERSON",
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "ORGANIZATION": "ORGANIZATION",
    "LOC": "LOCATION",
    "LOCATION": "LOCATION",
    "MISC": "MISC",
}


def _import_pyarrow():
    try:
        import pyarrow.parquet as pq

        return pq
    except Exception:  # pragma: no cover - environment defence
        return None


def _parquet_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.rglob("*.parquet"))


def discover_datasets(root: str | Path) -> dict[str, Any]:
    """Return a small, safe description of the local NER datasets."""

    base = Path(root)
    datasets: dict[str, Any] = {}
    for name in (ADMIN_SET_DIR, ANER_CORP_DIR, FRENCH_NER_DIR, OPENNER_DIR):
        files = _parquet_files(base / name)
        datasets[name] = {
            "path": str(base / name),
            "exists": (base / name).exists(),
            "file_count": len(files),
            "files": [path.name for path in files],
        }
    return datasets


def _read_table(path: Path):
    pq = _import_pyarrow()
    if pq is None:
        return None
    try:
        return pq.read_table(path)
    except Exception:  # pragma: no cover - corrupt file defence
        return None


def load_admin_set(
    root: str | Path,
    *,
    split: str = "train",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load AdminSet-NER BIO rows (French administrative documents).

    The two shards are small and were inspected: ``0000 (1).parquet`` is the
    larger split (729 rows) and ``0000 (2).parquet`` the smaller one (85 rows).
    Labels actually present are BIO ``PER``/``ORG``/``LOC``.
    """

    directory = Path(root) / ADMIN_SET_DIR
    files = _parquet_files(directory)
    if not files:
        return []
    # Larger file first for train, smaller for eval, deterministically.
    files = sorted(files, key=lambda path: path.stat().st_size)
    if split == "train":
        ordered = list(reversed(files))
    else:
        ordered = files
    rows: list[dict[str, Any]] = []
    for path in ordered:
        table = _read_table(path)
        if table is None or "tokens" not in table.column_names:
            continue
        tokens = table["tokens"].to_pylist()
        tags = table["ner_tags"].to_pylist()
        for token_row, tag_row in zip(tokens, tags):
            if not token_row or not tag_row:
                continue
            if len(token_row) != len(tag_row):
                continue
            rows.append(
                {
                    "tokens": [str(value) for value in token_row],
                    "tags": [str(value) for value in tag_row],
                    "source": path.name,
                    "split": split,
                }
            )
            if limit is not None and len(rows) >= limit:
                return rows
        if split == "train" and rows:
            break
        if split != "train" and rows:
            break
    return rows


def load_aner_corp(
    root: str | Path,
    *,
    limit_sentences: int | None = None,
) -> list[dict[str, Any]]:
    """Load ANERCorp token rows and rebuild sentences at ``.`` boundaries.

    The file is token-level (``word``/``tag``); it has no sentence id, so the
    reconstruction is explicit and documented rather than hidden.
    """

    directory = Path(root) / ANER_CORP_DIR
    files = _parquet_files(directory)
    if not files:
        return []
    table = _read_table(files[0])
    if table is None or "word" not in table.column_names:
        return []
    words = table["word"].to_pylist()
    tags = table["tag"].to_pylist()
    sentences: list[dict[str, Any]] = []
    current_words: list[str] = []
    current_tags: list[str] = []
    for word, tag in zip(words, tags):
        word = "" if word is None else str(word)
        tag = "O" if tag is None else str(tag)
        if not word.strip():
            continue
        current_words.append(word)
        current_tags.append(tag)
        if word in {".", "!", "?", "؟"} or word.endswith("."):
            sentences.append(
                {
                    "tokens": current_words,
                    "tags": current_tags,
                    "source": files[0].name,
                    "split": "test",
                }
            )
            current_words, current_tags = [], []
            if limit_sentences is not None and len(sentences) >= limit_sentences:
                break
    if current_words and (limit_sentences is None or len(sentences) < limit_sentences):
        sentences.append(
            {
                "tokens": current_words,
                "tags": current_tags,
                "source": files[0].name,
                "split": "test",
            }
        )
    return sentences


def openner_label_names(path: str | Path) -> list[str]:
    """Read the embedded HuggingFace label names for an OpenNER parquet file."""

    table = _read_table(Path(path))
    if table is None:
        return []
    metadata = table.schema.metadata or {}
    raw = metadata.get(b"huggingface")
    if not raw:
        return []
    try:
        payload = json.loads(raw.decode("utf-8"))
        names = payload["info"]["features"]["ner_tags"]["feature"]["names"]
        return [str(name) for name in names]
    except Exception:  # pragma: no cover - metadata shape defence
        return []


def openner_status(root: str | Path = "DATASETS/NER") -> dict[str, Any]:
    """Describe OpenNER without treating it as an in-domain benchmark.

    OpenNER 1.0 mixes several source corpora and languages; it is reserved for
    an external benchmark *after* leakage handling. It is not used to report
    in-domain performance here.
    """

    directory = Path(root) / OPENNER_DIR
    files = _parquet_files(directory)
    if not files:
        return {"available": False, "reason": "OPENNER_NOT_FOUND"}
    first = files[0]
    labels = openner_label_names(first)
    return {
        "available": True,
        "file_count": len(files),
        "label_count": len(labels),
        "labels_preview": labels[:20],
        "usage": "external_benchmark_only_after_leakage_handling",
        "note": (
            "OpenNER mixes source corpora and languages; it is intentionally not "
            "used for in-domain accuracy claims in Phase 06.3."
        ),
    }


def french_ner_status(root: str | Path = "DATASETS/NER") -> dict[str, Any]:
    """Report FrenchNER's actual usability and the mapping problem."""

    directory = Path(root) / FRENCH_NER_DIR
    files = _parquet_files(directory)
    if not files:
        return {"available": False, "reason": "FRENCHNER_NOT_FOUND"}
    table = _read_table(files[0])
    if table is None:
        return {"available": False, "reason": "FRENCHNER_UNREADABLE"}
    return {
        "available": True,
        "file_count": len(files),
        "columns": list(table.column_names),
        "label_encoding": "integer_ids",
        "usable_for_supervised_eval": False,
        "reason": (
            "Integer label ids are stored without embedded label names in the "
            "local shards, so a verified id->label mapping is required before "
            "supervised evaluation. No mapping is assumed."
        ),
    }


def dataset_usage_report(root: str | Path = "DATASETS/NER") -> dict[str, Any]:
    """Summarise which datasets are used, and for what, in Phase 06.3."""

    datasets = discover_datasets(root)
    return {
        "root": str(Path(root)),
        "datasets": datasets,
        "used_for_training_or_eval": {
            "AdminSet-NER": (
                "HMM NER train/eval (French, BIO PER/ORG/LOC, bounded rows)."
            ),
            "ANERCorp": (
                "HMM NER qualitative/quantitative Arabic evaluation (B-PERS/B-LOC/"
                "B-ORG/B-MISC), bounded sentences."
            ),
            "OpenNER 1.0": (
                "External benchmark only after leakage handling; not used for "
                "in-domain claims."
            ),
            "FrenchNER 4 Entities": (
                "Inspected; unusable for supervised evaluation until a verified "
                "integer->label mapping is provided."
            ),
        },
        "openner": openner_status(root),
        "french_ner": french_ner_status(root),
        "policy": (
            "No dataset is downloaded. DATASETS/ is read-only. No transformer is "
            "trained or fine-tuned."
        ),
    }


__all__ = [
    "ADMIN_SET_DIR",
    "ANER_CORP_DIR",
    "FRENCH_NER_DIR",
    "OPENNER_DIR",
    "CANONICAL_FROM_ANER",
    "discover_datasets",
    "load_admin_set",
    "load_aner_corp",
    "openner_label_names",
    "openner_status",
    "french_ner_status",
    "dataset_usage_report",
]

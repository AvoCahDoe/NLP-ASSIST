"""Bounded CoNLL-U reader for the local UD treebanks (POS and parsing).

Archives are read directly from the local ``.zip`` files; nothing is extracted
to disk and nothing is downloaded. Only ``train``/``dev``/``test`` members are
recognised, and every read is capped by a sentence limit.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Language -> substring used to find the local archive directory.
TREEBANK_DIRS = {
    "ar": "Arabic UD Arabic-PADT",
    "en": "English UD English-EWT",
    "fr": "French UD French-GSD",
}

TREEBANK_NAMES = {
    "ar": "UD_Arabic-PADT",
    "en": "UD_English-EWT",
    "fr": "UD_French-GSD",
}


@dataclass
class UdToken:
    id: str
    form: str
    lemma: str
    upos: str
    xpos: str
    feats: str
    head: str
    deprel: str
    deps: str = "_"
    misc: str = "_"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "form": self.form,
            "lemma": self.lemma,
            "upos": self.upos,
            "xpos": self.xpos,
            "feats": self.feats,
            "head": self.head,
            "deprel": self.deprel,
            "deps": self.deps,
            "misc": self.misc,
        }


@dataclass
class UdSentence:
    text: str
    tokens: list[UdToken] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "tokens": [token.to_dict() for token in self.tokens],
            "metadata": self.metadata,
        }


def _zip_for(language: str, root: str | Path) -> Path | None:
    directory_name = TREEBANK_DIRS.get(language)
    if not directory_name:
        return None
    directory = Path(root) / directory_name
    if not directory.exists():
        return None
    archives = sorted(directory.glob("*.zip"))
    return archives[0] if archives else None


def _members(language: str, root: str | Path) -> dict[str, str]:
    archive = _zip_for(language, root)
    if archive is None:
        return {}
    result: dict[str, str] = {}
    with zipfile.ZipFile(archive) as handle:
        for name in handle.namelist():
            if not name.endswith(".conllu"):
                continue
            lowered = name.lower()
            for split in ("train", "dev", "test"):
                if f"-{split}.conllu" in lowered:
                    result[split] = name
    return result


def treebank_status(root: str | Path = "DATASETS/parsing") -> dict[str, Any]:
    """Describe the local UD archives without loading full corpora."""

    status: dict[str, Any] = {}
    for language, name in TREEBANK_NAMES.items():
        archive = _zip_for(language, root)
        members = _members(language, root) if archive else {}
        status[language] = {
            "treebank": name,
            "available": archive is not None,
            "archive": str(archive) if archive else None,
            "splits": sorted(members),
            "members": members,
        }
    return status


def _parse_conllu_stream(stream, *, limit: int) -> list[UdSentence]:
    sentences: list[UdSentence] = []
    current_tokens: list[UdToken] = []
    current_meta: dict[str, str] = {}

    def flush() -> bool:
        if not current_tokens:
            return False
        text = current_meta.get("text") or " ".join(token.form for token in current_tokens)
        sentences.append(
            UdSentence(text=text, tokens=list(current_tokens), metadata=dict(current_meta))
        )
        current_tokens.clear()
        current_meta.clear()
        return len(sentences) >= limit

    for raw_line in stream:
        line = raw_line.decode("utf-8").rstrip("\n\r")
        if not line.strip():
            if flush():
                break
            continue
        if line.startswith("#"):
            key_value = line[1:].strip()
            if "=" in key_value:
                key, _, value = key_value.partition("=")
                current_meta[key.strip()] = value.strip()
            continue
        columns = line.split("\t")
        if len(columns) < 10:
            continue
        token_id = columns[0]
        if "-" in token_id or "." in token_id:
            # Multiword token / empty node: not a basic token.
            continue
        current_tokens.append(
            UdToken(
                id=token_id,
                form=columns[1],
                lemma=columns[2],
                upos=columns[3],
                xpos=columns[4],
                feats=columns[5],
                head=columns[6],
                deprel=columns[7],
                deps=columns[8],
                misc=columns[9],
            )
        )
    if sentences and len(sentences) >= limit:
        return sentences
    flush()
    return sentences


def load_sentences(
    language: str,
    split: str = "train",
    *,
    limit: int = 100,
    root: str | Path = "DATASETS/parsing",
) -> list[UdSentence]:
    """Load at most ``limit`` sentences from a local UD split."""

    if limit < 1:
        return []
    archive = _zip_for(language, root)
    if archive is None:
        return []
    members = _members(language, root)
    member = members.get(split)
    if not member:
        return []
    with zipfile.ZipFile(archive) as handle:
        with handle.open(member) as stream:
            return _parse_conllu_stream(stream, limit=limit)


def ud_summary(root: str | Path = "DATASETS/parsing") -> dict[str, Any]:
    """Small usage summary for reports (counts are bounded probes)."""

    status = treebank_status(root)
    summary: dict[str, Any] = {}
    for language, info in status.items():
        if not info["available"]:
            summary[language] = {**info, "probe_sentences": 0}
            continue
        probe = load_sentences(language, "train", limit=3, root=root)
        summary[language] = {
            **info,
            "probe_sentences": len(probe),
            "probe_tokens": sum(len(sentence.tokens) for sentence in probe),
            "upos_sample": sorted(
                {token.upos for sentence in probe for token in sentence.tokens}
            ),
        }
    return summary


__all__ = [
    "TREEBANK_DIRS",
    "TREEBANK_NAMES",
    "UdToken",
    "UdSentence",
    "treebank_status",
    "load_sentences",
    "ud_summary",
]

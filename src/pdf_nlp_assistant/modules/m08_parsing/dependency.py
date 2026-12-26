"""M08 - dependency parsing.

Stanza UD depparse is the intended production path but is unavailable locally.
When it is unavailable, a deterministic *academic heuristic* builds a valid
UD-style tree (single root, no cycle, reachability). It is not a trained parser
and never reports UAS/LAS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m07_pos.tagger import (
    STANZA_MODEL_PACKAGES,
    PosTagger,
    stanza_status,
)
from pdf_nlp_assistant.modules.m08_parsing.tree import render_bracket, render_tree, validate_tree

CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "AUX", "ADJ", "PRON", "NUM"}


def _stanza_depparse_status(models_dir: str | Path) -> dict[str, Any]:
    status = stanza_status(models_dir)
    return {
        **status,
        "processor": "depparse",
        "available": bool(status.get("available")),
    }


class DependencyParser:
    """Dependency parsing facade with honest Stanza availability."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        limits: LinguisticSettings | None = None,
        project_root: Path | str | None = None,
        tagger: PosTagger | None = None,
    ) -> None:
        self.settings = settings
        self.limits = limits or (settings.linguistic if settings is not None else LinguisticSettings())
        self.project_root = Path(
            project_root
            or (settings.project_root if settings is not None else Path.cwd())
        )
        self.tagger = tagger or PosTagger(
            settings, limits=self.limits, project_root=self.project_root
        )

    def _stanza_dir(self) -> Path:
        if self.settings is not None:
            return self.settings.resolve_path(self.settings.linguistic.ud_models_dir)
        return self.project_root / "storage" / "models" / "stanza"

    def _stanza_ready(self, language: str | None) -> bool:
        directory = self._stanza_dir()
        if not directory.exists() or language not in {"ar", "fr", "en"}:
            return False
        return any(directory.glob(f"*{language}*"))

    def capabilities(self) -> dict[str, Any]:
        return {
            "supported_languages": ["ar", "fr", "en"],
            "engines": {
                "stanza_depparse": _stanza_depparse_status(self._stanza_dir()),
                "academic_heuristic": {
                    "available": True,
                    "model": "academic_heuristic_depparse_v1",
                    "trained": False,
                    "uas": None,
                    "las": None,
                    "note": (
                        "Heuristique deterministe produisant un arbre valide, sans "
                        "entrainement ni revendication UAS/LAS."
                    ),
                },
            },
        }

    # -- heuristic ----------------------------------------------------
    def _heuristic_tokens(self, annotated: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tokens = [dict(token) for token in annotated]
        if not tokens:
            return tokens
        identifiers = [int(token["id"]) for token in tokens]
        upos_by_index = {int(token["id"]): str(token.get("upos") or "X") for token in tokens}
        # Anchors are the only tokens that can own dependents. DET/ADP/ADJ/NUM
        # never own anything, which guarantees that their links cannot cycle.
        anchor_upos = {"NOUN", "PROPN", "VERB", "AUX", "PRON"}
        anchor_ids = [
            identifier for identifier in identifiers if upos_by_index.get(identifier) in anchor_upos
        ]
        root_id = None
        for identifier in identifiers:
            if upos_by_index.get(identifier) in {"VERB", "AUX"}:
                root_id = identifier
                break
        if root_id is None:
            for identifier in identifiers:
                if upos_by_index.get(identifier) in {"NOUN", "PROPN"}:
                    root_id = identifier
                    break
        if root_id is None and anchor_ids:
            root_id = anchor_ids[0]
        if root_id is None:
            root_id = identifiers[0]
        if root_id not in anchor_ids:
            anchor_ids = sorted({root_id, *anchor_ids})

        def previous_anchor(identifier: int) -> int | None:
            candidates = [value for value in anchor_ids if value < identifier]
            return candidates[-1] if candidates else None

        def next_anchor(identifier: int) -> int | None:
            candidates = [value for value in anchor_ids if value > identifier]
            return candidates[0] if candidates else None

        for token in tokens:
            identifier = int(token["id"])
            upos = upos_by_index.get(identifier, "X")
            if identifier == root_id:
                token["head"] = 0
                token["deprel"] = "root"
                continue
            head: int
            deprel: str
            if upos == "PUNCT":
                head, deprel = root_id, "punct"
            elif upos == "DET":
                head, deprel = (next_anchor(identifier) or root_id), "det"
            elif upos == "ADP":
                head, deprel = (next_anchor(identifier) or root_id), "case"
            elif upos == "CCONJ":
                head, deprel = root_id, "cc"
            elif upos == "SCONJ":
                head, deprel = root_id, "mark"
            elif upos == "PART":
                head, deprel = root_id, "aux"
            elif upos == "ADV":
                head = previous_anchor(identifier) or root_id
                deprel = "advmod"
            elif upos == "NUM":
                head = (
                    previous_anchor(identifier)
                    or next_anchor(identifier)
                    or root_id
                )
                deprel = "nummod"
            elif upos == "ADJ":
                head = (
                    previous_anchor(identifier)
                    or next_anchor(identifier)
                    or root_id
                )
                deprel = "amod"
            elif upos in {"VERB", "AUX"}:
                head = previous_anchor(identifier) or root_id
                deprel = "conj"
            elif upos == "PRON":
                head = root_id
                deprel = "nsubj" if identifier < root_id else "obj"
            else:  # NOUN / PROPN / X / SYM
                head = previous_anchor(identifier) or root_id
                deprel = "nsubj" if identifier < root_id else "obj"
            if head == identifier:
                head = root_id if identifier != root_id else 0
            token["head"] = int(head)
            token["deprel"] = deprel
        return tokens

    def _fallback_star(self, tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not tokens:
            return tokens
        identifiers = [int(token["id"]) for token in tokens]
        root_id = identifiers[0]
        for token in tokens:
            identifier = int(token["id"])
            if identifier == root_id:
                token["head"] = 0
                token["deprel"] = "root"
            else:
                token["head"] = root_id
                token["deprel"] = "dep"
        return tokens

    def _run_stanza(self, text: str, language: str | None) -> dict[str, Any] | None:
        if not self._stanza_ready(language):
            return None
        try:  # pragma: no cover - only with real local models
            import stanza

            nlp = stanza.Pipeline(
                lang=language,
                dir=str(self._stanza_dir()),
                processors="tokenize,pos,lemma,depparse",
                package=STANZA_MODEL_PACKAGES[language],
                download_method=None,
                use_gpu=False,
            )
            document = nlp(text)
            tokens: list[dict[str, Any]] = []
            offset = 0
            document_root: int | None = None
            for sentence in document.sentences:
                sentence_words = list(sentence.words)
                if not sentence_words:
                    continue
                sentence_root = next(
                    (int(word.id) for word in sentence_words if int(word.head) == 0),
                    int(sentence_words[0].id),
                )
                sentence_root_global = offset + sentence_root
                for word in sentence.words:
                    word_id = int(word.id)
                    local_head = int(word.head)
                    if local_head == 0:
                        head = document_root or 0
                        deprel = "root" if document_root is None else "parataxis"
                    else:
                        head = offset + local_head
                        deprel = word.deprel
                    tokens.append(
                        {
                            "id": offset + word_id,
                            "text": word.text,
                            "start": getattr(word, "start_char", None),
                            "end": getattr(word, "end_char", None),
                            "upos": word.upos,
                            "xpos": word.xpos,
                            "feats": word.feats,
                            "head": head,
                            "deprel": deprel,
                            "lemma": word.lemma,
                            "source": "stanza",
                        }
                    )
                if document_root is None:
                    document_root = sentence_root_global
                offset += max(int(word.id) for word in sentence_words)
            return {
                "tokens": tokens,
                "engine": "stanza_depparse",
                "model": "stanza_ud_depparse",
            }
        except Exception:
            return None

    def analyze(
        self,
        text: str | None,
        *,
        language: str | None = None,
        tokens: list[dict[str, Any]] | None = None,
        engine: str = "auto",
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        if engine not in ("auto", "stanza", "academic_heuristic"):
            raise ValueError(
                f"Moteur de parsing inconnu: {engine!r}. "
                "Valeurs: auto, stanza, academic_heuristic."
            )
        warnings: list[str] = []

        if engine in ("auto", "stanza"):
            stanza_result = self._run_stanza(original, language)
            if stanza_result is not None:
                parsed = stanza_result["tokens"]
                resolved = "stanza_depparse"
                model = "stanza_ud_depparse"
            else:
                parsed = None
                if engine == "stanza":
                    warnings.append(
                        "STANZA_DEPPARSE_UNAVAILABLE: aucun modele UD local; "
                        "repli heuristique explicite."
                    )
        else:
            parsed = None

        if parsed is None:
            annotated = tokens
            if annotated is None:
                annotated = self.tagger.analyze(
                    original, language=language, engine="hmm"
                )["tokens"]
            parsed = self._heuristic_tokens(annotated)
            validation = validate_tree(parsed)
            if not validation["valid"]:
                parsed = self._fallback_star(parsed)
                warnings.append(
                    "HEURISTIC_TREE_INVALID: arbre en etoile de secours utilise."
                )
            resolved = "academic_heuristic"
            model = "academic_heuristic_depparse_v1"

        validation = validate_tree(parsed)
        if not original.strip():
            warnings.append("EMPTY_TEXT: aucun arc a produire.")

        return {
            "schema_version": "1.0",
            "module": "M08",
            "language": language,
            "engine": resolved,
            "model": model,
            "model_trained": resolved == "stanza_depparse",
            "confidence_available": False,
            "uas": None,
            "las": None,
            "metric_note": (
                "Aucune metrique UAS/LAS n'est revendiquee pour l'heuristique; "
                "l'execution Stanza presente n'a pas ete evaluee sur un treebank."
            ),
            "tokens": parsed,
            "tree": render_tree(parsed),
            "bracket": render_bracket(parsed),
            "validation": validation,
            "arc_count": max(0, len(parsed) - 1),
            "stanza": _stanza_depparse_status(self._stanza_dir()),
            "warnings": warnings,
        }


__all__ = ["DependencyParser", "content_word_ids"]


def content_word_ids(tokens: list[dict[str, Any]]) -> list[int]:
    return [int(token["id"]) for token in tokens if token.get("upos") in CONTENT_UPOS]

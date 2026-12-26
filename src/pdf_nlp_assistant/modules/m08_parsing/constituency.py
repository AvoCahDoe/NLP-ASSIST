"""M08 - constituency parsing investigation (Benepar), academic only.

Benepar is English-only. It is not installed and no weights are present locally,
so constituency parsing is explicitly unavailable for **all** languages here.
It is never claimed as supported for Arabic or French.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _patch_benepar_transformers_compat() -> None:
    try:
        from transformers import T5Tokenizer
        if not hasattr(T5Tokenizer, "build_inputs_with_special_tokens"):
            def build_inputs_with_special_tokens(
                self,
                token_ids_0: list[int],
                token_ids_1: list[int] | None = None,
            ) -> list[int]:
                eos = [self.eos_token_id] if self.eos_token_id is not None else []
                output = list(token_ids_0) + eos
                if token_ids_1 is not None:
                    output += list(token_ids_1) + eos
                return output
            T5Tokenizer.build_inputs_with_special_tokens = build_inputs_with_special_tokens
    except Exception:
        return


def benepar_status(weights_dir: str | Path | None = None) -> dict[str, Any]:
    try:
        import benepar  # noqa: F401

        version = getattr(benepar, "__version__", None)
        installed = True
    except Exception:
        version = None
        installed = False
    directory = Path(weights_dir) if weights_dir else None
    weights: list[str] = []
    if directory and directory.exists():
        weights = sorted(path.name for path in directory.iterdir())
    return {
        "installed": installed,
        "version": version,
        "weights_dir": str(directory) if directory else None,
        "weights_present": bool(weights),
        "weights": weights[:10],
        "supported_languages": ["en"] if installed and weights else [],
        "reason": (
            None
            if installed and weights
            else "BENEPAR_NOT_INSTALLED_OR_NO_WEIGHTS"
        ),
        "note": (
            "Benepar est reserve a une demonstration academique anglaise. "
            "Il n'est ni supporte ni revendique pour l'arabe ou le francais."
        ),
    }


class ConstituencyParser:
    """Explicit refusal-by-status when Benepar/weights are absent."""

    def __init__(
        self,
        *,
        weights_dir: str | Path = "storage/models/benepar",
    ) -> None:
        self.weights_dir = Path(weights_dir)

    def capabilities(self) -> dict[str, Any]:
        status = benepar_status(self.weights_dir)
        return {
            "engine": "benepar",
            "academic_only": True,
            "available": bool(status["installed"] and status["weights_present"]),
            "supported_languages": status["supported_languages"],
            "unsupported_languages": ["ar", "fr"],
            "status": status,
        }

    def analyze(self, text: str | None, *, language: str | None = None) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        status = benepar_status(self.weights_dir)
        warnings: list[str] = []
        if language in {"ar", "fr"}:
            warnings.append(
                f"CONSTITUENCY_UNSUPPORTED_LANGUAGE: Benepar ne supporte pas {language!r}."
            )
        tree = None
        if status["installed"] and status["weights_present"] and language == "en":
            try:  # pragma: no cover - only with real local Benepar + weights
                import benepar
                import spacy
                _patch_benepar_transformers_compat()
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")
                if not nlp.has_pipe("benepar"):
                    nlp.add_pipe("benepar", config={"model": str(self.weights_dir)})
                doc = nlp(original)
                for sentence in doc.sents:
                    tree = sentence._.parse_string
                    break
            except Exception as exc:
                warnings.append(f"BENEPAR_INFERENCE_FAILED: {type(exc).__name__}: {exc}")
        if tree is None and not warnings:
            warnings.append(
                "CONSTITUENCY_UNAVAILABLE: Benepar/poids absents; aucune analyse "
                "de constituants n'est produite."
            )
        return {
            "schema_version": "1.0",
            "module": "M08",
            "task": "CONSTITUENCY_PARSING",
            "language": language,
            "engine": "benepar",
            "academic_only": True,
            "available": tree is not None,
            "model": "benepar",
            "model_trained": False,
            "tree": tree,
            "supported_languages": status["supported_languages"],
            "unsupported_languages": ["ar", "fr"],
            "status": status,
            "warnings": warnings,
        }


__all__ = ["ConstituencyParser", "benepar_status"]

"""Academic NER demonstrations, kept strictly separate from production.

Implemented demonstrations that really run without pretrained weights:

* rule / regex NER (see :mod:`m06_ner.rules`);
* spaCy ``Matcher`` and ``PhraseMatcher`` over a blank tokenizer;
* an HMM trained on bounded local data (see :mod:`m06_ner.hmm`).

Techniques that require libraries or weights not present locally are reported
honestly (``available: false``) instead of returning fabricated predictions:
``DependencyMatcher`` needs a dependency parser, CRF needs ``crfsuite``,
Bi-LSTM-CRF needs ``torch`` and Transformer NER needs ``transformers`` plus
local weights. Nothing is downloaded and no model is claimed to be trained.
"""

from __future__ import annotations

from typing import Any

DOC_PREFIX = "DEMO"


def spacy_status() -> dict[str, Any]:
    try:
        import spacy

        return {
            "available": True,
            "version": getattr(spacy, "__version__", None),
            "pipelines": ["blank_tokenizer"],
            "trained_pipelines": [],
        }
    except Exception as exc:  # pragma: no cover - environment defence
        return {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def crf_status() -> dict[str, Any]:
    for module_name in ("sklearn_crfsuite", "crfsuite"):
        try:
            module = __import__(module_name)
            return {
                "available": True,
                "module": module_name,
                "version": getattr(module, "__version__", None),
                "trained": False,
                "note": "CRF library importable but no CRF demo is trained in Phase 06.3.",
            }
        except Exception:
            continue
    return {
        "available": False,
        "module": None,
        "trained": False,
        "reason": "CRF_LIBRARY_NOT_INSTALLED",
    }


def bilstm_crf_status() -> dict[str, Any]:
    try:
        import torch

        return {
            "available": False,
            "torch_version": getattr(torch, "__version__", None),
            "trained": False,
            "reason": "NO_BILSTM_CRF_WEIGHTS_OR_TRAINING_CODE",
        }
    except Exception:
        return {
            "available": False,
            "torch_version": None,
            "trained": False,
            "reason": "TORCH_NOT_INSTALLED",
        }


def transformer_ner_status() -> dict[str, Any]:
    try:
        import transformers

        version = getattr(transformers, "__version__", None)
    except Exception:
        return {
            "available": False,
            "transformers_version": None,
            "trained": False,
            "reason": "TRANSFORMERS_NOT_INSTALLED",
        }
    return {
        "available": False,
        "transformers_version": version,
        "trained": False,
        "reason": "NO_LOCAL_NER_WEIGHTS",
        "note": (
            "transformers is importable but no NER checkpoint is present under "
            "storage/models/ner; no inference is faked."
        ),
    }


def _blank_pipeline(language: str | None):
    import spacy

    code = {"ar": "ar", "fr": "fr", "en": "en"}.get(language or "", "xx")
    try:
        return spacy.blank(code)
    except Exception:
        return spacy.blank("xx")


def spacy_matcher_demo(text: str, language: str | None = None) -> dict[str, Any]:
    """Run a real spaCy ``Matcher`` demo on a blank tokenizer."""

    status = spacy_status()
    if not status["available"]:
        return {"available": False, "reason": status.get("error"), "matches": []}
    try:
        from spacy.matcher import Matcher

        nlp = _blank_pipeline(language)
        matcher = Matcher(nlp.vocab)
        matcher.add(
            "PERSON_TITLE",
            [
                [
                    {"LOWER": {"IN": ["président", "president", "monsieur", "madame", "mr", "mrs"]}},
                    {"IS_TITLE": True},
                    {"IS_TITLE": True, "OP": "?"},
                ]
            ],
        )
        matcher.add(
            "ORG_ACRONYM",
            [[{"TEXT": {"REGEX": "^[A-Z]{2,6}$"}}]],
        )
        doc = nlp(text)
        matches = []
        for match_id, start, end in matcher(doc):
            span = doc[start:end]
            matches.append(
                {
                    "pattern": nlp.vocab.strings[match_id],
                    "text": span.text,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                }
            )
        return {
            "available": True,
            "engine": "spacy.Matcher",
            "pipeline": nlp.meta.get("name", "blank"),
            "matches": matches,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "matches": [],
        }


def spacy_phrase_matcher_demo(text: str, language: str | None = None) -> dict[str, Any]:
    """Run a real spaCy ``PhraseMatcher`` demo over transparent phrases."""

    status = spacy_status()
    if not status["available"]:
        return {"available": False, "reason": status.get("error"), "matches": []}
    try:
        from spacy.matcher import PhraseMatcher

        nlp = _blank_pipeline(language)
        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        phrases = ["nations unies", "world bank", "banque mondiale", "الأمم المتحدة", "paris", "rabat"]
        matcher.add("DEMO_PHRASES", [nlp.make_doc(phrase) for phrase in phrases])
        doc = nlp(text)
        matches = []
        for match_id, start, end in matcher(doc):
            span = doc[start:end]
            matches.append(
                {
                    "pattern": nlp.vocab.strings[match_id],
                    "text": span.text,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                }
            )
        return {
            "available": True,
            "engine": "spacy.PhraseMatcher",
            "phrases": phrases,
            "matches": matches,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "matches": [],
        }


def spacy_dependency_matcher_status() -> dict[str, Any]:
    """``DependencyMatcher`` requires a parser; report it as unsupported here."""

    return {
        "available": False,
        "engine": "spacy.DependencyMatcher",
        "reason": "NO_DEPENDENCY_PARSER_PIPELINE",
        "note": (
            "spacy.blank() has no parser, so DependencyMatcher cannot run. "
            "No trained spaCy pipeline is installed."
        ),
    }


def academic_demonstrations(text: str, language: str | None = None) -> dict[str, Any]:
    """Return the status and live output of every academic NER technique."""

    return {
        "note": (
            "Ces techniques sont academiques et separees de la production. "
            "Aucune n'est presentee comme entrainee si elle ne l'est pas."
        ),
        "rule_based": {
            "available": True,
            "engine": "rule_regex_gazetteer_v1",
            "status": "IMPLEMENTED_AND_TESTED",
        },
        "spacy_matcher": {
            **spacy_status(),
            "demo": spacy_matcher_demo(text, language),
        },
        "spacy_phrase_matcher": {
            **spacy_status(),
            "demo": spacy_phrase_matcher_demo(text, language),
        },
        "spacy_dependency_matcher": spacy_dependency_matcher_status(),
        "hmm": {
            "available": True,
            "engine": "hmm_first_order_viterbi",
            "status": "IMPLEMENTED_AND_TESTED",
            "note": "Entraine sur des echantillons locaux bornes (AdminSet/ANERCorp).",
        },
        "crf": crf_status(),
        "bilstm_crf": bilstm_crf_status(),
        "transformer": transformer_ner_status(),
    }


__all__ = [
    "spacy_status",
    "crf_status",
    "bilstm_crf_status",
    "transformer_ner_status",
    "spacy_matcher_demo",
    "spacy_phrase_matcher_demo",
    "spacy_dependency_matcher_status",
    "academic_demonstrations",
]

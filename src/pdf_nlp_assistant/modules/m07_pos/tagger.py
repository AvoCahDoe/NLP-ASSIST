"""M07 - UPOS/XPOS/FEATS POS tagging with honest model availability.

Stanza + UD pipelines are the intended production path, but no Stanza package or
UD model weights are installed locally, so that path is reported as unavailable.
A real first-order HMM is trained on bounded local UD splits as an academic
statistical tagger, and a transparent rule-based heuristic is kept as the last
resort. XPOS/FEATS are never fabricated: they are ``None`` unless a real UD
model produced them.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m04_preprocessing.stem_lemma import lemmatize_token
from pdf_nlp_assistant.modules.m04_preprocessing.tokenize import tokenize_words
from pdf_nlp_assistant.modules.m07_pos.hmm import HMMSequenceTagger, UPOS_LABELS, token_metrics
from pdf_nlp_assistant.modules.m07_pos.rules import heuristic_upos
from pdf_nlp_assistant.modules.m07_pos.ud import load_sentences, treebank_status

SUPPORTED_ENGINES = ("auto", "stanza", "hmm", "rules")
STANZA_MODEL_PACKAGES = {
    "ar": "padt_nocharlm",
    "fr": "gsd_nocharlm",
    "en": "ewt_nocharlm",
}
NON_WORD_UPOS = {
    "punct": "PUNCT",
    "number": "NUM",
    "url": "SYM",
    "email": "SYM",
    "emoji": "SYM",
    "other": "X",
}


def stanza_status(models_dir: str | Path | None = None) -> dict[str, Any]:
    try:
        import stanza

        version = getattr(stanza, "__version__", None)
    except Exception:
        return {
            "available": False,
            "version": None,
            "reason": "STANZA_NOT_INSTALLED",
            "models_dir": str(models_dir) if models_dir else None,
        }
    directory = Path(models_dir) if models_dir else None
    packages: list[str] = []
    if directory and directory.exists():
        packages = sorted(path.name for path in directory.iterdir() if path.is_dir())
    return {
        "available": bool(packages),
        "version": version,
        "reason": None if packages else "NO_LOCAL_STANZA_UD_MODELS",
        "models_dir": str(directory) if directory else None,
        "packages": packages,
        "note": "Aucun modele n'est telecharge automatiquement (download_method=None).",
    }


class PosTagger:
    """Language-aware POS facade: Stanza -> HMM -> rules, never fabricated."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        limits: LinguisticSettings | None = None,
        project_root: Path | str | None = None,
    ) -> None:
        self.settings = settings
        self.limits = limits or (settings.linguistic if settings is not None else LinguisticSettings())
        self.project_root = Path(
            project_root
            or (settings.project_root if settings is not None else Path.cwd())
        )

    def _ud_root(self) -> Path:
        if self.settings is not None:
            return self.settings.resolve_path(self.settings.linguistic.ud_datasets_dir)
        return self.project_root / "DATASETS" / "parsing"

    def _stanza_dir(self) -> Path:
        if self.settings is not None:
            return self.settings.resolve_path(self.settings.linguistic.ud_models_dir)
        return self.project_root / "storage" / "models" / "stanza"

    def _stanza_ready_languages(self) -> list[str]:
        directory = self._stanza_dir()
        if not directory.exists():
            return []
        ready = []
        for language in ("ar", "fr", "en"):
            if any(directory.glob(f"*{language}*")):
                ready.append(language)
        return ready

    def capabilities(self) -> dict[str, Any]:
        status = stanza_status(self._stanza_dir())
        return {
            "supported_languages": ["ar", "fr", "en"],
            "upos_labels": list(UPOS_LABELS),
            "engines": {
                "stanza": {
                    **status,
                    "available": status["available"],
                    "ready_languages": self._stanza_ready_languages(),
                    "confidence_available": False,
                },
                "hmm": {
                    "available": self._hmm_available(),
                    "model": "hmm_first_order_viterbi_upos",
                    "training_data": {
                        "ar": "UD_Arabic-PADT",
                        "fr": "UD_French-GSD",
                        "en": "UD_English-EWT",
                    },
                    "confidence_available": False,
                },
                "rules": {
                    "available": True,
                    "model": "heuristic_rules_v1",
                    "confidence_available": False,
                },
            },
            "treebanks": treebank_status(self._ud_root()),
            "annotations_policy": (
                "UPOS peut etre predit. XPOS/FEATS restent null sans modele UD reel; "
                "aucune annotation n'est inventee."
            ),
        }

    def _hmm_available(self) -> bool:
        if not self.limits.enable_hmm_pos:
            return False
        return bool(treebank_status(self._ud_root()))

    @lru_cache(maxsize=4)
    def _hmm_bundle(
        self, language: str, root: str, train_cap: int, eval_cap: int
    ) -> dict[str, Any]:
        if language not in {"ar", "fr", "en"}:
            return {"available": False, "reason": "UNSUPPORTED_LANGUAGE"}
        train = load_sentences(language, "train", limit=train_cap, root=root)
        evaluation = load_sentences(language, "dev", limit=eval_cap, root=root)
        if not evaluation:
            evaluation = load_sentences(language, "test", limit=eval_cap, root=root)
        sequences = [
            [(token.form, token.upos) for token in sentence.tokens if token.upos]
            for sentence in train
            if sentence.tokens
        ]
        sequences = [sequence for sequence in sequences if sequence]
        if not sequences:
            return {
                "available": False,
                "reason": "UD_TRAINING_SPLIT_NOT_FOUND",
                "language": language,
            }
        tagger = HMMSequenceTagger.train(sequences)
        metrics: dict[str, Any] | None = None
        if evaluation:
            gold = [[token.upos for token in sentence.tokens] for sentence in evaluation]
            predicted = [
                tagger.decode([token.form for token in sentence.tokens])
                for sentence in evaluation
            ]
            metrics = token_metrics(gold, predicted)
            metrics["language"] = language
            metrics["split"] = (
                f"UD train first {len(train)} sentences, dev/test first "
                f"{len(evaluation)} sentences (bounded)"
            )
            metrics["metric_scope"] = "in_domain_holdout"
        return {
            "available": True,
            "language": language,
            "trained_sentences": len(train),
            "trained_tokens": tagger.trained_tokens,
            "states": tagger.states,
            "metrics": metrics,
            "tagger": tagger,
        }

    def evaluate(self, language: str | None = None) -> dict[str, Any]:
        targets = ["ar", "fr", "en"] if language in (None, "auto", "mixed") else [language]
        results: dict[str, Any] = {}
        root = str(self._ud_root())
        for code in targets:
            if code not in {"ar", "fr", "en"}:
                continue
            bundle = self._hmm_bundle(
                code,
                root,
                self.limits.hmm_pos_train_sentences,
                self.limits.hmm_pos_eval_sentences,
            )
            results[code] = {key: value for key, value in bundle.items() if key != "tagger"}
        return {
            "module": "M07",
            "note": (
                "HMM reel entraine sur des splits UD locaux bornes. Stanza indisponible "
                "localement; aucune metrique Stanza n'est inventee."
            ),
            "stanza": stanza_status(self._stanza_dir()),
            "results": results,
            "treebanks": treebank_status(root),
        }

    # -- inference ----------------------------------------------------
    def _base_tokens(self, text: str, language: str | None) -> list[dict[str, Any]]:
        tokens: list[dict[str, Any]] = []
        for token in tokenize_words(text, language):
            tokens.append(
                {
                    "id": int(token["index"]) + 1,
                    "text": token["text"],
                    "start": int(token["start"]),
                    "end": int(token["end"]),
                    "kind": token["kind"],
                    "is_word": bool(token["is_word"]),
                }
            )
        return tokens

    def _annotate_tokens(
        self,
        text: str,
        language: str | None,
        upos_sequence: list[str] | None,
        *,
        source: str,
        model: str,
    ) -> list[dict[str, Any]]:
        tokens = self._base_tokens(text, language)
        word_indices = [index for index, token in enumerate(tokens) if token["is_word"]]
        predictions = upos_sequence or []
        for position, index in enumerate(word_indices):
            token = tokens[index]
            token["upos"] = (
                predictions[position]
                if position < len(predictions)
                else heuristic_upos(str(token["text"]), language)
            )
            token["xpos"] = None
            token["feats"] = None
            token["head"] = None
            token["deprel"] = None
            lemma = lemmatize_token(str(token["text"]), language, upos=token["upos"])
            token["lemma"] = lemma["lemma"]
            token["lemma_source"] = lemma["source"]
            token["source"] = source
            token["confidence"] = None
            token["model"] = model
        for token in tokens:
            if token["is_word"]:
                continue
            token["upos"] = NON_WORD_UPOS.get(str(token["kind"]), "X")
            token["xpos"] = None
            token["feats"] = None
            token["head"] = None
            token["deprel"] = None
            token["lemma"] = None
            token["lemma_source"] = "none"
            token["source"] = source
            token["confidence"] = None
            token["model"] = model
        return tokens

    def _run_stanza(self, text: str, language: str | None) -> dict[str, Any] | None:
        """Attempt real Stanza inference *only* if a local pipeline exists."""

        status = stanza_status(self._stanza_dir())
        if not status["available"] or language not in self._stanza_ready_languages():
            return None
        try:
            import stanza

            nlp = stanza.Pipeline(
                lang=language,
                dir=str(self._stanza_dir()),
                processors="tokenize,pos,lemma",
                package=STANZA_MODEL_PACKAGES[language],
                tokenize_pretokenized=False,
                download_method=None,
                use_gpu=False,
            )
            document = nlp(text)
            tokens: list[dict[str, Any]] = []
            for sentence in document.sentences:
                for word in sentence.words:
                    start = getattr(word, "start_char", None)
                    end = getattr(word, "end_char", None)
                    tokens.append(
                        {
                            "id": int(word.id),
                            "text": word.text,
                            "start": start,
                            "end": end,
                            "kind": "word",
                            "is_word": True,
                            "upos": word.upos,
                            "xpos": word.xpos,
                            "feats": word.feats,
                            "head": word.head,
                            "deprel": word.deprel,
                            "lemma": word.lemma,
                            "lemma_source": "stanza",
                            "source": "stanza",
                            "confidence": None,
                            "model": "stanza_ud",
                        }
                    )
            return {
                "tokens": tokens,
                "engine": "stanza",
                "model": "stanza_ud",
                "source": "stanza",
            }
        except Exception:  # pragma: no cover - only with real local models
            return None

    def analyze(
        self,
        text: str | None,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_eval: bool = False,
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Moteur POS inconnu: {engine!r}. Valeurs: {', '.join(SUPPORTED_ENGINES)}."
            )
        warnings: list[str] = []
        tokens: list[dict[str, Any]] | None = None
        metrics_info: dict[str, Any] | None = None
        resolved = "auto" if engine in ("auto", "stanza") else engine
        model = "heuristic_rules_v1"
        source = "rules"

        if engine in ("auto", "stanza"):
            stanza_result = self._run_stanza(original, language)
            if stanza_result is not None:
                resolved = "stanza"
                model = str(stanza_result["model"])
                source = str(stanza_result["source"])
                tokens = stanza_result["tokens"]  # type: ignore[assignment]
            elif engine == "stanza":
                warnings.append(
                    "STANZA_UNAVAILABLE: aucun modele UD local; repli explicite."
                )

        if tokens is None and resolved != "stanza":
            if (
                engine != "rules"
                and self.limits.enable_hmm_pos
                and self._hmm_available()
                and language in {"ar", "fr", "en"}
            ):
                bundle = self._hmm_bundle(
                    language,
                    str(self._ud_root()),
                    self.limits.hmm_pos_train_sentences,
                    self.limits.hmm_pos_eval_sentences,
                )
                if bundle.get("available"):
                    word_tokens = [
                        token for token in self._base_tokens(original, language) if token["is_word"]
                    ]
                    tags = bundle["tagger"].decode([str(token["text"]) for token in word_tokens])
                    tokens = self._annotate_tokens(
                        original,
                        language,
                        tags,
                        source="hmm",
                        model="hmm_first_order_viterbi_upos",
                    )
                    resolved = "hmm"
                    model = "hmm_first_order_viterbi_upos"
                    source = "hmm"
                    if include_eval:
                        metrics_info = {
                            key: value for key, value in bundle.items() if key != "tagger"
                        }
            if tokens is None:
                resolved = "rules"
                model = "heuristic_rules_v1"
                source = "rules"
                tokens = self._annotate_tokens(
                    original,
                    language,
                    None,
                    source="rules",
                    model="heuristic_rules_v1",
                )
                if self._hmm_available():
                    warnings.append(
                        "HMM_POS_UNAVAILABLE_FOR_LANGUAGE: repli sur les regles."
                    )
                else:
                    warnings.append(
                        "HMM_POS_UNAVAILABLE: donnees UD locales absentes; regles utilisees."
                    )

        # Keep academic HMM evaluation available alongside production Stanza
        # output when explicitly requested; HMM results never replace tokens.
        if resolved == "stanza" and include_eval and language in {"ar", "fr", "en"}:
            bundle = self._hmm_bundle(
                language,
                str(self._ud_root()),
                self.limits.hmm_pos_train_sentences,
                self.limits.hmm_pos_eval_sentences,
            )
            if bundle.get("available"):
                metrics_info = {
                    key: value for key, value in bundle.items() if key != "tagger"
                }

        if not original.strip():
            warnings.append("EMPTY_TEXT: aucun token a annoter.")

        return {
            "schema_version": "1.0",
            "module": "M07",
            "language": language,
            "engine": resolved,
            "model": model,
            "model_trained": resolved == "hmm",
            "source": source,
            "upos_available": True,
            "xpos_available": resolved == "stanza",
            "feats_available": resolved == "stanza",
            "confidence_available": False,
            "confidence_note": (
                "Aucune probabilite calibree n'est exposee; confidence vaut null."
            ),
            "tokens": tokens or [],
            "statistics": {
                "token_count": len(tokens or []),
                "word_count": sum(1 for token in (tokens or []) if token["is_word"]),
                "upos_distribution": {
                    label: sum(1 for token in (tokens or []) if token["upos"] == label)
                    for label in sorted({str(token["upos"]) for token in (tokens or [])})
                },
            },
            "evaluation": metrics_info,
            "stanza": stanza_status(self._stanza_dir()),
            "warnings": warnings,
        }


__all__ = ["PosTagger", "SUPPORTED_ENGINES", "UPOS_LABELS", "stanza_status"]

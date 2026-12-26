"""M06 - named entity recognition with explicit production/fallback status.

Production transformer NER uses complete local checkpoints when available and
otherwise reports the missing assets and falls back to a deterministic
rule/regex/gazetteer engine (and optionally a locally trained HMM).
"""

from __future__ import annotations

import importlib.util
import re
import torch
from functools import lru_cache
from pathlib import Path
from typing import Any

from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m04_preprocessing.tokenize import tokenize_words
from pdf_nlp_assistant.modules.m06_ner.academic import academic_demonstrations
from pdf_nlp_assistant.modules.m06_ner.datasets import (
    CANONICAL_FROM_ANER,
    dataset_usage_report,
    load_admin_set,
    load_aner_corp,
)
from pdf_nlp_assistant.modules.m06_ner.hmm import HMMSequenceTagger, bio_spans, entity_metrics
from pdf_nlp_assistant.modules.m06_ner.rules import ENTITY_LABELS, entity_statistics, extract_entities
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.local_weights import (
    cached_transformer_directory,
    has_tokenizer_assets,
    has_transformer_weights,
)

SUPPORTED_ENGINES = ("auto", "rules", "hmm", "production")
NER_CHECKPOINT_REPOSITORIES = {
    "dslim/bert-base-NER": "dslim/bert-base-NER",
    "Davlan/xlm-roberta-base-ner-hrl": "Davlan/xlm-roberta-base-ner-hrl",
    "camembert-base": "Jean-Baptiste/camembert-ner",
    "camelbert-msa": "CAMeL-Lab/bert-base-arabic-camelbert-msa-ner",
}
NER_LOCAL_CHECKPOINTS = {
    "camembert-base": "camembert-ner",
    "camelbert-msa": "camelbert-msa-ner",
}


def _library_available(module_name: str | None) -> bool:
    if not module_name:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _weights_present(directory: Path) -> bool:
    return has_transformer_weights(directory)


def _canonical_transformer_label(label: str) -> str:
    entity_type = label.upper()
    return {
        "PER": "PERSON",
        "PERSON": "PERSON",
        "ORG": "ORGANIZATION",
        "ORGANIZATION": "ORGANIZATION",
        "LOC": "LOCATION",
        "LOCATION": "LOCATION",
    }.get(entity_type, entity_type)

def _model_available_hf(model_id: str) -> bool:
    """Check if a model is cached locally in the Hugging Face Hub cache without loading weights."""
    directory = cached_transformer_directory(model_id)
    return bool(
        directory
        and has_transformer_weights(directory)
        and has_tokenizer_assets(directory)
    )


def _word_offsets(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character positions for each word in text.
    A word is a maximal sequence of non-whitespace characters.
    """
    words: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        # skip whitespace
        while i < n and text[i] in " \t\n\r\f\v":
            i += 1
        if i >= n:
            break
        start = i
        while i < n and text[i] not in " \t\n\r\f\v":
            i += 1
        end = i
        words.append((start, end))
    return words


class NerPipeline:
    """Production-aware NER facade with honest availability reporting."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        registry: ModelRegistry | None = None,
        limits: LinguisticSettings | None = None,
        project_root: Path | str | None = None,
    ) -> None:
        self.settings = settings
        self.limits = limits or (settings.linguistic if settings is not None else LinguisticSettings())
        self.project_root = Path(
            project_root
            or (settings.project_root if settings is not None else Path.cwd())
        )
        if registry is None and settings is not None:
            registry = ModelRegistry.from_yaml(settings.models_file())
        self.registry = registry
        mode = settings.licenses.mode if settings is not None else "ACADEMIC"
        fail_closed = settings.licenses.fail_closed if settings is not None else True
        self.license_gate = LicenseGate(mode, fail_closed=fail_closed)

    # -- paths --------------------------------------------------------
    def _datasets_root(self) -> Path:
        if self.settings is not None:
            return self.settings.resolve_path(self.settings.linguistic.ner_datasets_dir)
        return self.project_root / "DATASETS" / "NER"

    def _weights_root(self) -> Path:
        if self.settings is not None:
            return self.settings.resolve_path(self.settings.linguistic.ner_weights_dir)
        return self.project_root / "storage" / "models" / "ner"

    def _model_directory(self, model_id: str) -> Path:
        local_dir = self._weights_root() / model_id
        if has_transformer_weights(local_dir) and has_tokenizer_assets(local_dir):
            return local_dir

        local_override = NER_LOCAL_CHECKPOINTS.get(model_id)
        if local_override:
            override_dir = self.project_root / "storage" / "models" / local_override
            if has_transformer_weights(override_dir) and has_tokenizer_assets(override_dir):
                return override_dir

        repository = NER_CHECKPOINT_REPOSITORIES.get(model_id, model_id)
        cached_dir = cached_transformer_directory(repository)
        if (
            cached_dir
            and has_transformer_weights(cached_dir)
            and has_tokenizer_assets(cached_dir)
        ):
            return cached_dir
        return local_dir

    @staticmethod
    def _production_model_for_language(
        production: dict[str, Any], language: str | None
    ) -> str | None:
        language_aliases = {
            "arabic": "ar",
            "french": "fr",
            "english": "en",
        }
        code = (language or "").lower().replace("_", "-").split("-", 1)[0]
        code = language_aliases.get(code, code)
        candidates = [
            item
            for item in production["candidates"]
            if item["status"] == "ready"
        ]
        if code in {"ar", "fr", "en"}:
            candidates = [
                item for item in candidates if code in item["supported_languages"]
            ]
        else:
            candidates = [
                item
                for item in candidates
                if {"ar", "fr", "en"}.issubset(item["supported_languages"])
            ]
        preferred_model = {
            "ar": "Davlan/xlm-roberta-base-ner-hrl",
            "fr": "Davlan/xlm-roberta-base-ner-hrl",
            "en": "dslim/bert-base-NER",
        }.get(code)
        if preferred_model:
            preferred = next(
                (item for item in candidates if item["model_id"] == preferred_model),
                None,
            )
            if preferred:
                return preferred["model_id"]
        candidates.sort(
            key=lambda item: (-len(item["supported_languages"]), item["model_id"])
        )
        return candidates[0]["model_id"] if candidates else None

    # -- production / availability -----------------------------------
    def production_status(self) -> dict[str, Any]:
        records = (
            self.registry.production_models_for("NER") if self.registry is not None else []
        )
        weights_root = self._weights_root()
        entries: list[dict[str, Any]] = []
        for record in records:
            decision = self.license_gate.evaluate(record)
            directory = self._model_directory(record.id)
            task_checkpoint = record.id in NER_CHECKPOINT_REPOSITORIES
            weights = _weights_present(directory)
            tokenizer = has_tokenizer_assets(directory)
            library = _library_available(record.import_name) or (
                record.import_name is None
                and _library_available("transformers")
                and _library_available("torch")
                and (
                    _model_available_hf(
                        NER_CHECKPOINT_REPOSITORIES.get(record.id, record.id)
                    )
                    or (weights and tokenizer)
                )
            )
            if not decision.allowed:
                status = "blocked_by_license"
            elif not task_checkpoint:
                status = "task_checkpoint_missing"
            elif not library:
                status = "library_missing"
            elif not weights:
                status = "weights_missing"
            elif not tokenizer:
                status = "tokenizer_missing"
            else:
                status = "ready"
            entries.append(
                {
                    "model_id": record.id,
                    "role": record.role,
                    "architecture": record.architecture,
                    "languages": record.languages,
                    "supported_languages": record.languages,
                    "task_checkpoint_available": task_checkpoint,
                    "license_allowed": decision.allowed,
                    "license_reason": decision.reason,
                    "library_available": library,
                    "weights_present": weights,
                    "tokenizer_present": tokenizer,
                    "weights_path": str(directory if weights else weights_root / record.id),
                    "status": status,
                }
            )
        ready = sorted(
            (entry for entry in entries if entry["status"] == "ready"),
            key=lambda entry: (-len(entry["supported_languages"]), entry["model_id"]),
        )
        return {
            "available": bool(ready),
            "ready_model": ready[0]["model_id"] if ready else None,
            "ready_models": [entry["model_id"] for entry in ready],
            "candidates": entries,
            "reason": None
            if ready
            else "NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES",
            "note": (
                "Aucun poids NER n'est telecharge automatiquement. Sans poids locaux "
                "et bibliotheques compatibles, la production reste explicitement "
                "indisponible et le moteur de regles est utilise."
            ),
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "supported_languages": ["ar", "fr", "en", "mixed"],
            "entity_labels": list(ENTITY_LABELS),
            "production": self.production_status(),
            "engines": {
                "rules": {
                    "available": True,
                    "model": "rule_regex_gazetteer_v1",
                    "trained": False,
                    "confidence_available": False,
                },
                "hmm": {
                    "available": self._hmm_available(),
                    "model": "hmm_first_order_viterbi",
                    "trained": self._hmm_available(),
                    "training_data": "AdminSet-NER (fr), ANERCorp (ar)",
                    "confidence_available": False,
                },
                "production": self.production_status(),
            },
            "academic": {
                "spacy_matcher": "IMPLEMENTED_AND_TESTED",
                "spacy_phrase_matcher": "IMPLEMENTED_AND_TESTED",
                "spacy_dependency_matcher": "NOT_IMPLEMENTED",
                "crf": "NOT_IMPLEMENTED",
                "bilstm_crf": "NOT_IMPLEMENTED",
                "transformer": "IMPLEMENTED",
            },
        }

    def _hmm_available(self) -> bool:
        if not self.limits.enable_hmm_ner_academic:
            return False
        root = self._datasets_root()
        return (root / "AdminSet-NER").exists() or (root / "ANERCorp").exists()

    # -- HMM training / evaluation -----------------------------------
    @lru_cache(maxsize=4)
    def _hmm_bundle(self, language: str, root: str, train_cap: int, eval_cap: int) -> dict[str, Any]:
        """Train and evaluate a bounded HMM. Results are cached per configuration."""

        root_path = Path(root)
        if language == "ar":
            sentences = load_aner_corp(root_path, limit_sentences=train_cap + eval_cap)
            train = sentences[:train_cap]
            evaluation = sentences[train_cap : train_cap + eval_cap]
            dataset_name = "ANERCorp"
            split = (
                f"first {len(train)} sentences train, next {len(evaluation)} sentences eval "
                f"(file order, bounded)"
            )
        else:
            train = load_admin_set(root_path, split="train", limit=train_cap)
            evaluation = load_admin_set(root_path, split="eval", limit=eval_cap)
            dataset_name = "AdminSet-NER"
            split = (
                f"larger shard first {len(train)} rows train, smaller shard "
                f"{len(evaluation)} rows eval (bounded)"
            )
        if not train:
            return {
                "available": False,
                "reason": "TRAINING_DATA_NOT_FOUND",
                "dataset": dataset_name,
                "language": language,
            }
        sequences = [
            list(zip(row["tokens"], row["tags"]))
            for row in train
            if row["tokens"] and len(row["tokens"]) == len(row["tags"])
        ]
        sequences = [sequence for sequence in sequences if sequence]
        if not sequences:
            return {
                "available": False,
                "reason": "NO_VALID_TRAINING_SEQUENCES",
                "dataset": dataset_name,
                "language": language,
            }
        tagger = HMMSequenceTagger.train(sequences)
        metrics: dict[str, Any] | None = None
        if evaluation:
            gold = [row["tags"] for row in evaluation]
            predicted = [
                tagger.decode([token for token in row["tokens"]]) for row in evaluation
            ]
            metrics = entity_metrics(
                gold,
                predicted,
                normalize=lambda label: CANONICAL_FROM_ANER.get(label, label),
            )
            metrics["dataset"] = dataset_name
            metrics["split"] = split
            metrics["metric_scope"] = "in_domain_holdout"
        return {
            "available": True,
            "dataset": dataset_name,
            "language": language,
            "trained_sequences": tagger.trained_sequences,
            "trained_tokens": tagger.trained_tokens,
            "states": tagger.states,
            "split": split,
            "metrics": metrics,
            "tagger": tagger,
        }

    def hmm_evaluation(self, language: str | None = None) -> dict[str, Any]:
        results: dict[str, Any] = {}
        root = str(self._datasets_root())
        targets = ["fr", "ar"] if language in (None, "mixed", "auto") else [language]
        for code in targets:
            if code not in {"fr", "ar"}:
                continue
            bundle = self._hmm_bundle(
                code,
                root,
                self.limits.hmm_ner_train_rows,
                self.limits.hmm_ner_eval_rows,
            )
            results[code] = {
                key: value
                for key, value in bundle.items()
                if key != "tagger"
            }
        return {
            "module": "M06",
            "note": (
                "HMM statistique reel entraine sur des donnees localesbornees. "
                "Les metriques sont des holdouts in-domain, pas des benchmarks externes."
            ),
            "results": results,
            "datasets": dataset_usage_report(root),
        }

    # -- inference ----------------------------------------------------
    def _entities_from_tags(
        self,
        text: str,
        language: str | None,
        model: str,
        source: str,
        tokens: list[dict[str, object]],
        tags: list[str],
    ) -> list[dict[str, object]]:
        entities: list[dict[str, object]] = []
        for raw_label, start_index, end_index in bio_spans([], tags):
            label = CANONICAL_FROM_ANER.get(raw_label, raw_label)
            if label not in ENTITY_LABELS:
                continue
            start = int(tokens[start_index]["start"])
            end = int(tokens[end_index - 1]["end"])
            entities.append(
                {
                    "text": text[start:end],
                    "label": label,
                    "start": start,
                    "end": end,
                    "confidence": None,
                    "confidence_available": False,
                    "model": model,
                    "language": language,
                    "engine": source,
                    "source": source,
                }
            )
        return entities

    def _hmm_extract(
        self, text: str, language: str | None, root: str
    ) -> tuple[list[dict[str, object]], dict[str, Any] | None]:
        code = "ar" if language == "ar" else "fr" if language in {"fr", "en", None, "auto"} else "fr"
        bundle = self._hmm_bundle(
            code,
            root,
            self.limits.hmm_ner_train_rows,
            self.limits.hmm_ner_eval_rows,
        )
        if not bundle.get("available"):
            return [], bundle
        tokens = [token for token in tokenize_words(text, language) if token["is_word"]]
        if not tokens:
            return [], {key: value for key, value in bundle.items() if key != "tagger"}
        tagger = bundle["tagger"]
        tags = tagger.decode([str(token["text"]) for token in tokens])
        entities = self._entities_from_tags(
            text,
            language,
            "hmm_first_order_viterbi",
            "hmm",
            tokens,
            tags,
        )
        return entities, {key: value for key, value in bundle.items() if key != "tagger"}

    def _transformer_ner_extract(
        self, text: str, language: str | None, model_id: str = "dslim/bert-base-NER"
    ) -> tuple[list[dict[str, object]], str]:
        """Run transformer token classification for NER.

        Supports dslim/bert-base-NER and Davlan/xlm-roberta-base-ner-hrl.
        Entity spans use original character offsets.
        Confidence is not calibrated; always null.

        Args:
            text: Input text.
            language: Language code (ar, fr, en).
            model_id: Hugging Face model ID.

        Returns:
            (entities, model_name) tuple.
        """
        from transformers import AutoTokenizer, AutoModelForTokenClassification

        model_dir = self._model_directory(model_id)
        if not has_transformer_weights(model_dir) or not has_tokenizer_assets(model_dir):
            raise FileNotFoundError(
                f"Poids/tokenizer NER incomplets pour {model_id}: {model_dir}"
            )
        tokenizer_obj = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, use_fast=True
        )
        model = AutoModelForTokenClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model.eval()

        position_limit = int(model.config.max_position_embeddings)
        tokenizer_limit = getattr(tokenizer_obj, "model_max_length", None)
        if (
            isinstance(tokenizer_limit, int)
            and 1 < tokenizer_limit < 1_000_000
        ):
            position_limit = min(position_limit, tokenizer_limit)
        if position_limit < 3:
            raise ValueError(f"Limite de positions invalide pour {model_id}: {position_limit}")

        # Overlapping windows keep long documents within the checkpoint position limit.
        encoded = tokenizer_obj(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            padding=True,
            max_length=position_limit,
            stride=min(64, position_limit - 2),
        )

        id2label = model.config.id2label
        entities: list[dict[str, object]] = []

        for window_index in range(encoded["input_ids"].shape[0]):
            offsets = encoded["offset_mapping"][window_index].tolist()
            model_inputs = {
                key: value[window_index : window_index + 1]
                for key, value in encoded.items()
                if key not in {"offset_mapping", "overflow_to_sample_mapping"}
                and isinstance(value, torch.Tensor)
            }
            with torch.no_grad():
                outputs = model(**model_inputs)
                predicted_class_ids = torch.argmax(outputs.logits, dim=2)[0].tolist()

            current_label: str | None = None
            current_start: int | None = None
            current_end: int | None = None

            def finish_entity() -> None:
                if current_label is None or current_start is None or current_end is None:
                    return
                entity_text = text[current_start:current_end]
                if entity_text and any(character.isalnum() for character in entity_text):
                    entities.append(
                        {
                            "text": entity_text,
                            "label": current_label,
                            "start": current_start,
                            "end": current_end,
                            "confidence": None,
                            "confidence_available": False,
                            "model": model_id,
                            "language": language,
                            "engine": "production",
                            "source": "transformer_ner",
                        }
                    )

            for label_id, (start, end) in zip(predicted_class_ids, offsets):
                if start == end:
                    continue
                label = id2label.get(int(label_id), id2label.get(str(label_id), "O"))
                if "-" not in label:
                    finish_entity()
                    current_label = current_start = current_end = None
                    continue
                prefix, raw_type = label.split("-", 1)
                entity_type = _canonical_transformer_label(raw_type)
                if prefix not in {"B", "I"}:
                    finish_entity()
                    current_label = current_start = current_end = None
                elif prefix == "B" or entity_type != current_label:
                    finish_entity()
                    current_label, current_start, current_end = entity_type, start, end
                else:
                    current_end = end
            finish_entity()

        unique_entities = {
            (entity["start"], entity["end"], entity["label"]): entity
            for entity in entities
        }
        entities = sorted(
            unique_entities.values(),
            key=lambda entity: (entity["start"], entity["end"], entity["label"]),
        )

        return entities, model_id

    def analyze(
        self,
        text: str | None,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_academic: bool = False,
        max_entities: int = 500,
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        hmm_info: dict[str, Any] | None = None
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Moteur NER inconnu: {engine!r}. Valeurs: {', '.join(SUPPORTED_ENGINES)}."
            )
        production = self.production_status()
        production_model = self._production_model_for_language(production, language)
        warnings: list[str] = []
        resolved_engine = engine

        # --- Explicit HMM engine path ---
        if engine == "hmm":
            entities, hmm_bundle = self._hmm_extract(original, language, str(self._datasets_root()))
            if hmm_bundle.get("available"):
                model = "hmm_first_order_viterbi"
                resolved_engine = "hmm"
                # Store hmm bundle for payload inclusion
                self._last_hmm_bundle = hmm_bundle
            else:
                warnings.append("HMM_NER_UNAVAILABLE: donnees d'entrainement absentes.")
                entities = extract_entities(original, language)
                model = "rule_regex_gazetteer_v1"
                resolved_engine = "rules"
        # --- Production / Auto engine path ---
        elif engine in ("auto", "production"):
            if production_model:
                resolved_engine = "production"
            else:
                resolved_engine = "rules"
                warnings.append(
                    "PRODUCTION_NER_UNAVAILABLE: aucun checkpoint NER local compatible "
                    "avec la langue; moteur de regles deterministe utilise."
                )

        if resolved_engine == "production":
            # Actually run the transformer NER if model is loaded and available
            if production_model:
                try:
                    entities, model_name = self._transformer_ner_extract(
                        original, language, model_id=production_model
                    )
                    model = model_name
                except Exception as e:
                    # If transformer fails, fall back to rules
                    warnings.append(f"TRANSFORMER_NER_ERROR: {str(e)[:100]}; fallback to rules.")
                    resolved_engine = "rules"
                    entities = extract_entities(original, language)
                    model = "rule_regex_gazetteer_v1"
            else:
                # Production not truly available; fall back to rules
                warnings.append("PRODUCTION_NER_NOT_EXECUTED_IN_THIS_ENVIRONMENT")
                resolved_engine = "rules"
                entities = extract_entities(original, language)
                model = "rule_regex_gazetteer_v1"
        else:
            # engine == "rules" (resolved from auto/production fallback or explicit)
            if resolved_engine == "rules":
                entities = extract_entities(original, language)
                model = "rule_regex_gazetteer_v1"

        if len(entities) > max_entities:
            warnings.append(
                f"ENTITY_LIMIT_REACHED: {len(entities)} entites detectees, "
                f"{max_entities} conservees."
            )
            entities = entities[:max_entities]

        if not original.strip():
            warnings.append("EMPTY_TEXT: aucune entite ne peut etre extraite.")

        # Build payload
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "module": "M06",
            "language": language,
            "engine": resolved_engine,
            "model": model,
            "model_trained": resolved_engine in {"hmm", "production"},
            "confidence_available": False,
            "confidence_note": (
                "Les regles et le HMM ne fournissent pas de probabilites calibrees; "
                "confidence vaut toujours null."
            ),
            "entities": entities,
            "statistics": entity_statistics(entities, len(original)),
            "production": production,
            "warnings": warnings,
        }

        # Include HMM bundle info if available and engine is hmm
        last_hmm_bundle = getattr(self, "_last_hmm_bundle", None)
        if last_hmm_bundle is not None and resolved_engine == "hmm":
            payload["hmm"] = {k: v for k, v in last_hmm_bundle.items() if k != "tagger"}

        if include_academic:
            payload["academic"] = academic_demonstrations(original, language)
        return payload
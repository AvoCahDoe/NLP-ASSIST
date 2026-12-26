"""Phase 06.3 linguistic pipeline and orchestrator executors.

This module composes M04 (preprocessing), M05 (language detection), NER, POS,
dependency parsing and constituency status. The API and the orchestrator share
the same methods, so /api/linguistic/* and the DAG cannot diverge.

The implementation grouping M04-M08 used in Phase 06.3 is **not** a rename of the
DAG modules: the task graph keeps its M04/M05 labels, and ``ModuleResult`` uses
the task module from ``configs/tasks.yaml``. The inner ``module`` field of each
payload reports the implementation grouping.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import TextTooLongError
from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m04_preprocessing import PreprocessOptions, TextPreprocessor
from pdf_nlp_assistant.modules.m05_language import LanguageDetector
from pdf_nlp_assistant.modules.m06_ner import NerPipeline
from pdf_nlp_assistant.modules.m07_pos import PosTagger
from pdf_nlp_assistant.modules.m08_parsing import ConstituencyParser, DependencyParser
from pdf_nlp_assistant.runtime.resources import ResourceManager

SUPPORTED_LANGUAGES = ("ar", "fr", "en")
MAX_WARNINGS = 200


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dedupe_warnings(warnings: list[str]) -> list[str]:
    seen: list[str] = []
    for warning in warnings:
        if warning not in seen:
            seen.append(warning)
    return seen[:MAX_WARNINGS]


class LinguisticPipeline:
    """End-to-end linguistic analysis for Arabic, French, English and mixed."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        preprocessor: TextPreprocessor | None = None,
        detector: LanguageDetector | None = None,
        ner: NerPipeline | None = None,
        pos: PosTagger | None = None,
        parser: DependencyParser | None = None,
        constituency: ConstituencyParser | None = None,
        resources: ResourceManager | None = None,
    ) -> None:
        self.settings = settings
        self.resources = resources
        self.limits = settings.linguistic
        self.preprocessor = preprocessor or TextPreprocessor(settings)
        self.detector = detector or LanguageDetector(settings)
        self.ner = ner or NerPipeline(settings)
        self.pos = pos or PosTagger(settings)
        self.parser = parser or DependencyParser(settings, tagger=self.pos)
        weights = settings.resolve_path(settings.linguistic.constituency_weights_dir)
        self.constituency = constituency or ConstituencyParser(weights_dir=weights)

    # -- individual steps --------------------------------------------
    def preprocess(
        self,
        text: str,
        *,
        language: str | None = "auto",
        options: PreprocessOptions | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.preprocessor.run(text, language=language, options=options)

    def detect_language(
        self,
        text: str,
        *,
        language: str | None = None,
        paragraphs: bool = True,
    ) -> dict[str, Any]:
        return self.detector.detect(text, language_hint=language, paragraphs=paragraphs)

    def ner_analyze(
        self,
        text: str,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_academic: bool = False,
    ) -> dict[str, Any]:
        return self.ner.analyze(
            text,
            language=language,
            engine=engine,
            include_academic=include_academic,
        )

    def pos_analyze(
        self,
        text: str,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_eval: bool = False,
    ) -> dict[str, Any]:
        run = lambda: self.pos.analyze(
            text, language=language, engine=engine, include_eval=include_eval
        )
        if (
            self.resources is None
            or engine not in {"auto", "stanza"}
            or language not in self.pos._stanza_ready_languages()
        ):
            return run()
        self.resources.acquire(
            "stanza", memory_est_mb=900.0, heavy=True, device=["CPU"]
        )
        try:
            return run()
        finally:
            self.resources.release("stanza")

    def dependency_analyze(
        self,
        text: str,
        *,
        language: str | None = None,
        tokens: list[dict[str, Any]] | None = None,
        engine: str = "auto",
    ) -> dict[str, Any]:
        run = lambda: self.parser.analyze(
            text, language=language, tokens=tokens, engine=engine
        )
        if (
            self.resources is None
            or engine not in {"auto", "stanza"}
            or not self.parser._stanza_ready(language)
        ):
            return run()
        self.resources.acquire(
            "stanza", memory_est_mb=900.0, heavy=True, device=["CPU"]
        )
        try:
            return run()
        finally:
            self.resources.release("stanza")

    def constituency_analyze(
        self, text: str, *, language: str | None = None
    ) -> dict[str, Any]:
        return self.constituency.analyze(text, language=language)

    # -- resource policy ---------------------------------------------
    def _check_limits(self, preprocessing: dict[str, Any]) -> None:
        statistics = preprocessing["statistics"]
        if statistics["token_count"] > self.limits.max_tokens:
            raise TextTooLongError(
                f"Trop de tokens: {statistics['token_count']} (limite {self.limits.max_tokens}).",
                details={
                    "token_count": statistics["token_count"],
                    "max_tokens": self.limits.max_tokens,
                },
            )
        if statistics["sentence_count"] > self.limits.max_sentences:
            raise TextTooLongError(
                f"Trop de phrases: {statistics['sentence_count']} "
                f"(limite {self.limits.max_sentences}).",
                details={
                    "sentence_count": statistics["sentence_count"],
                    "max_sentences": self.limits.max_sentences,
                },
            )

    @staticmethod
    def _resolve_effective_language(
        detection: dict[str, Any],
    ) -> tuple[str | None, str | None, list[str]]:
        """Return ``(module_language, dominant_language, warnings)``."""

        language = detection.get("language")
        warnings: list[str] = []
        if language in SUPPORTED_LANGUAGES:
            return str(language), str(language), warnings
        if language == "mixed":
            scores = {
                code: float(detection.get("scores", {}).get(code, 0.0))
                for code in SUPPORTED_LANGUAGES
            }
            dominant = max(scores, key=scores.get) if scores else None
            if dominant is None or scores.get(dominant, 0.0) <= 0:
                dominant = "fr"
            warnings.append(
                "MIXED_LANGUAGE_POS_DEPENDENCY: les modules morphosyntaxiques "
                f"utilisent la langue dominante {dominant!r}; NER reste multilingue."
            )
            return "mixed", dominant, warnings
        return None, None, warnings

    # -- complete analysis -------------------------------------------
    def analyze(
        self,
        text: str | None,
        *,
        language: str | None = "auto",
        options: PreprocessOptions | dict[str, Any] | None = None,
        include_academic: bool = False,
        include_eval: bool = False,
        include_constituency: bool = True,
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        warnings: list[str] = []
        preprocessing = self.preprocess(original, language=language, options=options)
        self._check_limits(preprocessing)
        warnings.extend(preprocessing.get("warnings", []))

        detection = self.detect_language(original, language=language)
        warnings.extend(detection.get("warnings", []))
        module_language, dominant, resolution_warnings = self._resolve_effective_language(
            detection
        )
        warnings.extend(resolution_warnings)

        ner_language = module_language or dominant
        ner_result = self.ner_analyze(
            original,
            language=ner_language,
            engine="auto",
            include_academic=include_academic,
        )
        warnings.extend(ner_result.get("warnings", []))

        syntactic_language = dominant or module_language
        pos_result = self.pos_analyze(
            original,
            language=syntactic_language,
            engine="auto",
            include_eval=include_eval,
        )
        warnings.extend(pos_result.get("warnings", []))

        dependency_result = self.dependency_analyze(
            original,
            language=syntactic_language,
            tokens=pos_result.get("tokens"),
        )
        warnings.extend(dependency_result.get("warnings", []))

        constituency_result = (
            self.constituency_analyze(original, language=syntactic_language)
            if include_constituency
            else None
        )
        if constituency_result is not None:
            warnings.extend(constituency_result.get("warnings", []))

        fingerprint = text_fingerprint(original)
        return {
            "schema_version": "1.0",
            "module": "PHASE_06_3_LINGUISTIC",
            "input": {
                "sha256": fingerprint,
                "char_count": len(original),
                "language_requested": language,
            },
            "language": module_language or dominant,
            "dominant_language": dominant,
            "preprocessing": preprocessing,
            "language_detection": detection,
            "ner": ner_result,
            "pos": pos_result,
            "dependency": dependency_result,
            "constituency": constituency_result,
            "summary": {
                "token_count": preprocessing["statistics"]["token_count"],
                "word_count": preprocessing["statistics"]["word_count"],
                "sentence_count": preprocessing["statistics"]["sentence_count"],
                "entity_count": ner_result["statistics"]["entity_count"],
                "upos_token_count": pos_result["statistics"]["token_count"],
                "dependency_arcs": dependency_result["arc_count"],
                "tree_valid": dependency_result["validation"]["valid"],
                "constituency_available": bool(
                    constituency_result and constituency_result.get("available")
                ),
            },
            "availability": {
                "preprocessing": True,
                "language_detection": True,
                "ner_production": ner_result["production"]["available"],
                "ner_engine": ner_result["engine"],
                "pos_engine": pos_result["engine"],
                "dependency_engine": dependency_result["engine"],
                "constituency_available": bool(
                    constituency_result and constituency_result.get("available")
                ),
            },
            "warnings": _dedupe_warnings(warnings),
        }

    # -- envelopes ----------------------------------------------------
    def preprocessing_envelope(
        self,
        task_id: str,
        module_name: str,
        text: str,
        *,
        language: str | None = "auto",
        options: PreprocessOptions | dict[str, Any] | None = None,
    ) -> ModuleResult:
        result = self.preprocess(text, language=language, options=options)
        return ModuleResult.success(
            task_id,
            module_name,
            language=result["language"],
            input_reference={
                "sha256": text_fingerprint(text),
                "char_count": len(text),
            },
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M04",
                "real_inference": False,
                "engine": "offline_rules_nltk",
            },
        )

    def language_envelope(
        self, task_id: str, module_name: str, text: str, *, language: str | None = None
    ) -> ModuleResult:
        result = self.detect_language(text, language=language)
        return ModuleResult.success(
            task_id,
            module_name,
            language=result["language"],
            input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M05",
                "real_inference": False,
                "method": result["method"],
                "confidence_available": False,
            },
        )

    def ner_envelope(
        self,
        task_id: str,
        module_name: str,
        text: str,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_academic: bool = False,
    ) -> ModuleResult:
        result = self.ner_analyze(
            text, language=language, engine=engine, include_academic=include_academic
        )
        return ModuleResult.success(
            task_id,
            module_name,
            language=result["language"],
            input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M06",
                "real_inference": result["engine"] != "rules",
                "engine": result["engine"],
                "model": result["model"],
                "production_available": result["production"]["available"],
            },
        )

    def pos_envelope(
        self,
        task_id: str,
        module_name: str,
        text: str,
        *,
        language: str | None = None,
        engine: str = "auto",
        include_eval: bool = False,
    ) -> ModuleResult:
        result = self.pos_analyze(
            text, language=language, engine=engine, include_eval=include_eval
        )
        return ModuleResult.success(
            task_id,
            module_name,
            language=result["language"],
            input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M07",
                "real_inference": result["engine"] in {"stanza", "hmm"},
                "engine": result["engine"],
                "model": result["model"],
            },
        )

    def dependency_envelope(
        self,
        task_id: str,
        module_name: str,
        text: str,
        *,
        language: str | None = None,
        tokens: list[dict[str, Any]] | None = None,
        engine: str = "auto",
    ) -> ModuleResult:
        result = self.dependency_analyze(
            text, language=language, tokens=tokens, engine=engine
        )
        return ModuleResult.success(
            task_id,
            module_name,
            language=result["language"],
            input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M08",
                "real_inference": result["engine"] == "stanza_depparse",
                "engine": result["engine"],
                "model": result["model"],
                "uas": result["uas"],
                "las": result["las"],
            },
        )

    def constituency_envelope(
        self, task_id: str, module_name: str, text: str, *, language: str | None = None
    ) -> ModuleResult:
        result = self.constituency_analyze(text, language=language)
        if not result["available"]:
            return ModuleResult.skipped(
                task_id,
                module_name,
                language=language,
                input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
                data=result,
                warnings=result["warnings"] or ["CONSTITUENCY_UNAVAILABLE"],
                execution_metadata={
                    "implementation_module": "M08",
                    "real_inference": False,
                    "engine": "benepar",
                    "academic_only": True,
                },
            )
        return ModuleResult.success(
            task_id,
            module_name,
            language=language,
            input_reference={"sha256": text_fingerprint(text), "char_count": len(text)},
            data=result,
            warnings=result["warnings"],
            execution_metadata={
                "implementation_module": "M08",
                "real_inference": True,
                "engine": "benepar",
                "academic_only": True,
            },
        )


# ---------------------------------------------------------------------------
# Orchestrator executors
# ---------------------------------------------------------------------------
def _context_text(
    context: dict[str, Any] | None = None,
    text_provider: Callable[[str], str] | None = None,
) -> str | None:
    context = context or {}
    for key in ("text", "input_text", "linguistic_text"):
        value = context.get(key)
        if isinstance(value, str) and value.strip():
            return value
    document_id = context.get("document_id")
    provider = context.get("text_provider") or text_provider
    if callable(provider) and document_id:
        try:
            text = provider(document_id)
        except Exception:
            return None
        if isinstance(text, str) and text.strip():
            return text
    preprocessing = context.get("results", {}).get("TEXT_PREPROCESSING")
    if preprocessing is not None:
        original = preprocessing.data.get("original")
        if isinstance(original, str) and original.strip():
            return original
    return None


def _context_language(context: dict[str, Any]) -> str | None:
    for key in ("language", "language_hint"):
        value = context.get(key)
        if isinstance(value, str) and value in SUPPORTED_LANGUAGES:
            return value
    detection = context.get("results", {}).get("LANGUAGE_DETECTION")
    if detection is not None:
        value = detection.language
        if value in SUPPORTED_LANGUAGES:
            return value
    return None


def _missing_text(task) -> ModuleResult:
    return ModuleResult.skipped(
        task.name,
        task.module,
        warnings=["TEXT_CONTEXT_MISSING: aucun texte a analyser pour cette tache."],
        execution_metadata={"placeholder": False, "real_inference": False},
    )


def build_linguistic_executors(
    pipeline: LinguisticPipeline,
    *,
    text_provider: Callable[[str], str] | None = None,
) -> dict[str, Callable[..., ModuleResult]]:
    """Executors for the linguistic DAG nodes (M04/M05 task modules)."""

    def text_preprocessing(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        return pipeline.preprocessing_envelope(
            task.name,
            task.module,
            text,
            language=context.get("language", "auto"),
        )

    def language_detection(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        return pipeline.language_envelope(
            task.name,
            task.module,
            text,
            language=context.get("language"),
        )

    def ner(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        return pipeline.ner_envelope(
            task.name,
            task.module,
            text,
            language=_context_language(context),
            engine=str(context.get("ner_engine", "auto")),
            include_academic=bool(context.get("include_academic", False)),
        )

    def pos(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        return pipeline.pos_envelope(
            task.name,
            task.module,
            text,
            language=_context_language(context),
            engine=str(context.get("pos_engine", "auto")),
            include_eval=bool(context.get("include_eval", False)),
        )

    def dependency(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        tokens = None
        pos_result = context.get("results", {}).get("POS_TAGGING")
        if pos_result is not None:
            tokens = pos_result.data.get("tokens")
        return pipeline.dependency_envelope(
            task.name,
            task.module,
            text,
            language=_context_language(context),
            tokens=tokens,
            engine=str(context.get("dependency_engine", "auto")),
        )

    def constituency(task, context):
        text = _context_text(context, text_provider)
        if not text:
            return _missing_text(task)
        return pipeline.constituency_envelope(
            task.name,
            task.module,
            text,
            language=_context_language(context),
        )

    return {
        "TEXT_PREPROCESSING": text_preprocessing,
        "LANGUAGE_DETECTION": language_detection,
        "NER": ner,
        "POS_TAGGING": pos,
        "DEPENDENCY_PARSING": dependency,
        "CONSTITUENCY_PARSING": constituency,
    }


__all__ = [
    "LinguisticPipeline",
    "build_linguistic_executors",
    "analysis_module_results",
    "text_fingerprint",
    "SUPPORTED_LANGUAGES",
]


def analysis_module_results(
    payload: dict[str, Any],
    module_map: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Wrap an already-computed analysis into ``ModuleResult`` envelopes.

    No inference is repeated here: the payload produced by
    :meth:`LinguisticPipeline.analyze` is simply placed inside the stable
    envelope. ``module_map`` should come from the task graph so the DAG module
    labels are preserved.
    """

    module_map = module_map or {
        "TEXT_PREPROCESSING": "M04",
        "LANGUAGE_DETECTION": "M04",
        "NER": "M05",
        "POS_TAGGING": "M05",
        "DEPENDENCY_PARSING": "M05",
        "CONSTITUENCY_PARSING": "M05",
    }
    reference = {
        "sha256": payload["input"]["sha256"],
        "char_count": payload["input"]["char_count"],
    }
    language = payload.get("language")

    def success(task: str, data: dict[str, Any], implementation: str, **metadata: Any) -> dict[str, Any]:
        return ModuleResult.success(
            task,
            module_map.get(task, "M05"),
            language=language,
            input_reference=dict(reference),
            data=data,
            warnings=list(data.get("warnings", [])),
            execution_metadata={"implementation_module": implementation, **metadata},
        ).model_dump(mode="json")

    envelopes: dict[str, dict[str, Any]] = {
        "TEXT_PREPROCESSING": success(
            "TEXT_PREPROCESSING",
            payload["preprocessing"],
            "M04",
            real_inference=False,
        ),
        "LANGUAGE_DETECTION": success(
            "LANGUAGE_DETECTION",
            payload["language_detection"],
            "M05",
            real_inference=False,
            confidence_available=False,
        ),
        "NER": success(
            "NER",
            payload["ner"],
            "M06",
            real_inference=payload["ner"]["engine"] != "rules",
            engine=payload["ner"]["engine"],
            model=payload["ner"]["model"],
            production_available=payload["ner"]["production"]["available"],
        ),
        "POS_TAGGING": success(
            "POS_TAGGING",
            payload["pos"],
            "M07",
            real_inference=payload["pos"]["engine"] in {"stanza", "hmm"},
            engine=payload["pos"]["engine"],
            model=payload["pos"]["model"],
        ),
        "DEPENDENCY_PARSING": success(
            "DEPENDENCY_PARSING",
            payload["dependency"],
            "M08",
            real_inference=payload["dependency"]["engine"] == "stanza_depparse",
            engine=payload["dependency"]["engine"],
            model=payload["dependency"]["model"],
            uas=None,
            las=None,
        ),
    }
    constituency = payload.get("constituency")
    if constituency is not None:
        if constituency.get("available"):
            envelopes["CONSTITUENCY_PARSING"] = success(
                "CONSTITUENCY_PARSING",
                constituency,
                "M08",
                real_inference=True,
                engine="benepar",
                academic_only=True,
            )
        else:
            envelopes["CONSTITUENCY_PARSING"] = ModuleResult.skipped(
                "CONSTITUENCY_PARSING",
                module_map.get("CONSTITUENCY_PARSING", "M05"),
                language=language,
                input_reference=dict(reference),
                data=constituency,
                warnings=list(constituency.get("warnings", []))
                or ["CONSTITUENCY_UNAVAILABLE"],
                execution_metadata={
                    "implementation_module": "M08",
                    "real_inference": False,
                    "engine": "benepar",
                    "academic_only": True,
                },
            ).model_dump(mode="json")
    return envelopes


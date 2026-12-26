# -*- coding: utf-8 -*-
"""Phase 06.3 linguistic orchestration: complete analysis, limits, DAG wiring."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.contracts.module_result import ModuleStatus
from pdf_nlp_assistant.core.errors import TextTooLongError
from pdf_nlp_assistant.orchestration.orchestrator import Orchestrator
from pdf_nlp_assistant.orchestration.task_graph import TaskDefinition, TaskGraph
from pdf_nlp_assistant.processing.linguistic_pipeline import (
    LinguisticPipeline,
    analysis_module_results,
    build_linguistic_executors,
    text_fingerprint,
)

SAMPLES = {
    "fr": "Le président Emmanuel Macron visite Paris le 12 mai 2024 pour 1,5 milliard d'euros.",
    "en": "The president visited New York on January 5, 2024 at 10:30 AM.",
    "ar": "زار الرئيس الفرنسي مدينة باريس في 12 مايو 2024.",
}


@pytest.fixture(scope="module")
def linguistic(settings):
    return LinguisticPipeline(settings)


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_complete_analysis_all_languages(linguistic, language):
    text = SAMPLES[language]
    result = linguistic.analyze(text, language=language)
    assert result["module"] == "PHASE_06_3_LINGUISTIC"
    assert result["language"] == language
    assert result["input"]["sha256"] == text_fingerprint(text)
    assert result["input"]["char_count"] == len(text)
    for stage in ("preprocessing", "language_detection", "ner", "pos", "dependency"):
        assert result[stage]["module"] in {"M04", "M05", "M06", "M07", "M08"}
    assert result["preprocessing"]["tokens"]
    assert result["pos"]["tokens"]
    assert result["dependency"]["validation"]["valid"] is True
    assert result["summary"]["token_count"] > 0
    assert result["availability"]["constituency_available"] is False
    for entity in result["ner"]["entities"]:
        assert text[entity["start"] : entity["end"]] == entity["text"]


def test_mixed_language_uses_dominant_syntax(linguistic):
    text = (
        "Le président visite Paris.\n\n"
        "رئيس الوزراء يزور القاهرة.\n\n"
        "The minister visited London."
    )
    result = linguistic.analyze(text, language="auto")
    assert result["language_detection"]["mixed"] is True
    assert result["dominant_language"] in {"fr", "ar", "en"}
    assert any(
        warning.startswith("MIXED_LANGUAGE_POS_DEPENDENCY")
        for warning in result["warnings"]
    )
    assert result["dependency"]["validation"]["valid"] is True


def test_empty_text_is_safe_and_explicit(linguistic):
    result = linguistic.analyze("", language="auto")
    assert result["language"] is None
    assert result["preprocessing"]["tokens"] == []
    assert result["ner"]["entities"] == []
    assert result["pos"]["tokens"] == []
    assert result["dependency"]["tokens"] == []
    assert any("EMPTY_TEXT" in warning for warning in result["warnings"])
    assert any("CONSTITUENCY_UNAVAILABLE" in warning for warning in result["warnings"])


def test_token_and_sentence_limits_are_enforced(settings):
    strict = settings.model_copy(deep=True)
    strict.linguistic.max_tokens = 2
    pipeline = LinguisticPipeline(strict)
    with pytest.raises(TextTooLongError) as excinfo:
        pipeline.analyze("Le président visite Paris.", language="fr")
    assert excinfo.value.details["max_tokens"] == 2

    strict_sentences = settings.model_copy(deep=True)
    strict_sentences.linguistic.max_sentences = 1
    pipeline = LinguisticPipeline(strict_sentences)
    with pytest.raises(TextTooLongError):
        pipeline.analyze("Première phrase. Deuxième phrase.", language="fr")


def test_module_results_preserve_task_module_labels(linguistic, graph):
    text = SAMPLES["fr"]
    payload = linguistic.analyze(text, language="fr")
    module_map = {definition.name: definition.module for definition in graph.all()}
    envelopes = analysis_module_results(payload, module_map)
    assert set(envelopes) == {
        "TEXT_PREPROCESSING",
        "LANGUAGE_DETECTION",
        "NER",
        "POS_TAGGING",
        "DEPENDENCY_PARSING",
        "CONSTITUENCY_PARSING",
    }
    for name, envelope in envelopes.items():
        assert envelope["task_id"] == name
        assert envelope["module_name"] == module_map[name]
        assert envelope["schema_version"] == "1.0"
        assert "content" not in envelope["input_reference"]
        assert "raw_text" not in envelope["input_reference"]
    assert envelopes["CONSTITUENCY_PARSING"]["status"] == "SKIPPED"
    assert envelopes["NER"]["execution_metadata"]["implementation_module"] == "M06"


def test_orchestrator_executes_linguistic_dag(settings):
    graph = TaskGraph(
        [
            TaskDefinition(
                name="TEXT_PREPROCESSING",
                module="M04",
                dependencies=[],
                outputs=["preprocessed_text"],
            ),
            TaskDefinition(
                name="LANGUAGE_DETECTION",
                module="M04",
                dependencies=["TEXT_PREPROCESSING"],
                outputs=["language"],
            ),
            TaskDefinition(
                name="NER",
                module="M05",
                dependencies=["TEXT_PREPROCESSING", "LANGUAGE_DETECTION"],
                outputs=["entities"],
            ),
            TaskDefinition(
                name="POS_TAGGING",
                module="M05",
                dependencies=["TEXT_PREPROCESSING", "LANGUAGE_DETECTION"],
                outputs=["pos"],
            ),
            TaskDefinition(
                name="DEPENDENCY_PARSING",
                module="M05",
                dependencies=["POS_TAGGING"],
                outputs=["dependency"],
            ),
            TaskDefinition(
                name="CONSTITUENCY_PARSING",
                module="M05",
                dependencies=["DEPENDENCY_PARSING"],
                outputs=["constituency"],
            ),
        ]
    )
    pipeline = LinguisticPipeline(settings)
    executors = build_linguistic_executors(pipeline)
    orchestrator = Orchestrator(graph, executors)
    plan = orchestrator.plan(["NER", "POS_TAGGING", "DEPENDENCY_PARSING"])
    report = orchestrator.execute(plan, context={"text": SAMPLES["fr"], "language": "fr"})
    assert report.order[-1] in {"NER", "POS_TAGGING", "DEPENDENCY_PARSING"}
    for name in ("TEXT_PREPROCESSING", "LANGUAGE_DETECTION", "NER", "POS_TAGGING", "DEPENDENCY_PARSING"):
        assert report.statuses[name] in {
            ModuleStatus.SUCCESS,
            ModuleStatus.PARTIAL_SUCCESS,
        }, name
    ner = next(result for result in report.results if result.task_id == "NER")
    assert ner.data["entities"]
    assert ner.module_name == "M05"
    assert ner.execution_metadata["implementation_module"] == "M06"


def test_orchestrator_missing_text_is_skipped_not_faked(settings):
    graph = TaskGraph(
        [
            TaskDefinition(
                name="TEXT_PREPROCESSING", module="M04", dependencies=[]
            ),
        ]
    )
    pipeline = LinguisticPipeline(settings)
    orchestrator = Orchestrator(graph, build_linguistic_executors(pipeline))
    report = orchestrator.execute(orchestrator.plan(["TEXT_PREPROCESSING"]))
    result = report.results[0]
    assert result.status == ModuleStatus.SKIPPED
    assert any("TEXT_CONTEXT_MISSING" in warning for warning in result.warnings)

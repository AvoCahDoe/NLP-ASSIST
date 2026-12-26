"""Phase 06.3 linguistic API router.

Routes are namespaced under ``/api/linguistic`` so the existing
``/documents/*`` API stays untouched. Every single-task route returns a
``ModuleResult`` envelope; ``/analyze`` returns the complete analysis plus the
module envelopes.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.processing.linguistic_pipeline import (
    LinguisticPipeline,
    analysis_module_results,
)

Language = Literal["ar", "fr", "en", "auto", "mixed"]
SyntacticLanguage = Literal["ar", "fr", "en", "auto"]
NerEngine = Literal["auto", "rules", "hmm", "production"]
PosEngine = Literal["auto", "stanza", "hmm", "rules"]
ParsingEngine = Literal["auto", "stanza", "academic_heuristic"]

router = APIRouter(prefix="/api/linguistic", tags=["linguistic"])


class TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="Texte a analyser (jamais un chemin de fichier).")
    language: Language | None = None


class PreprocessRequest(TextRequest):
    options: dict[str, Any] | None = None


class NerRequest(TextRequest):
    engine: NerEngine = "auto"
    include_academic: bool = False


class PosRequest(TextRequest):
    engine: PosEngine = "auto"
    include_eval: bool = False


class ParsingRequest(TextRequest):
    engine: ParsingEngine = "auto"


class AnalyzeRequest(TextRequest):
    options: dict[str, Any] | None = None
    include_academic: bool = False
    include_eval: bool = False
    include_constituency: bool = True


class DocumentAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Language | None = None
    options: dict[str, Any] | None = None
    include_academic: bool = False
    include_eval: bool = False
    include_constituency: bool = True


def _state(request: Request):
    return request.app.state.pdfnlp


def _linguistic(state) -> LinguisticPipeline:
    return state.linguistic


def _module_map(state) -> dict[str, str]:
    return {definition.name: definition.module for definition in state.graph.all()}


def _module_json(result: ModuleResult) -> dict[str, Any]:
    return result.model_dump(mode="json")


@router.get("/capabilities", summary="Disponibilite reelle des modules linguistiques")
def capabilities(request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    ner_caps = pipeline.ner.capabilities()
    pos_caps = pipeline.pos.capabilities()
    dep_caps = pipeline.parser.capabilities()
    constituency_caps = pipeline.constituency.capabilities()
    return {
        "schema_version": "1.0",
        "module": "PHASE_06_3_LINGUISTIC",
        "languages": ["ar", "fr", "en", "mixed"],
        "availability": {
            "preprocessing": True,
            "language_detection": True,
            "ner_production": bool(ner_caps["production"]["available"]),
            "ner_engine": (
                "production"
                if ner_caps["production"]["available"]
                else "rules"
            ),
            "pos": (
                "stanza"
                if pos_caps["engines"]["stanza"]["available"]
                else "hmm"
            ),
            "dependency": (
                "stanza"
                if dep_caps["engines"]["stanza_depparse"]["available"]
                else "academic_heuristic"
            ),
            "constituency": bool(constituency_caps["available"]),
        },
        "preprocessing": {
            "available": True,
            "nltk": pipeline.preprocessor.run("test", language="en")["resources"]["nltk"],
            "wordnet": pipeline.preprocessor.run("test", language="en")["resources"]["wordnet"],
        },
        "language_detection": {
            "available": True,
            "method": "script_stopword_heuristic_v1",
            "confidence_available": False,
        },
        "ner": ner_caps,
        "pos": pos_caps,
        "dependency": dep_caps,
        "constituency": constituency_caps,
        "policy": {
            "cpu_only": True,
            "gpu_used": False,
            "automatic_downloads": False,
            "confidence_note": "Aucune confiance calibree n'est inventee.",
        },
    }


@router.get("/datasets", summary="Datasets locaux reellement inspectes")
def datasets(request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return {
        "schema_version": "1.0",
        "ner": pipeline.ner.hmm_evaluation()["datasets"],
        "pos": pipeline.pos.capabilities()["treebanks"],
    }


@router.get("/evaluation/ner", summary="Evaluation HMM NER sur splits locaux bornes")
def evaluation_ner(request: Request) -> dict[str, Any]:
    state = _state(request)
    return _linguistic(state).ner.hmm_evaluation()


@router.get("/evaluation/pos", summary="Evaluation HMM POS sur splits UD locaux bornes")
def evaluation_pos(request: Request) -> dict[str, Any]:
    state = _state(request)
    return _linguistic(state).pos.evaluate()


@router.post("/preprocess", summary="M04 - normalisation et tokenisation")
def preprocess(payload: PreprocessRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.preprocessing_envelope(
            "TEXT_PREPROCESSING",
            "M04",
            payload.text,
            language=payload.language or "auto",
            options=payload.options,
        )
    )


@router.post("/language", summary="M05 - detection de langue")
def language(payload: TextRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.language_envelope(
            "LANGUAGE_DETECTION", "M04", payload.text, language=payload.language
        )
    )


@router.post("/ner", summary="M06 - entites nommees")
def ner(payload: NerRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.ner_envelope(
            "NER",
            "M05",
            payload.text,
            language=payload.language,
            engine=payload.engine,
            include_academic=payload.include_academic,
        )
    )


@router.post("/pos", summary="M07 - etiquetage morphosyntaxique")
def pos(payload: PosRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.pos_envelope(
            "POS_TAGGING",
            "M05",
            payload.text,
            language=payload.language,
            engine=payload.engine,
            include_eval=payload.include_eval,
        )
    )


@router.post("/dependency", summary="M08 - analyse des dependances")
def dependency(payload: ParsingRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.dependency_envelope(
            "DEPENDENCY_PARSING",
            "M05",
            payload.text,
            language=payload.language,
            engine=payload.engine,
        )
    )


@router.post("/constituency", summary="M08 - constituants (Benepar, academique)")
def constituency(payload: TextRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    return _module_json(
        pipeline.constituency_envelope(
            "CONSTITUENCY_PARSING", "M05", payload.text, language=payload.language
        )
    )


@router.post("/analyze", summary="Analyse linguistique complete")
def analyze(payload: AnalyzeRequest, request: Request) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    result = pipeline.analyze(
        payload.text,
        language=payload.language or "auto",
        options=payload.options,
        include_academic=payload.include_academic,
        include_eval=payload.include_eval,
        include_constituency=payload.include_constituency,
    )
    result["module_results"] = analysis_module_results(result, _module_map(state))
    return result


@router.post(
    "/documents/{document_id}/analyze",
    summary="Analyse linguistique du texte extrait d'un PDF",
)
def analyze_document(
    document_id: str, payload: DocumentAnalyzeRequest, request: Request
) -> dict[str, Any]:
    state = _state(request)
    pipeline = _linguistic(state)
    text = state.pipeline.extracted_text(document_id)
    result = pipeline.analyze(
        text,
        language=payload.language or "auto",
        options=payload.options,
        include_academic=payload.include_academic,
        include_eval=payload.include_eval,
        include_constituency=payload.include_constituency,
    )
    result["document_id"] = document_id
    result["module_results"] = analysis_module_results(result, _module_map(state))
    return result


__all__ = ["router"]

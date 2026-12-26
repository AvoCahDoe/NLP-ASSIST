"""Phase 06.5 summarization API endpoints."""
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import ResourceUnavailableError

router = APIRouter(prefix="/api/summarization", tags=["summarization"])


class SummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Texte source; aucun chemin de fichier")
    language: Literal["auto", "ar", "en", "fr"] = "auto"
    length: Literal["short", "medium", "detailed"] = "medium"
    max_sentences: int | None = Field(default=None, ge=1, le=100)
    method: Literal["extractive", "abstractive"] = "extractive"


class DocumentSummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Literal["auto", "ar", "en", "fr"] = "auto"
    length: Literal["short", "medium", "detailed"] = "medium"
    max_sentences: int | None = Field(default=None, ge=1, le=100)
    method: Literal["extractive", "abstractive"] = "extractive"


def _envelope(task_id: str, module: str, data: dict[str, Any], *, document_id: str | None = None) -> dict[str, Any]:
    return ModuleResult.success(task_id=task_id, module_name=module, language=data.get("language"), model_id=data.get("model_id"), input_reference={"document_id": document_id} if document_id else {}, data=data, execution_metadata={"method": data.get("method"), "real_inference": data.get("method") != "extractive_tfidf_sentence_ranking"}).model_dump(mode="json")


def _unavailable(exc: ResourceUnavailableError, *, document_id: str | None = None) -> JSONResponse:
    reason = str(exc.details.get("reason", "MODEL_UNAVAILABLE"))
    code = "LICENSE_BLOCKED" if reason.startswith("LICENSE") else ("RESOURCE_BLOCKED" if reason.startswith("RESOURCE") else "MODEL_UNAVAILABLE")
    status = 403 if code == "LICENSE_BLOCKED" else 503
    envelope = ModuleResult.failure(task_id="SUMMARIZATION", module_name="M08", model_id=exc.details.get("model_id"), input_reference={"document_id": document_id} if document_id else {}, errors=[f"{code}: {exc.message}"], execution_metadata={"real_inference": False}).model_dump(mode="json")
    return JSONResponse(status_code=status, content=envelope)


@router.get("/models")
def models(request: Request) -> dict[str, Any]:
    return request.app.state.pdfnlp.summarization.model_info()


@router.post("/text")
def summarize_text(payload: SummaryRequest, request: Request) -> dict[str, Any]:
    try:
        result = request.app.state.pdfnlp.summarization.summarize(payload.text, language=payload.language, length=payload.length, max_sentences=payload.max_sentences, method=payload.method)
        return _envelope("SUMMARIZATION", "M08", result)
    except ResourceUnavailableError as exc:
        return _unavailable(exc)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/document/{document_id}")
def summarize_document(document_id: str, payload: DocumentSummaryRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.pdfnlp
    text = state.pipeline.extracted_text(document_id)
    try:
        result = state.summarization.summarize(text, language=payload.language, length=payload.length, max_sentences=payload.max_sentences, method=payload.method)
    except ResourceUnavailableError as exc:
        return _unavailable(exc, document_id=document_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _envelope("SUMMARIZATION", "M08", {**result, "document_id": document_id}, document_id=document_id)

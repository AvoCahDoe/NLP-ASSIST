"""Phase 07.2 multilingual translation endpoints using M2M100."""

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import ResourceUnavailableError

router = APIRouter(prefix="/api/translation", tags=["translation"])

Language = Literal["auto", "ar", "en", "fr"]


class TranslationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Source text; no file path")
    source_language: Language = "auto"
    target_language: Literal["ar", "en", "fr"]
    batch_size: int | None = Field(default=None, ge=1, le=16)


class DocumentTranslationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_language: Language = "auto"
    target_language: Literal["ar", "en", "fr"]
    batch_size: int | None = Field(default=None, ge=1, le=16)


def _unavailable(exc: ResourceUnavailableError, *, document_id: str | None = None):
    reason = str(exc.details.get("reason", "MODEL_UNAVAILABLE"))
    code = "LICENSE_BLOCKED" if reason.startswith("LICENSE") else ("RESOURCE_BLOCKED" if reason.startswith("RESOURCE") else "MODEL_UNAVAILABLE")
    status = 403 if code == "LICENSE_BLOCKED" else 503
    envelope = ModuleResult.failure(
        task_id="TRANSLATION",
        module_name="M09",
        model_id=exc.details.get("model_id"),
        input_reference={"document_id": document_id} if document_id else {},
        errors=[f"{code}: {exc.message}"],
        execution_metadata={"real_inference": False},
    ).model_dump(mode="json")
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=status, content=envelope)


def _envelope(data: dict[str, Any], *, document_id: str | None = None) -> dict[str, Any]:
    return ModuleResult.success(
        task_id="TRANSLATION",
        module_name="M09",
        language=data.get("source_language"),
        model_id=data.get("model_id"),
        input_reference={"document_id": document_id} if document_id else {},
        data=data,
        execution_metadata={"method": data.get("method"), "real_inference": True},
    ).model_dump(mode="json")


@router.get("/models")
def models(request: Request) -> dict[str, Any]:
    return request.app.state.pdfnlp.translation.model_info()


@router.post("/text")
def translate_text(payload: TranslationRequest, request: Request):
    try:
        result = request.app.state.pdfnlp.translation.translate(
            payload.text, source_language=payload.source_language, target_language=payload.target_language, batch_size=payload.batch_size
        )
        return _envelope(result)
    except ResourceUnavailableError as exc:
        return _unavailable(exc)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/document/{document_id}")
def translate_document(document_id: str, payload: DocumentTranslationRequest, request: Request):
    state = request.app.state.pdfnlp
    # Get extracted text for the document - try multiple sources
    text = ""
    try:
        text = state.pipeline.extracted_text(document_id)
    except Exception:
        text = ""
    try:
        result = state.translation.translate(text, source_language=payload.source_language, target_language=payload.target_language, batch_size=payload.batch_size)
        return _envelope(result, document_id=document_id)
    except ResourceUnavailableError as exc:
        return _unavailable(exc, document_id=document_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
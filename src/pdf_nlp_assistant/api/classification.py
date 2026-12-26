"""Phase 06.4 classification endpoints."""
from typing import Any, Literal
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/api/classification", tags=["classification"])

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str | None = None
    document_id: str | None = None
    task: Literal["document_type", "domain", "topic"] = "document_type"
    language: Literal["ar", "fr", "en", "auto"] = "auto"
    model: Literal["linear_svm", "naive_bayes", "logistic_regression"] = "linear_svm"

@router.get("/models")
def models(request: Request) -> dict[str, Any]:
    return request.app.state.pdfnlp.classification.info()

@router.post("/predict")
def predict(payload: PredictionRequest, request: Request) -> dict[str, Any]:
    if bool(payload.text) == bool(payload.document_id):
        from fastapi import HTTPException
        raise HTTPException(422, "provide exactly one of text or document_id")
    text = payload.text if payload.text is not None else request.app.state.pdfnlp.pipeline.extracted_text(payload.document_id)
    try:
        return request.app.state.pdfnlp.classification.predict(text, payload.task, payload.model, payload.language)
    except ValueError as exc:
        from fastapi import HTTPException
        raise HTTPException(422, str(exc)) from exc

@router.get("/evaluation/{task}")
def evaluation(task: Literal["document_type", "domain", "topic"], request: Request) -> dict[str, Any]:
    try:
        return request.app.state.pdfnlp.classification.compare(task)
    except ValueError as exc:
        from fastapi import HTTPException
        raise HTTPException(422, str(exc)) from exc

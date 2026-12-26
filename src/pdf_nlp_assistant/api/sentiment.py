"""Sentiment analysis API endpoints for PDF NLP Assistant.

Exposes the three trained IMDB models (LSTM, GRU, SimpleRNN) through
the FastAPI interface.

Endpoints:
- GET /api/sentiment/models - List available models and metadata
- POST /api/sentiment/predict - Predict sentiment for text
- GET /api/sentiment/compare - Compare all three models on same text
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.services.rnn_sentiment_service import (
    predict_sentiment,
    predict_all_models,
    model_availability,
    compare_models as sentiment_model_metadata,
)

router = APIRouter(prefix="/api/sentiment", tags=["sentiment"])


# ---- Pydantic models --------------------------------------------------------

class SentimentPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", repr=False)
    text: str
    model: Literal["lstm", "gru", "simplernn"] = "lstm"


# Rebuild the model to ensure Pydantic v2 schema generation works
SentimentPredictRequest.model_rebuild()


class SentimentCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


# ---- Endpoints --------------------------------------------------------------

@router.get("/models")
def sentiment_models(request: Request) -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "models": model_availability(),
        "metadata": sentiment_model_metadata(),
    }


@router.post("/predict")
def sentiment_predict(request: Request, payload: SentimentPredictRequest) -> Dict[str, Any]:
    """Predict sentiment for the given text using the specified model."""
    status = model_availability()[payload.model]
    if not status["available"]:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_UNAVAILABLE",
                "model_id": status["model_id"],
                "message": status["reason"],
            },
        )
    result = predict_sentiment(payload.text, model_name=payload.model)
    return result


@router.post("/compare")
def sentiment_compare(request: Request, payload: SentimentCompareRequest) -> Dict[str, Any]:
    """Run all three models on the same text and compare results."""
    unavailable = {
        name: status
        for name, status in model_availability().items()
        if not status["available"]
    }
    if unavailable:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_UNAVAILABLE",
                "message": "All three local IMDB sentiment checkpoints are required",
                "models": unavailable,
            },
        )
    results = predict_all_models(payload.text)
    # Determine the majority vote
    positive_count = sum(1 for r in results.values() if r["sentiment"] == "positive")
    negative_count = sum(1 for r in results.values() if r["sentiment"] == "negative")

    return {
        "schema_version": "1.0",
        "text": payload.text,
        "results": results,
        "majority_vote": "positive" if positive_count > negative_count else "negative",
        "positive_model_count": positive_count,
        "negative_model_count": negative_count,
    }
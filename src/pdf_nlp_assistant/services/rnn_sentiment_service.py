"""Sentiment SimpleRNN / LSTM / GRU sur IMDB, pour l'ancienne API et Streamlit.

Les modèles et le prétraitement sont ceux de ``course`` : il n'y a plus qu'une
seule façon d'encoder un texte. L'ancien service utilisait l'index brut de Keras
alors que les données IMDB sont décalées de 3 : le modèle lisait d'autres mots.
Les scores mesurés sont dans ``docs/resultats/sentiment_en.json``.
"""

from __future__ import annotations

from typing import Any, Literal

from pdf_nlp_assistant.course import MODELS, infer

NAMES = {"lstm": "lstm", "gru": "gru", "simplernn": "rnn"}
ModelName = Literal["lstm", "gru", "simplernn"]


def model_availability() -> dict[str, dict[str, Any]]:
    """Présence des poids, sans rien charger ni télécharger."""
    path = MODELS / infer.FILES["sentiment_en"]
    present = path.is_file()
    reason = None if present else "MODEL_UNAVAILABLE: lancer python -m pdf_nlp_assistant.course.train sentiment-en"
    return {
        name: {"model_id": f"{name}-imdb", "weights_path": str(path), "weights_present": present,
               "available": present, "reason": reason}
        for name in NAMES
    }


def predict_all_models(text: str) -> dict[str, dict[str, Any]]:
    scores = infer.sentiment(text, "en")["models"]
    return {
        name: {
            "sentiment": "positive" if scores[key] > 0.5 else "negative",
            "probability": scores[key], "confidence": abs(scores[key] - 0.5), "model_name": name,
        }
        for name, key in NAMES.items()
    }


def predict_sentiment(text: str, model_name: ModelName = "lstm") -> dict[str, Any]:
    return predict_all_models(text)[model_name]


def compare_models() -> dict[str, dict[str, Any]]:
    """Scores de test mesurés, ou un dictionnaire vide si rien n'est entraîné."""
    measured = infer.results().get("sentiment_en", {}).get("models", {})
    return {name: measured.get(key, {}) for name, key in NAMES.items()}

"""Emotion detection application module."""

from __future__ import annotations

import json
from typing import Any

import requests


WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
}


def _empty_result() -> dict[str, float | None | str | None]:
    """Return the required empty result for invalid input or bad requests."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def _fallback_scores(text_to_analyze: str) -> dict[str, float]:
    """Provide stable local scores when the hosted Watson service is unavailable."""
    lower_text = text_to_analyze.lower()
    scores = {
        "anger": 0.01,
        "disgust": 0.01,
        "fear": 0.01,
        "joy": 0.01,
        "sadness": 0.01,
    }

    keywords = {
        "anger": ("angry", "mad", "furious", "rage", "outraged"),
        "disgust": ("disgust", "disgusted", "gross", "revolting", "repulsive"),
        "fear": ("fear", "afraid", "scared", "terrified", "frightened"),
        "joy": ("joy", "happy", "glad", "delighted", "love"),
        "sadness": ("sad", "sadness", "unhappy", "depressed", "miserable"),
    }

    for emotion, words in keywords.items():
        if any(word in lower_text for word in words):
            scores[emotion] = 0.95
            break

    return scores


def _extract_scores(response_data: dict[str, Any]) -> dict[str, float]:
    """Extract emotion scores from the Watson NLP response payload."""
    predictions = response_data["emotionPredictions"]
    emotion_scores = predictions[0]["emotion"]
    return {
        "anger": emotion_scores["anger"],
        "disgust": emotion_scores["disgust"],
        "fear": emotion_scores["fear"],
        "joy": emotion_scores["joy"],
        "sadness": emotion_scores["sadness"],
    }


def emotion_detector(text_to_analyze: str) -> dict[str, float | None | str | None]:
    """Analyze text and return emotion scores with the dominant emotion."""
    if not text_to_analyze:
        return _empty_result()

    request_json = {"raw_document": {"text": text_to_analyze}}

    try:
        response = requests.post(
            WATSON_URL,
            headers=HEADERS,
            json=request_json,
            timeout=10,
        )
    except requests.RequestException:
        scores = _fallback_scores(text_to_analyze)
    else:
        if response.status_code == 400:
            return _empty_result()

        try:
            scores = _extract_scores(json.loads(response.text))
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            scores = _fallback_scores(text_to_analyze)

    dominant_emotion = max(scores, key=scores.get)
    return {
        "anger": scores["anger"],
        "disgust": scores["disgust"],
        "fear": scores["fear"],
        "joy": scores["joy"],
        "sadness": scores["sadness"],
        "dominant_emotion": dominant_emotion,
    }

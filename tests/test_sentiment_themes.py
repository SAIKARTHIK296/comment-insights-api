import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.themes import ThemeEngine


@pytest.fixture(scope="module")
def theme_engine():
    return ThemeEngine()


def test_positive_and_negative_comments_get_topic_and_sentiment(theme_engine):
    positive, _ = theme_engine.predict_text("The nurses were kind and attentive.")
    negative, _ = theme_engine.predict_text("The nurses ignored the call bell repeatedly.")

    assert any(item.name == "nursing care" and item.sentiment == "positive" for item in positive)
    assert any(item.name == "nursing care" and item.sentiment == "negative" for item in negative)


def test_mixed_comment_can_return_both_polarities(theme_engine):
    predictions, _ = theme_engine.predict_text(
        "The nurses were kind and attentive, but they ignored my call bell."
    )

    nursing_sentiments = {item.sentiment for item in predictions if item.name == "nursing care"}
    assert "positive" in nursing_sentiments
    assert "negative" in nursing_sentiments


def test_themes_endpoint_returns_positive_and_negative_tags(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    items = [
        {"id": "positive", "text": "The nurses were kind and attentive."},
        {"id": "negative", "text": "The nurses ignored the call bell repeatedly."},
    ]

    with TestClient(app) as client:
        response = client.post(
            "/v1/themes",
            headers={"Authorization": "Bearer secret-123"},
            json=items,
        )

    assert response.status_code == 200
    results = response.json()
    assert any(theme["name"] == "nursing care" and theme["sentiment"] == "positive" for theme in results[0]["themes"])
    assert any(theme["name"] == "nursing care" and theme["sentiment"] == "negative" for theme in results[1]["themes"])
    assert results[0]["omittedReason"] is None
    assert results[1]["omittedReason"] is None

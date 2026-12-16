import pytest
from fastapi.testclient import TestClient
from app.main import app

ENDPOINTS = ("/v1/comment-quality", "/v1/themes", "/v1/redact")
AUTH_HEADERS = {"Authorization": "Bearer secret-123"}


def _url(endpoint: str) -> str:
    return f"{endpoint}?include_original=true" if endpoint == "/v1/redact" else endpoint


def _assert_text_alignment(endpoint: str, results: list[dict], texts: list[str]) -> None:
    if endpoint == "/v1/redact":
        assert [result["originalText"] for result in results] == texts
    else:
        assert [result["language"] for result in results] == ["sequence-a", "sequence-b", "sequence-c"]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_missing_and_blank_ids_receive_sequential_fallbacks(endpoint, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    texts = ["first feedback", "second feedback", "third feedback"]
    items = [
        {"text": texts[0], "language": "sequence-a"},
        {"id": "", "text": texts[1], "language": "sequence-b"},
        {"id": "   ", "text": texts[2], "language": "sequence-c"},
    ]

    with TestClient(app) as client:
        response = client.post(_url(endpoint), headers=AUTH_HEADERS, json=items)

    assert response.status_code == 200
    results = response.json()
    assert len(results) == len(items)
    assert [result["id"] for result in results] == ["idno_1", "idno_2", "idno_3"]
    _assert_text_alignment(endpoint, results, texts)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_forward_fallback_collision_preserves_ids_and_order(endpoint, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    texts = ["first row feedback", "second row feedback", "third row feedback"]
    items = [
        {"text": texts[0], "language": "sequence-a"},
        {"id": " idno_1 ", "text": texts[1], "language": "sequence-b"},
        {"id": "   ", "text": texts[2], "language": "sequence-c"},
    ]

    with TestClient(app) as client:
        response = client.post(_url(endpoint), headers=AUTH_HEADERS, json=items)

    assert response.status_code == 200
    results = response.json()
    ids = [result["id"] for result in results]
    assert len(results) == len(items)
    assert ids == ["idno_2", "idno_1", "idno_3"]
    assert len(ids) == len(set(ids))
    _assert_text_alignment(endpoint, results, texts)


def test_redaction_offsets_match_original_text_without_request_id(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    original_text = "Please call Dr. Alice Smith at alice.smith@example.com or +91 98765 43210."

    with TestClient(app) as client:
        response = client.post(
            "/v1/redact?view=staff",
            headers=AUTH_HEADERS,
            json=[{"text": original_text}],
        )

    assert response.status_code == 200
    result = response.json()[0]
    assert result["id"] == "idno_1"
    assert result["redactions"]
    for entry in result["redactions"]:
        assert original_text[entry["start"]:entry["end"]] == entry["matchedText"]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_duplicate_explicit_ids_return_422(endpoint, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    items = [
        {"id": " dup_1 ", "text": "first feedback"},
        {"id": "dup_1", "text": "second feedback"},
    ]

    with TestClient(app) as client:
        response = client.post(_url(endpoint), headers=AUTH_HEADERS, json=items)

    assert response.status_code == 422
    assert response.json()["detail"] == "Duplicate explicit item IDs in batch"

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import app


AUTH_HEADERS = {"Authorization": "Bearer secret-123"}


def _history_points():
    start = date(2026, 11, 1)
    return [
        {
            "date": (start + timedelta(days=index)).isoformat(),
            "departmentId": "billing",
            "metric": "complaints",
            "count": 5,
        }
        for index in range(16)
    ]


@pytest.mark.parametrize("wrapped", [False, True])
def test_anomalies_accepts_array_and_points_wrapper(wrapped, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    points = _history_points()
    payload = {"points": points} if wrapped else points

    with TestClient(app) as client:
        response = client.post("/v1/anomalies", headers=AUTH_HEADERS, json=payload)

    assert response.status_code == 200
    assert set(response.json()) == {"flaggedDays", "skippedSeries"}


def test_anomalies_accepts_single_point_and_common_field_aliases(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    point = {
        "Date": "2026-12-01",
        "department_id": "billing",
        "Metric": "complaints",
        "actualCount": 3,
    }

    with TestClient(app) as client:
        response = client.post("/v1/anomalies", headers=AUTH_HEADERS, json=point)

    assert response.status_code == 200
    assert response.json()["skippedSeries"] == [
        {
            "departmentId": "billing",
            "metric": "complaints",
            "reason": "insufficient_history_under_14_days",
            "pointsCount": None,
        }
    ]


def test_anomalies_returns_422_for_invalid_point_values(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    point = {"date": "not-a-date", "departmentId": "billing", "metric": "complaints", "count": -1}

    with TestClient(app) as client:
        response = client.post("/v1/anomalies", headers=AUTH_HEADERS, json=[point])

    assert response.status_code == 422

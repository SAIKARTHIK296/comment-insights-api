import random
from datetime import date, timedelta
import pytest
from fastapi.testclient import TestClient
from app.anomalies import AnomalyEngine
from app.language import LanguageDetector
from app.main import app
from app.quality import QualityEngine
from app.redact import RedactionEngine
from app.schemas import AnomalyPointRequest
from app.themes import ThemeEngine
from generators.gen_redact import DEV_NAMES, HELDOUT_NAMES, make_emirates_id, make_iqama, make_verhoeff_id


def test_startup_refuses_without_token(monkeypatch):
    monkeypatch.delenv("API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="API_TOKEN"):
        with TestClient(app):
            pass


def test_startup_refuses_without_models(monkeypatch, tmp_path):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    monkeypatch.setenv("THEMES_MODEL_PATH", str(tmp_path / "missing.pkl"))
    with pytest.raises(RuntimeError, match="not found"):
        with TestClient(app):
            pass


def test_health_and_auth_guards(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/themes", json=[{"id": "1", "text": "Long wait"}]).status_code == 401
        assert client.post("/v1/redact", json=[{"id": "1", "text": "hi"}]).status_code == 401
        assert client.post("/v1/comment-quality", json=[{"id": "1", "text": "ok"}]).status_code == 401
        assert client.post("/v1/anomalies", json=[]).status_code == 401


def test_themes_clause_splitting_negation_and_empty(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    engine = ThemeEngine()
    preds, _ = engine.predict_text("Doctor explained clearly, but waiting time at OPD was two hours.")
    tags = {(p.name, p.sentiment) for p in preds}
    assert ("waiting time", "negative") in tags
    assert ("doctor communication", "positive") in tags
    neg_preds, _ = engine.predict_text("Reception staff were not rude at all and helped politely.")
    assert any(p.name == "staff behaviour" and p.sentiment == "positive" for p in neg_preds)
    with TestClient(app) as client:
        res = client.post(
            "/v1/themes",
            headers={"Authorization": "Bearer secret-123"},
            json=[{"id": "1", "text": ""}, {"id": "2", "text": "OPD waiting time valare kooduthal aayirunnu."}],
        )
    assert res.status_code == 200
    assert res.json()[0]["omittedReason"] == "missing_or_empty_text"
    assert res.json()[1]["language"] == "manglish"


def test_themes_quality_gate_flags_low_information_and_keyboard_mashing(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    with TestClient(app) as client:
        response = client.post(
            "/v1/themes",
            headers={"Authorization": "Bearer secret-123"},
            json=[
                {"id": "bad", "text": "bad"},
                {"id": "mash", "text": "asdfghjkl qwertyuiop zxcvbnm"},
            ],
        )
    assert response.status_code == 200
    assert [item["omittedReason"] for item in response.json()] == ["low_information", "keyboard_mashing"]


def test_positive_feedback_is_not_marked_as_an_omission(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")

    class EmptyThemeEngine:
        model_version = "themes_v3.0.0"

        def predict_batch(self, texts):
            return [([], None) for _ in texts]

    with TestClient(app) as client:
        client.app.state.theme_engine = EmptyThemeEngine()
        response = client.post(
            "/v1/themes",
            headers={"Authorization": "Bearer secret-123"},
            json=[{"id": "positive", "text": "The experience was wonderful and helpful."}],
        )
    assert response.status_code == 200
    assert response.json()[0]["themes"] == []
    assert response.json()[0]["omittedReason"] is None


@pytest.mark.parametrize("endpoint", ["/v1/comment-quality", "/v1/themes", "/v1/redact"])
def test_comment_endpoints_assign_sequential_ids_when_missing(endpoint, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    items = [{"text": ""}, {"text": ""}, {"text": ""}]

    with TestClient(app) as client:
        response = client.post(
            endpoint,
            headers={"Authorization": "Bearer secret-123"},
            json=items,
        )

    assert response.status_code == 200
    results = response.json()
    assert len(results) == len(items)
    assert [result["id"] for result in results] == ["idno_1", "idno_2", "idno_3"]


@pytest.mark.parametrize("endpoint", ["/v1/comment-quality", "/v1/themes", "/v1/redact"])
def test_comment_endpoints_preserve_explicit_ids_and_avoid_fallback_collisions(endpoint, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    items = [
        {"id": "provided-a", "text": ""},
        {"id": "", "text": ""},
        {"text": ""},
        {"id": "idno_2", "text": ""},
        {"id": "   ", "text": ""},
    ]

    with TestClient(app) as client:
        response = client.post(
            endpoint,
            headers={"Authorization": "Bearer secret-123"},
            json=items,
        )

    assert response.status_code == 200
    results = response.json()
    assert len(results) == len(items)
    ids = [result["id"] for result in results]
    assert ids == ["provided-a", "idno_1", "idno_3", "idno_2", "idno_4"]
    assert len(ids) == len(set(ids))


def test_redaction_without_ids_keeps_span_offsets_aligned_with_original_text(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    original_texts = [
        "Please ask Dr. Alice Smith about the appointment.",
        "Dr. Bob Jones explained the test results.",
        "We met Dr. Carol Lee in the clinic.",
    ]
    items = [{"text": text} for text in original_texts]

    with TestClient(app) as client:
        response = client.post(
            "/v1/redact?view=staff",
            headers={"Authorization": "Bearer secret-123"},
            json=items,
        )

    assert response.status_code == 200
    results = response.json()
    assert len(results) == len(original_texts)
    assert [result["id"] for result in results] == ["idno_1", "idno_2", "idno_3"]
    for original_text, result in zip(original_texts, results):
        assert result["redactions"]
        for entry in result["redactions"]:
            assert original_text[entry["start"]:entry["end"]] == entry["matchedText"]


def test_redaction_entities_hard_negatives_and_disjoint_names():
    assert set(DEV_NAMES).isdisjoint(set(HELDOUT_NAMES))
    rng = random.Random(77)
    engine = RedactionEngine()
    syn_v = make_verhoeff_id(rng, True)
    syn_e = make_emirates_id(rng)
    syn_iq = make_iqama(rng)
    txt = f"Dr. Fatima called +91 98765 43210, +971 50 123 4567, test@example.com, UHID-55412, ID {syn_v}, Emirates ID {syn_e}, Iqama {syn_iq}."
    red, spans, _ = engine.redact_text(txt)
    assert "Dr. [NAME]" in red
    assert {"NAME", "PHONE", "EMAIL", "MRN_UHID", "AADHAAR", "EMIRATES_ID", "IQAMA"}.issubset({s.type for s in spans})
    clean_txt = "Waited 45 mins in Cardiology, paid AED 850 on 14/11/2026 in Room 402 for 500mg tablets."
    assert engine.redact_text(clean_txt)[0] == clean_txt


@pytest.mark.parametrize(
    ("text", "expected_ok"),
    [
        ("", False), ("👍", False), ("12345", False), ("ok", False), ("nil", False),
        ("aaaaaaaa", False), ("asdfghjkl", False), ("hi", False),
        ("Long wait", True), ("Ok service, but billing was slow.", True), ("ഡോക്ടർ നന്നായി സംസാരിച്ചു.", True),
    ],
)
def test_quality_rules(text, expected_ok):
    assert QualityEngine().score_text(text)[0] is expected_ok


def test_anomalies_spike_drop_and_short_series():
    start = date(2026, 9, 1)
    pts = [AnomalyPointRequest(date=start + timedelta(days=i), departmentId="billing", metric="billing", count=5 + (i % 2)) for i in range(30)]
    pts.append(AnomalyPointRequest(date=start + timedelta(days=30), departmentId="billing", metric="billing", count=22))
    pts.append(AnomalyPointRequest(date=start + timedelta(days=31), departmentId="billing", metric="billing", count=0))
    pts.extend([AnomalyPointRequest(date=start + timedelta(days=i), departmentId="tiny", metric="food", count=2) for i in range(5)])
    res = AnomalyEngine().detect(pts)
    flagged_dates = [f.date for f in res.flaggedDays]
    assert start + timedelta(days=30) in flagged_dates
    assert start + timedelta(days=31) not in flagged_dates
    assert len(res.skippedSeries) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Waiting time outside OPD was nearly two hours.", "en"),
        ("ഡോക്ടർ എല്ലാം വളരെ വ്യക്തമായി പറഞ്ഞു തന്നു.", "ml"),
        ("OPD waiting time valare kooduthal aayirunnu pakshe doctor nallathaanu.", "manglish"),
        ("Dr. Vivek Agarwal ke liye 3 ghante OPD mein wait kiya, update nahi diya.", "hinglish"),
        ("Dr. Ananya Sharma aur nurses bahut ache the, lekin staff rude tha.", "hinglish"),
        ("The patient went to the pharmacy and waited for the doctor.", "en"),
        ("बिलिंग काउंटर पर बहुत देर लगी।", "hi"),
        ("وقت الانتظار في العيادة كان طويلا جدا.", "ar"),
        ("👍", "unknown"),
    ],
)
def test_language_detection(text, expected):
    assert LanguageDetector().detect(text) == expected

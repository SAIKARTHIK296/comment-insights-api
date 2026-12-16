import random
import re

import pytest
from fastapi.testclient import TestClient

from app.main import app
from generators.gen_redact import make_emirates_id, make_iqama, make_verhoeff_id


AUTH_HEADERS = {"Authorization": "Bearer secret-123"}


def _post_redact(monkeypatch, items, params=None):
    monkeypatch.setenv("API_TOKEN", "secret-123")
    monkeypatch.setenv("ANONYMIZER_SECRET", "test-anonymizer-secret")
    with TestClient(app) as client:
        return client.post(
            "/v1/redact",
            params=params or {"view": "llm_safe"},
            headers=AUTH_HEADERS,
            json=items,
        )


@pytest.mark.parametrize("text", ["Dr. Gayathri", "dr gayathri", "Doctor Gayathri."])
def test_doctor_code_is_stable_across_requests_and_name_is_hidden(text, monkeypatch):
    first = _post_redact(monkeypatch, [{"text": text}])
    second = _post_redact(monkeypatch, [{"text": "Dr. Gayathri"}])

    assert first.status_code == second.status_code == 200
    first_item = first.json()[0]
    second_item = second.json()[0]
    first_doctor = next(entry for entry in first_item["redactions"] if entry["action"] == "pseudonymized")
    second_doctor = next(entry for entry in second_item["redactions"] if entry["action"] == "pseudonymized")
    assert first_doctor["replacement"] == second_doctor["replacement"]
    assert re.fullmatch(r"DOC_[A-F0-9]{6}", first_doctor["replacement"])
    assert first_item["redactedText"].startswith(f"Dr. {first_doctor['replacement']}")
    assert "gayathri" not in first_item["redactedText"].casefold()
    assert "Dr. Dr." not in first_item["redactedText"]
    assert first_doctor.get("matchedText") is None


def test_repeated_doctor_name_in_one_comment_reuses_the_same_code(monkeypatch):
    text = "Dr. Gayathri saw us early, and Dr. Gayathri explained the scan."
    response = _post_redact(monkeypatch, [{"text": text}])

    assert response.status_code == 200
    result = response.json()[0]
    doctors = [entry["replacement"] for entry in result["redactions"] if entry["action"] == "pseudonymized"]
    assert len(doctors) == 2
    assert doctors[0] == doctors[1]
    assert result["redactedText"].count(f"Dr. {doctors[0]}") == 2
    assert "Gayathri" not in result["redactedText"]


def test_distinct_doctors_receive_distinct_tokens(monkeypatch):
    names = ["Asha Menon", "Ravi Kumar", "Meera Nair", "Arjun Patel", "Priya Shah", "Daniel Thomas"]
    response = _post_redact(monkeypatch, [{"text": f"Please consult Dr. {name}."} for name in names])

    assert response.status_code == 200
    results = response.json()
    tokens = [next(entry["replacement"] for entry in item["redactions"] if entry["action"] == "pseudonymized") for item in results]
    assert len(tokens) == len(names)
    assert len(set(tokens)) == len(names)
    assert all(re.fullmatch(r"DOC_[A-F0-9]{6}", token) for token in tokens)
    assert all(name.casefold() not in item["redactedText"].casefold() for name, item in zip(names, results))


def test_patient_pii_gets_batch_scoped_indexed_placeholders(monkeypatch):
    first = (
        "Patient name is Alice Example. Phone +91 98765 43210, +971 50 123 4567, "
        "+966 50 123 4567; email alice@example.com; UHID 12345."
    )
    repeated = (
        "Patient name is ALICE EXAMPLE. Phone 0091 98765 43210, 00971 50 123 4567, "
        "00966 50 123 4567; email ALICE@example.com; UHID 12345."
    )
    response = _post_redact(monkeypatch, [{"text": first}, {"text": repeated}])

    assert response.status_code == 200
    results = response.json()
    replacements = [{entry["replacement"] for entry in item["redactions"]} for item in results]
    expected = {"[PATIENT_1]", "[PHONE_1]", "[PHONE_2]", "[PHONE_3]", "[EMAIL_1]", "[MRN_UHID_1]"}
    assert all(expected.issubset(item_replacements) for item_replacements in replacements)
    for original, item in zip((first, repeated), results):
        starts = [entry["start"] for entry in item["redactions"]]
        assert starts == sorted(starts)
        assert all(entry["end"] > entry["start"] for entry in item["redactions"])
        assert all(original[entry["start"]:entry["end"]] for entry in item["redactions"])
    all_redacted = " ".join(item["redactedText"] for item in results).casefold()
    for value in ("alice example", "+91 98765 43210", "+971 50 123 4567", "+966 50 123 4567", "alice@example.com", "12345"):
        assert value.casefold() not in all_redacted
    assert "[PATIENT_2]" not in all_redacted
    assert "[EMAIL_2]" not in all_redacted
    assert "[MRN_UHID_2]" not in all_redacted


def test_government_ids_are_always_force_redacted_even_when_kept(monkeypatch):
    rng = random.Random(17)
    aadhaar = make_verhoeff_id(rng, True)
    emirates = make_emirates_id(rng)
    iqama = make_iqama(rng)
    text = f"Aadhaar {aadhaar}, Emirates ID {emirates}, Iqama {iqama}."
    response = _post_redact(
        monkeypatch,
        [{"text": text}],
        params=[
            ("view", "llm_safe"),
            ("keep_types", "AADHAAR"),
            ("keep_types", "EMIRATES_ID"),
            ("keep_types", "IQAMA"),
        ],
    )

    assert response.status_code == 200
    result = response.json()[0]
    replacements = {entry["type"]: entry["replacement"] for entry in result["redactions"]}
    assert replacements["AADHAAR"] == "[AADHAAR]"
    assert replacements["EMIRATES_ID"] == "[EMIRATES_ID]"
    assert replacements["IQAMA"] == "[IQAMA]"
    assert aadhaar not in result["redactedText"]
    assert emirates not in result["redactedText"]
    assert iqama not in result["redactedText"]


def test_strict_view_keeps_existing_redaction_format(monkeypatch):
    text = "Please ask Dr. Fatima to call +91 98765 43210."
    response = _post_redact(monkeypatch, [{"text": text}], params={"view": "strict"})

    assert response.status_code == 200
    result = response.json()[0]
    assert result["redactedText"] == "Please ask Dr. [NAME] to call [PHONE]."
    assert "entities" in result
    assert "redactions" not in result
    assert all(entry["action"] == "redacted" for entry in result["entities"])
    assert all("matchedText" not in entry for entry in result["entities"])


def test_llm_safe_does_not_include_original_unless_requested(monkeypatch):
    text = "Dr. Fatima treated me."
    response = _post_redact(monkeypatch, [{"text": text}])

    assert response.status_code == 200
    assert "originalText" not in response.json()[0]


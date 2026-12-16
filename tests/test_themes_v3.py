from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from app.constants import THEMES
from app.embedder import MultilingualEmbedder
from app.themes import (
    ThemeEngine,
    _rule_sentiment,
    fuse_embeddings,
    is_pronoun_clause,
    normalize_doctor_names,
    split_contrast_clauses,
)
from scripts.themes_pipeline.common import expected_calibration_error

_prepare_path = Path(__file__).resolve().parents[1] / "scripts" / "themes_pipeline" / "01_prepare_safe_dataset.py"
_prepare_spec = importlib.util.spec_from_file_location("prepare_safe_dataset", _prepare_path)
_prepare_module = importlib.util.module_from_spec(_prepare_spec)
_prepare_spec.loader.exec_module(_prepare_module)
allocate_stratified_gold = _prepare_module.allocate_stratified_gold
assert_no_split_leakage = _prepare_module.assert_no_split_leakage


class MockEmbedder:
    def __init__(self):
        self.calls = 0
        self.encoded_texts = []

    def predict_batch(self, texts):
        self.calls += 1
        self.encoded_texts = list(texts)
        vectors = []
        for text in texts:
            lowered = text.casefold()
            if "ignored" in lowered or "rude" in lowered or "poor" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            elif "kind" in lowered or "helpful" in lowered or "excellent" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class ConstantBinaryHead:
    classes_ = np.asarray([0, 1])

    def __init__(self, positive_probability):
        self.positive_probability = positive_probability

    def predict_proba(self, vectors):
        positive = np.full(len(vectors), self.positive_probability, dtype=np.float64)
        return np.column_stack([1.0 - positive, positive])


class SentimentBinaryHead:
    classes_ = np.asarray([0, 1])

    def __init__(self, vector_index):
        self.vector_index = vector_index
        self.seen_vectors = None

    def predict_proba(self, vectors):
        self.seen_vectors = np.asarray(vectors).copy()
        positive = np.asarray(vectors[:, self.vector_index], dtype=np.float64) * 0.98
        return np.column_stack([1.0 - positive, positive])


def make_engine(embedder=None):
    artifact = {
        "artifact_schema_version": 3,
        "model_version": "themes_v3.0.0",
        "themes": list(THEMES),
        "topic_heads": {
            theme: ConstantBinaryHead(0.99 if theme == "nursing care" else 0.01)
            for theme in THEMES
        },
        "sentiment_heads": {
            "positive": SentimentBinaryHead(0),
            "neutral": SentimentBinaryHead(2),
            "negative": SentimentBinaryHead(1),
        },
        "sentiment_classes": ["positive", "neutral", "negative"],
        "thresholds": {
            f"{sentiment}::{theme}": 0.10
            for sentiment in ("positive", "negative")
            for theme in THEMES
        },
    }
    return ThemeEngine(artifact=artifact, embedder=embedder or MockEmbedder())


def test_clause_splitter_handles_english_and_multilingual_pivots():
    cases = [
        ("The nurses were kind, but they ignored my call bell.", "they ignored my call bell"),
        ("Reception was helpful pakshe pharmacy was slow.", "pharmacy was slow."),
        ("Nurse care was good പക്ഷേ waiting was long.", "waiting was long."),
        ("The doctor explained it lekin billing was confusing.", "billing was confusing."),
        ("الطاقم كان لطيفاً لكن الانتظار كان طويلاً.", "الانتظار كان طويلاً."),
    ]
    for text, expected_tail in cases:
        clauses = split_contrast_clauses(text)
        assert len(clauses) == 2
        assert expected_tail in clauses[1]


def test_clause_splitter_preserves_adjective_lists_and_doctor_titles():
    clauses = split_contrast_clauses("Dr. Gayathri was kind. The room was clean, hygienic, and well-maintained.")
    assert clauses == ["Dr. Gayathri was kind.", "The room was clean, hygienic, and well-maintained."]
    assert split_contrast_clauses("Poor. Staff ignored call bell.") == ["Staff ignored call bell."]


def test_clause_splitter_separates_new_subject_after_comma_and():
    text = "The surgeon performed the operation brilliantly, and the physiotherapy team supported my recovery."
    assert split_contrast_clauses(text) == [
        "The surgeon performed the operation brilliantly",
        "the physiotherapy team supported my recovery.",
    ]


def test_clause_splitter_safely_splits_long_compounds_and_semicolons():
    text = "The doctor gave clear advice, and the pharmacy explained each dosage carefully."
    assert split_contrast_clauses(text) == [
        "The doctor gave clear advice",
        "the pharmacy explained each dosage carefully.",
    ]
    assert split_contrast_clauses(
        "Clean, hygienic, and well-maintained ICU and OT facilities were available."
    ) == ["Clean, hygienic, and well-maintained ICU and OT facilities were available."]
    assert split_contrast_clauses(
        "The reception team greeted every patient politely; the pharmacy explained each medicine clearly."
    ) == [
        "The reception team greeted every patient politely",
        "the pharmacy explained each medicine clearly.",
    ]
    assert split_contrast_clauses("Staff were kind; waiting was long.") == [
        "Staff were kind; waiting was long."
    ]


def test_rule_sentiment_handles_delays_hinglish_and_neutral_doctor_facts():
    assert _rule_sentiment("OPD waiting time and TPA approval took four hours.") == "negative"
    assert _rule_sentiment("billing counteril 2 manikkoor wait cheyyendi vannu.") == "negative"
    assert _rule_sentiment("Dr. Ananya Sharma aur nurses bahut ache the") == "positive"
    assert _rule_sentiment("reception staff rude tha aur discharge bill mein extra charges the.") == "negative"
    assert _rule_sentiment("Dr. Gayathri treated my father Ramesh Kumar (UHID-TEST-458921).") == "neutral"
    assert _rule_sentiment("Dr. Gayathri treated my father [PATIENT] ([MRN_UHID]).") == "neutral"


def test_clinical_and_rehabilitation_topics_are_supported():
    assert "clinical care" in THEMES
    assert "physiotherapy and rehabilitation" in THEMES


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dr. Suresh Menon performed my surgery.", "doctor performed my surgery."),
        ("Doctor Gayathri explained the plan.", "doctor explained the plan."),
        ("The doctor explained the plan.", "The doctor explained the plan."),
    ],
)
def test_doctor_names_are_normalized_without_removing_role(text, expected):
    assert normalize_doctor_names(text) == expected


def test_pronoun_clause_uses_parent_context_fusion():
    text = "The nurses were kind, but they ignored my call bell."
    clauses = split_contrast_clauses(text)
    assert is_pronoun_clause(clauses[1])
    parent = np.asarray([1.0, 0.0], dtype=np.float32)
    clause = np.asarray([0.0, 1.0], dtype=np.float32)
    fused = fuse_embeddings(parent, clause, 0.72)
    assert fused[1] > fused[0]
    assert np.isclose(np.linalg.norm(fused), 1.0)


def test_batch_and_single_prediction_match_and_encode_deduplicated_batch_once():
    texts = [
        "Nurses were kind and helpful.",
        "Nurses ignored my call bell.",
        "Nurses were kind and helpful.",
    ]
    batch_embedder = MockEmbedder()
    batch_results = make_engine(batch_embedder).predict_batch(texts)
    assert batch_embedder.calls == 1
    assert len(batch_embedder.encoded_texts) == len(set(batch_embedder.encoded_texts))
    single_results = [make_engine().predict_text(text) for text in texts]
    batch_view = [[prediction.model_dump() for prediction in item[0]] for item in batch_results]
    single_view = [[prediction.model_dump() for prediction in item[0]] for item in single_results]
    assert batch_view == single_view


def test_single_clause_cannot_emit_both_polarities_for_one_topic():
    results, _ = make_engine().predict_text("The nurses ignored my call bell.")
    sentiments = {prediction.sentiment for prediction in results if prediction.name == "nursing care"}
    assert sentiments == {"negative"}


def test_sentiment_heads_receive_only_pure_clause_embeddings():
    engine = make_engine()
    text = "The nurses were kind, but they ignored my call bell."
    clauses = split_contrast_clauses(text)
    engine.predict_text(text)
    pure_vectors = engine.embedder.predict_batch([normalize_doctor_names(clause) for clause in clauses])
    for head in engine.sentiment_heads.values():
        assert np.allclose(head.seen_vectors, pure_vectors)


def test_v3_confidence_uses_geometric_mean_with_transformed_cutoff():
    engine = make_engine()
    predictions, _ = engine.predict_text("The nurses were kind and helpful.")
    nursing = next(item for item in predictions if item.name == "nursing care")
    assert nursing.sentiment == "positive"
    assert nursing.confidence == pytest.approx(np.sqrt(0.99), abs=0.0001)


def test_embedder_uses_one_encode_call_and_deduplicates_inputs(monkeypatch):
    class SentenceModel:
        def __init__(self):
            self.calls = []

        def encode(self, texts, **kwargs):
            self.calls.append((list(texts), kwargs))
            return np.ones((len(texts), 384), dtype=np.float32)

    model = SentenceModel()
    embedder = MultilingualEmbedder()
    monkeypatch.setattr(embedder, "_get_model", lambda: model)
    output = embedder.predict_batch(["OPD was clean", "OPD was clean", "The ICU was helpful"])
    assert len(model.calls) == 1
    assert model.calls[0][0] == ["outpatient department was clean", "The intensive care unit was helpful"]
    assert output.shape == (3, 384)


def test_ece_uses_confidence_of_predicted_class():
    assert expected_calibration_error(np.asarray([0, 1]), np.asarray([0.1, 0.9])) == pytest.approx(0.1)


def test_prepare_split_is_deterministic_and_has_no_hash_overlap():
    records = [
        {"safe_hash": f"hash-{index}", "rating": index % 5 + 1, "length_bin": ("short", "medium", "long")[index % 3], "language": ("en", "ml")[index % 2]}
        for index in range(30)
    ]
    gold_indices, train_indices = allocate_stratified_gold(records, 12, seed=17)
    second_gold, second_train = allocate_stratified_gold(records, 12, seed=17)
    assert gold_indices == second_gold
    assert train_indices == second_train
    assert len(gold_indices) == 12
    assert_no_split_leakage([records[index] for index in gold_indices], [records[index] for index in train_indices])


def test_prepare_split_rejects_gold_train_hash_overlap():
    with pytest.raises(ValueError, match="leakage"):
        assert_no_split_leakage([{"safe_hash": "same"}], [{"safe_hash": "same"}])


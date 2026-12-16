from __future__ import annotations

import numpy as np

from app.constants import THEMES
from app.embedder import MultilingualEmbedder, clean_for_embedding
from app.themes import (
    DEFAULT_CLAUSE_WEIGHT,
    PRONOUN_CLAUSE_WEIGHT,
    ThemeEngine,
    fuse_embeddings,
    is_pronoun_clause,
    split_contrast_clauses,
)


class ConstantHead:
    classes_ = np.asarray([0, 1])

    def __init__(self, probability: float):
        self.probability = probability

    def predict_proba(self, vectors):
        positive = np.full(len(vectors), self.probability, dtype=np.float64)
        return np.column_stack([1.0 - positive, positive])


class CoordinateHead:
    classes_ = np.asarray([0, 1])

    def __init__(self, index: int, scale: float = 1.0):
        self.index = index
        self.scale = scale

    def predict_proba(self, vectors):
        positive = np.clip(vectors[:, self.index] * self.scale, 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])


class PhraseEmbedder:
    def predict_batch(self, texts):
        vectors = []
        for text in texts:
            lowered = text.casefold()
            if "though billing" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "explained everything clearly" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            elif "billing entered" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class ConstantEmbedder:
    def predict_batch(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32)


def make_artifact(topic_probabilities=None, sentiment_probabilities=None, thresholds=None):
    topic_probabilities = topic_probabilities or {theme: 0.01 for theme in THEMES}
    sentiment_probabilities = sentiment_probabilities or {
        "positive": 0.99,
        "neutral": 0.01,
        "negative": 0.01,
    }
    return {
        "artifact_schema_version": 3,
        "model_version": "themes_v3.0.0",
        "themes": list(THEMES),
        "topic_heads": {
            theme: (probability if hasattr(probability, "predict_proba") else ConstantHead(probability))
            for theme, probability in topic_probabilities.items()
        },
        "sentiment_heads": {
            sentiment: (probability if hasattr(probability, "predict_proba") else ConstantHead(probability))
            for sentiment, probability in sentiment_probabilities.items()
        },
        "sentiment_classes": ["positive", "neutral", "negative"],
        "thresholds": thresholds or {
            f"{sentiment}::{theme}": 0.99
            for sentiment in ("positive", "negative")
            for theme in THEMES
        },
    }


def test_item_41_doctor_clause_does_not_inherit_billing_topic():
    thresholds = {f"{sentiment}::{theme}": 0.99 for sentiment in ("positive", "negative") for theme in THEMES}
    thresholds["negative::billing and insurance"] = 0.1
    topics = {theme: ConstantHead(0.01) for theme in THEMES}
    topics["billing and insurance"] = CoordinateHead(0, 0.99)
    sentiments = {
        "positive": CoordinateHead(1, 0.99),
        "neutral": ConstantHead(0.01),
        "negative": CoordinateHead(0, 0.99),
    }
    text = "Dr. Omar Al-Harbi explained everything clearly, though billing entered patient Faisal Khan's Iqama incorrectly on UHID-KSA-7781."
    engine = ThemeEngine(artifact=make_artifact(topics, sentiments, thresholds), embedder=PhraseEmbedder())

    predictions, _ = engine.predict_text(text)

    billing_evidence = [item.evidence for item in predictions if item.name == "billing and insurance"]
    assert billing_evidence
    assert all("billing entered" in evidence for evidence in billing_evidence)
    assert all("explained everything clearly" not in evidence for evidence in billing_evidence)


def test_embedding_cleanup_removes_pii_but_preserves_prediction_evidence(monkeypatch):
    class SentenceModel:
        def __init__(self):
            self.encoded_texts = []

        def encode(self, texts, **kwargs):
            self.encoded_texts.extend(texts)
            return np.ones((len(texts), 384), dtype=np.float32)

    text = "Nurses helped me during my stay (+91 98765 43210 UHID-TEST-458921 [Aadhaar Redacted]) jane.test@example.com"
    assert "98765" not in clean_for_embedding(text)
    assert "jane.test@example.com" not in clean_for_embedding(text)
    assert "UHID-TEST-458921" not in clean_for_embedding(text)
    assert "Aadhaar Redacted" not in clean_for_embedding(text)

    model = SentenceModel()
    embedder = MultilingualEmbedder()
    monkeypatch.setattr(embedder, "_get_model", lambda: model)
    topics = {theme: ConstantHead(0.01) for theme in THEMES}
    topics["nursing care"] = ConstantHead(0.99)
    thresholds = {f"{sentiment}::{theme}": 0.1 for sentiment in ("positive", "negative") for theme in THEMES}
    engine = ThemeEngine(artifact=make_artifact(topics, thresholds=thresholds), embedder=embedder)

    predictions, _ = engine.predict_text(text)

    assert predictions
    assert all(item.evidence == text for item in predictions)
    embedded_text = " ".join(model.encoded_texts)
    for private_value in ("98765", "jane.test@example.com", "UHID-TEST-458921", "Aadhaar Redacted"):
        assert private_value not in embedded_text


def test_requested_comments_split_safely_and_adjective_list_stays_intact():
    item_5 = "Dr. Ananya Sharma made our entire maternity stay stress-free, with attentive night nurses and hygienic rooms."
    item_30 = "Overall, the hospital infrastructure, laboratory accuracy, and post-operative physiotherapy under Dr. Arvind Swamy were genuinely reassuring, but the discharge summary desk kept our elderly parents waiting from morning until evening without clear updates."
    item_32 = "Dr. Ajay Thomas nalla doctor aanu, nursing staffum room cleanlinessum valare nannayirunnu."
    item_35 = "Dr. Vivek Agarwal ke liye 3 ghante OPD mein wait kiya, kisi ne update nahi diya aur room bhi saaf nahi tha."
    item_27_clause_1 = "Clean, hygienic, and well-maintained ICU and OT facilities"

    assert len(split_contrast_clauses(item_5)) == 2
    assert len(split_contrast_clauses(item_30)) >= 3
    assert len(split_contrast_clauses(item_32)) == 2
    assert len(split_contrast_clauses(item_35)) == 2
    assert split_contrast_clauses(
        "Clean, hygienic, and well-maintained ICU and OT facilities, although OPD waiting time and TPA insurance approval took four hours."
    )[0] == item_27_clause_1


def test_recovery_floor_emits_only_one_theme_without_changing_thresholds():
    thresholds = {f"{sentiment}::{theme}": 0.99 for sentiment in ("positive", "negative") for theme in THEMES}
    topics = {theme: 0.01 for theme in THEMES}
    topics["nursing care"] = 0.8
    original_thresholds = dict(thresholds)
    engine = ThemeEngine(
        artifact=make_artifact(topics, thresholds=thresholds),
        embedder=ConstantEmbedder(),
    )

    predictions, _ = engine.predict_text("Nurses were attentive and supportive throughout my stay.")

    assert [(item.name, item.sentiment) for item in predictions] == [("nursing care", "positive")]
    assert engine.thresholds == original_thresholds


def test_item_43_neutral_activity_still_has_no_themes():
    text = "I visited the cardiology OPD desk at 10 AM on Tuesday to collect the printed ECG copy."
    sentiments = {
        "positive": ConstantHead(0.01),
        "neutral": ConstantHead(0.01),
        "negative": ConstantHead(0.99),
    }
    topics = {theme: ConstantHead(0.99) for theme in THEMES}
    engine = ThemeEngine(artifact=make_artifact(topics, sentiments), embedder=ConstantEmbedder())

    predictions, _ = engine.predict_text(text)

    assert predictions == []


def test_clause_weights_keep_context_only_for_requested_pronouns():
    assert DEFAULT_CLAUSE_WEIGHT == 1.0
    assert PRONOUN_CLAUSE_WEIGHT == 0.72
    assert is_pronoun_clause("his room was clean")
    assert not is_pronoun_clause("billing was delayed")
    parent = np.asarray([1.0, 0.0], dtype=np.float32)
    clause = np.asarray([0.0, 1.0], dtype=np.float32)
    assert np.allclose(fuse_embeddings(parent, clause, DEFAULT_CLAUSE_WEIGHT), clause)

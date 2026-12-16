from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, fbeta_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.constants import SENTIMENTS, THEMES, parse_theme_label
from app.embedder import MultilingualEmbedder
from app.themes import (
    DEFAULT_CLAUSE_WEIGHT,
    PRONOUN_CLAUSE_WEIGHT,
    fuse_embeddings,
    is_pronoun_clause,
    split_contrast_clauses,
)
from app.text_utils import MODELS_DIR

SENTIMENT_CLASSES = ("positive", "neutral", "negative")
FLIP_PAIRS = {
    "positive": (
        ("on time", "late"), ("excellent", "terrible"), ("helpful", "unhelpful"), ("attentive", "unresponsive"),
        ("courteous", "rude"), ("respectful", "rude"), ("comfortable", "uncomfortable"), ("convenient", "inconvenient"),
        ("accurate", "incorrect"), ("reliable", "broken"), ("quickly", "slowly"), ("promptly", "slowly"),
        ("smooth", "difficult"), ("clear", "unclear"), ("clean", "dirty"), ("fresh", "stale"),
        ("tasty", "bland"), ("delicious", "bland"), ("short", "long"), ("easy", "difficult"),
        ("kind", "rude"), ("polite", "rude"), ("good", "poor"), ("great", "poor"),
    ),
    "negative": (
        ("late", "on time"), ("terrible", "excellent"), ("unhelpful", "helpful"), ("unresponsive", "attentive"),
        ("rude", "polite"), ("uncomfortable", "comfortable"), ("inconvenient", "convenient"), ("incorrect", "accurate"),
        ("broken", "reliable"), ("slowly", "quickly"), ("slow", "quick"), ("difficult", "smooth"),
        ("unclear", "clear"), ("dirty", "clean"), ("stale", "fresh"), ("bland", "tasty"),
        ("long", "short"), ("poor", "good"), ("bad", "good"),
    ),
}


def _label_values(value: object) -> tuple[set[str], set[str]]:
    if pd.isna(value) or not str(value).strip():
        return set(), set()
    topics: set[str] = set()
    sentiments: set[str] = set()
    for part in str(value).split("|"):
        part = part.strip()
        if not part:
            continue
        sentiment, topic = parse_theme_label(part)
        topics.add(topic)
        sentiments.add(sentiment)
    return topics, sentiments


def _make_group_id(row: pd.Series, source_column: str, text: str) -> str:
    if source_column in row and pd.notna(row[source_column]) and str(row[source_column]).strip():
        return str(row[source_column]).strip()
    return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()


def _flip_polarity(text: str, sentiment: str) -> str | None:
    pairs = FLIP_PAIRS.get(sentiment, ())
    result = text
    changed = False
    for source, target in pairs:
        pattern = rf"\b{re_escape(source)}\b"
        result, count = re.subn(pattern, target, result, count=1, flags=re.IGNORECASE)
        changed = changed or count > 0
        if changed:
            break
    return result if changed and result != text else None


def re_escape(text: str) -> str:
    import re

    return re.escape(text)


def load_training_records(train_csv: Path, annotated_csv: Path | None = None) -> list[dict]:
    records: list[dict] = []
    synthetic = pd.read_csv(train_csv, encoding="utf-8-sig")
    if not {"text", "themes"}.issubset(synthetic.columns):
        raise ValueError("Synthetic training CSV must contain text and themes columns")
    for row in synthetic.to_dict(orient="records"):
        text = str(row.get("text") or "").strip()
        topics, sentiments = _label_values(row.get("themes"))
        if not text:
            continue
        clauses = split_contrast_clauses(text)
        if not clauses:
            continue
        group_id = str(row.get("id") or hashlib.sha256(text.encode("utf-8")).hexdigest())
        if not sentiments:
            clause_sentiments = ["neutral"] * len(clauses)
        elif len(sentiments) == 1:
            clause_sentiments = [next(iter(sentiments))] * len(clauses)
        elif len(clauses) == 2:
            clause_sentiments = ["positive", "negative"]
        else:
            clause_sentiments = []
        if len(clause_sentiments) != len(clauses):
            continue
        for clause, sentiment in zip(clauses, clause_sentiments):
            records.append(
                {
                    "group_id": group_id,
                    "parent_text": text,
                    "clause_text": clause,
                    "topics": sorted(topics),
                    "sentiment": sentiment,
                    "source": "synthetic",
                }
            )
    if annotated_csv is None:
        return records
    annotated = pd.read_csv(annotated_csv, encoding="utf-8-sig")
    required = {"redacted_text", "theme_labels", "sentiment", "annotation_status", "safe_hash"}
    if not required.issubset(annotated.columns):
        raise ValueError(f"Reviewed annotations must contain: {', '.join(sorted(required))}")
    for row in annotated.to_dict(orient="records"):
        if str(row.get("annotation_status", "")).casefold() != "approved":
            continue
        parent = str(row.get("redacted_text") or "").strip()
        topics, sentiments = _label_values(row.get("theme_labels"))
        sentiment = str(row.get("sentiment") or "").strip().casefold()
        if not parent or not topics:
            continue
        clauses = split_contrast_clauses(parent)
        if len(sentiments) == 2 and len(clauses) == 2:
            clause_sentiments = ["positive", "negative"]
        elif len(sentiments) == 1:
            clause_sentiments = [next(iter(sentiments))] * len(clauses)
        elif sentiment in SENTIMENT_CLASSES:
            clause_sentiments = [sentiment] * len(clauses)
        else:
            continue
        if len(clause_sentiments) != len(clauses):
            continue
        for clause, clause_sentiment in zip(clauses, clause_sentiments):
            records.append(
                {
                    "group_id": str(row["safe_hash"]),
                    "parent_text": parent,
                    "clause_text": clause,
                    "topics": sorted(topics),
                    "sentiment": clause_sentiment,
                    "source": "reviewed_real",
                    "safe_hash": str(row["safe_hash"]),
                }
            )
    return records


def assert_no_gold_training_leakage(training_records: list[dict], gold_csv: Path | None) -> None:
    train_hashes = {str(row["safe_hash"]) for row in training_records if row.get("safe_hash")}
    if not train_hashes:
        return
    if gold_csv is None:
        raise ValueError("--gold-csv is required when reviewed real comments are used for training")
    gold = pd.read_csv(gold_csv, encoding="utf-8-sig")
    if "safe_hash" not in gold.columns:
        raise ValueError("Gold CSV must include safe_hash for leakage checks")
    gold_hashes = set(gold["safe_hash"].dropna().astype(str))
    overlap = train_hashes & gold_hashes
    if overlap:
        raise ValueError(f"Gold/train leakage found for {len(overlap)} safe hashes")


def _calibrator(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[CalibratedClassifierCV, str]:
    positives = int(y.sum())
    method = "isotonic" if positives >= 1000 else "sigmoid"
    counts = np.bincount(y.astype(int), minlength=2)
    if int(counts.min()) < 3:
        raise ValueError("Each calibration class needs at least three training rows")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    model = CalibratedClassifierCV(
        estimator=LogisticRegression(C=3.0, class_weight="balanced", max_iter=1200, solver="liblinear", random_state=seed),
        method=method,
        cv=cv,
    )
    model.fit(x, y.astype(int))
    return model, method


def _predict_heads(topic_heads: dict, sentiment_heads: dict, topic_vectors: np.ndarray, clause_vectors: np.ndarray):
    topic_probabilities = np.column_stack(
        [_positive_probability(topic_heads[topic], topic_vectors) for topic in THEMES]
    )
    sentiment_probabilities = np.column_stack(
        [_positive_probability(sentiment_heads[label], clause_vectors) for label in SENTIMENT_CLASSES]
    )
    row_sums = sentiment_probabilities.sum(axis=1, keepdims=True)
    sentiment_probabilities = np.divide(
        sentiment_probabilities,
        row_sums,
        out=np.full_like(sentiment_probabilities, 1.0 / len(SENTIMENT_CLASSES)),
        where=row_sums > 0,
    )
    return topic_probabilities, sentiment_probabilities


def _positive_probability(estimator, vectors: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(estimator.predict_proba(vectors), dtype=np.float64)
    classes = list(estimator.classes_)
    return probabilities[:, classes.index(1)]


def _joint_targets(records: list[dict]) -> np.ndarray:
    targets = np.zeros((len(records), len(THEMES) * 2), dtype=np.int8)
    theme_index = {topic: index for index, topic in enumerate(THEMES)}
    sentiment_offset = {"positive": 0, "negative": len(THEMES)}
    for row, record in enumerate(records):
        sentiment = record["sentiment"]
        if sentiment not in sentiment_offset:
            continue
        for topic in record["topics"]:
            targets[row, sentiment_offset[sentiment] + theme_index[topic]] = 1
    return targets


def _choose_cutoff(y_true: np.ndarray, scores: np.ndarray, metric: str) -> float:
    candidates = np.arange(0.10, 0.901, 0.025)
    score_fn = f1_score if metric == "f1" else lambda truth, guess, zero_division=0: fbeta_score(
        truth, guess, beta=0.5, zero_division=zero_division
    )
    values = [score_fn(y_true, scores >= cutoff, zero_division=0) for cutoff in candidates]
    best = max(values, default=0.0)
    if best == 0.0:
        return 0.50
    best_indices = [index for index, value in enumerate(values) if value == best]
    return float(candidates[best_indices[-1]])


def train_model(
    train_csv: Path,
    version: str,
    annotated_csv: Path | None = None,
    gold_csv: Path | None = None,
    output_dir: Path = MODELS_DIR,
) -> dict:
    records = load_training_records(train_csv, annotated_csv)
    if len(records) < 100:
        raise ValueError("At least 100 labeled clause rows are required to train the v3 model")
    assert_no_gold_training_leakage(records, gold_csv)
    sentiment_counts = Counter(row["sentiment"] for row in records)
    if any(sentiment_counts[label] < 5 for label in SENTIMENT_CLASSES):
        raise ValueError("Training must contain at least five examples of positive, neutral, and negative sentiment")
    unique_texts = list(
        dict.fromkeys(text for row in records for text in (row["parent_text"], row["clause_text"]))
    )
    embedder = MultilingualEmbedder()
    embeddings = embedder.predict_batch(unique_texts)
    embedding_by_text = {text: embeddings[index] for index, text in enumerate(unique_texts)}
    topic_vectors = []
    clause_vectors = []
    for row in records:
        parent = embedding_by_text[row["parent_text"]]
        clause = embedding_by_text[row["clause_text"]]
        alpha = PRONOUN_CLAUSE_WEIGHT if is_pronoun_clause(row["clause_text"]) else DEFAULT_CLAUSE_WEIGHT
        topic_vectors.append(fuse_embeddings(parent, clause, alpha))
        clause_vectors.append(clause)
    topic_x = np.asarray(topic_vectors, dtype=np.float32)
    clause_x = np.asarray(clause_vectors, dtype=np.float32)
    topic_y = np.asarray([[int(topic in row["topics"]) for topic in THEMES] for row in records], dtype=np.int8)
    sentiment_y = np.asarray([SENTIMENT_CLASSES.index(row["sentiment"]) for row in records], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in records], dtype=str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    fit_indices, validation_indices = next(splitter.split(topic_x, groups=groups))
    fit_groups = set(groups[fit_indices])

    sentiment_vectors = [vector for vector in clause_x]
    sentiment_group_ids = list(groups)
    sentiment_targets = list(sentiment_y)
    hard_negatives: list[tuple[int, str, int]] = []
    for index, row in enumerate(records):
        flipped = _flip_polarity(row["clause_text"], row["sentiment"])
        if flipped is None:
            continue
        target = SENTIMENT_CLASSES.index("negative" if row["sentiment"] == "positive" else "positive")
        hard_negatives.append((index, flipped, target))
    hard_negative_embeddings = embedder.predict_batch([item[1] for item in hard_negatives]) if hard_negatives else np.empty((0, 384), dtype=np.float32)
    for embedding, (index, _, target) in zip(hard_negative_embeddings, hard_negatives):
        sentiment_vectors.append(embedding)
        sentiment_targets.append(target)
        sentiment_group_ids.append(groups[index])
    hard_negative_count = len(hard_negatives)
    sentiment_vectors = np.asarray(sentiment_vectors, dtype=np.float32)
    sentiment_targets = np.asarray(sentiment_targets, dtype=np.int8)
    sentiment_group_ids = np.asarray(sentiment_group_ids, dtype=str)
    fit_sentiment_indices = np.where(np.isin(sentiment_group_ids, list(fit_groups)))[0]
    validation_sentiment_indices = np.where(~np.isin(sentiment_group_ids, list(fit_groups)))[0]

    topic_heads: dict[str, CalibratedClassifierCV] = {}
    topic_calibration: dict[str, str] = {}
    for index, topic in enumerate(THEMES):
        topic_heads[topic], topic_calibration[topic] = _calibrator(
            topic_x[fit_indices], topic_y[fit_indices, index], 42 + index
        )

    sentiment_heads: dict[str, CalibratedClassifierCV] = {}
    sentiment_calibration: dict[str, str] = {}
    for index, label in enumerate(SENTIMENT_CLASSES):
        sentiment_heads[label], sentiment_calibration[label] = _calibrator(
            sentiment_vectors[fit_sentiment_indices],
            (sentiment_targets[fit_sentiment_indices] == index).astype(np.int8),
            100 + index,
        )

    validation_topic_probs, validation_sentiment_probs = _predict_heads(
        topic_heads,
        sentiment_heads,
        topic_x[validation_indices],
        clause_x[validation_indices],
    )
    validation_joint_targets = _joint_targets([records[index] for index in validation_indices])
    validation_sentiment_argmax = validation_sentiment_probs.argmax(axis=1)
    thresholds: dict[str, float] = {}
    metrics_by_label: dict[str, dict[str, float | str]] = {}
    labels = [f"{sentiment}::{topic}" for sentiment in ("positive", "negative") for topic in THEMES]
    for label_index, label in enumerate(labels):
        sentiment = "positive" if label.startswith("positive::") else "negative"
        sentiment_index = SENTIMENT_CLASSES.index(sentiment)
        topic_index = THEMES.index(label.split("::", 1)[1])
        joint_scores = validation_topic_probs[:, topic_index] * validation_sentiment_probs[:, sentiment_index]
        joint_scores = np.where(validation_sentiment_argmax == sentiment_index, joint_scores, 0.0)
        metric = "f0.5" if label.endswith("billing and insurance") else "f1"
        cutoff = _choose_cutoff(validation_joint_targets[:, label_index], joint_scores, metric)
        thresholds[label] = cutoff
        predicted = joint_scores >= cutoff
        metrics_by_label[label] = {
            "cutoff": cutoff,
            "metric": metric,
            "f1": float(f1_score(validation_joint_targets[:, label_index], predicted, zero_division=0)),
        }

    topic_heads = {}
    topic_calibration = {}
    for index, topic in enumerate(THEMES):
        topic_heads[topic], topic_calibration[topic] = _calibrator(topic_x, topic_y[:, index], 142 + index)
    sentiment_heads = {}
    sentiment_calibration = {}
    for index, label in enumerate(SENTIMENT_CLASSES):
        sentiment_heads[label], sentiment_calibration[label] = _calibrator(
            sentiment_vectors,
            (sentiment_targets == index).astype(np.int8),
            242 + index,
        )

    model_version = f"themes_{version}"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "artifact_schema_version": 3,
        "model_version": model_version,
        "themes": list(THEMES),
        "topic_heads": topic_heads,
        "sentiment_heads": sentiment_heads,
        "sentiment_classes": list(SENTIMENT_CLASSES),
        "embedder": MultilingualEmbedder(),
        "thresholds": thresholds,
        "alpha": {"alpha_default": DEFAULT_CLAUSE_WEIGHT, "pronoun_clause_weight": PRONOUN_CLAUSE_WEIGHT},
        "calibration": {"topic": topic_calibration, "sentiment": sentiment_calibration},
    }
    artifact_path = output_dir / f"{model_version}.pkl"
    joblib.dump(artifact, artifact_path)
    validation_macro = float(f1_score(validation_joint_targets, np.asarray([
        [
            (validation_topic_probs[row, THEMES.index(label.split("::", 1)[1])] * validation_sentiment_probs[row, SENTIMENT_CLASSES.index("positive" if label.startswith("positive::") else "negative")])
            >= thresholds[label]
            and validation_sentiment_argmax[row] == SENTIMENT_CLASSES.index("positive" if label.startswith("positive::") else "negative")
            for label in labels
        ]
        for row in range(len(validation_indices))
    ], dtype=np.int8), average="macro", zero_division=0))
    metadata = {
        "modelVersion": model_version,
        "artifactSchemaVersion": 3,
        "architecture": "two_head_aspect_based_sentiment_analysis",
        "alpha": {"alpha_default": DEFAULT_CLAUSE_WEIGHT, "pronoun_clause_weight": PRONOUN_CLAUSE_WEIGHT},
        "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "backend": embedder.backend,
        "topics": list(THEMES),
        "sentiments": list(SENTIMENT_CLASSES),
        "outputs": [{"label": label, **metrics_by_label[label]} for label in labels],
        "training": {
            "syntheticClauseRows": len(records),
            "reviewedRealClauseRows": sum(row["source"] == "reviewed_real" for row in records),
            "hardNegatives": hard_negative_count,
            "goldSetUsed": False,
            "version": version,
        },
        "validation": {"internalMacroF1": round(validation_macro, 4), "split": "grouped 80/20 internal validation"},
        "calibration": {"topic": topic_calibration, "sentiment": sentiment_calibration},
        "thresholds": thresholds,
        "trainedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / f"{model_version}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"artifact": str(artifact_path), "metadata": metadata["validation"], "rows": metadata["training"]}, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, default=BASE_DIR / "data" / "generated_train" / "themes_sentiment_train.csv")
    parser.add_argument("--annotated-csv", type=Path)
    parser.add_argument("--gold-csv", type=Path)
    parser.add_argument("--version", default="v3.0.0")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    if not args.version.startswith("v"):
        parser.error("--version must have the form vMAJOR.MINOR.PATCH")
    train_model(args.train_csv, args.version, args.annotated_csv, args.gold_csv, args.output_dir)


if __name__ == "__main__":
    main()

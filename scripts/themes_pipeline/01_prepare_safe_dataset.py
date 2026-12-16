from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.language import LanguageDetector
from app.quality import QualityEngine
from app.redact import RedactionEngine
from app.themes import ThemeEngine

TEXT_NAMES = {"feedback", "comment", "text", "review", "message", "l"}
RATING_NAMES = {"rating", "ratings", "stars", "score"}
SENTIMENT_NAMES = {"sentimentlabel", "sentiment", "sentiment_label"}
CONTRAST_RE = re.compile(
    r"\b(?:but|however|although|though|except|yet|whereas|while|pakshe|pakshae|ennalum|lekin|magar)\b|"
    r"(?:പക്ഷേ|എന്നാൽ|എന്നാലും|लेकिन|परंतु|मगर|لكن|ولكن)",
    re.IGNORECASE,
)


def normalize_column_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).casefold())


def choose_column(columns, names: set[str], fallback: bool = False) -> str | None:
    normalized = {normalize_column_name(column): str(column) for column in columns}
    for name in names:
        if name in normalized:
            return normalized[name]
    return str(columns[0]) if fallback and len(columns) else None


def safe_record_id(redacted_text: str) -> str:
    normalized = " ".join(redacted_text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def length_bin(text: str) -> str:
    word_count = len(text.split())
    if word_count < 12:
        return "short"
    if word_count < 30:
        return "medium"
    return "long"


def allocate_stratified_gold(records: list[dict], gold_size: int, seed: int = 42) -> tuple[list[int], list[int]]:
    if gold_size <= 0 or gold_size >= len(records):
        raise ValueError("gold_size must be positive and leave at least one training-pool row")
    groups: dict[tuple[str, str, str], list[int]] = {}
    for index, row in enumerate(records):
        key = (str(row.get("rating", "unknown")), row["length_bin"], row["language"])
        groups.setdefault(key, []).append(index)
    rng = np.random.default_rng(seed)
    allocation = {key: int(np.floor(len(indices) * gold_size / len(records))) for key, indices in groups.items()}
    remainder = gold_size - sum(allocation.values())
    ranked = sorted(
        groups,
        key=lambda key: (len(groups[key]) * gold_size / len(records) - allocation[key], rng.random()),
        reverse=True,
    )
    for key in ranked[:remainder]:
        allocation[key] += 1
    gold_indices: list[int] = []
    for key, indices in groups.items():
        shuffled = np.asarray(indices, dtype=int)
        rng.shuffle(shuffled)
        gold_indices.extend(shuffled[:allocation[key]].tolist())
    gold_set = set(gold_indices)
    train_indices = [index for index in range(len(records)) if index not in gold_set]
    return sorted(gold_indices), train_indices


def assert_no_split_leakage(gold_records: list[dict], train_records: list[dict]) -> None:
    gold_hashes = {row["safe_hash"] for row in gold_records}
    train_hashes = {row["safe_hash"] for row in train_records}
    overlap = gold_hashes & train_hashes
    if overlap:
        raise ValueError(f"Gold/train text leakage detected for {len(overlap)} safe hashes")


def _atomic_write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_dataset(input_csv: Path, output_dir: Path, gold_size: int, model_version: str) -> dict:
    frame = pd.read_csv(input_csv, encoding="utf-8-sig", encoding_errors="replace")
    if frame.empty:
        raise ValueError("Input CSV contains no rows")
    text_column = choose_column(frame.columns, TEXT_NAMES, fallback=True)
    rating_column = choose_column(frame.columns, RATING_NAMES)
    sentiment_column = choose_column(frame.columns, SENTIMENT_NAMES)
    redactor = RedactionEngine()
    quality = QualityEngine()
    language = LanguageDetector()
    records: list[dict] = []
    seen_hashes: set[str] = set()
    filtered_quality = 0
    duplicate_count = 0
    redaction_span_count = 0
    for row_number, raw_value in enumerate(frame[text_column].tolist(), start=1):
        if pd.isna(raw_value) or not str(raw_value).strip():
            filtered_quality += 1
            continue
        safe_text, spans, _ = redactor.redact_text(str(raw_value))
        redaction_span_count += len(spans)
        meaningful, _, _ = quality.score_text(safe_text)
        if not meaningful:
            filtered_quality += 1
            continue
        safe_hash = safe_record_id(safe_text)
        if safe_hash in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(safe_hash)
        rating = None
        if rating_column and not pd.isna(frame.iloc[row_number - 1][rating_column]):
            try:
                rating = int(float(frame.iloc[row_number - 1][rating_column]))
            except (TypeError, ValueError, OverflowError):
                rating = None
        overall_label = None
        if sentiment_column and not pd.isna(frame.iloc[row_number - 1][sentiment_column]):
            overall_label = str(frame.iloc[row_number - 1][sentiment_column]).strip()
        records.append(
            {
                "id": f"rev_{safe_hash[:16]}",
                "safe_hash": safe_hash,
                "redacted_text": safe_text,
                "rating": rating,
                "source_sentiment_label": overall_label,
                "language": language.detect(safe_text),
                "length_bin": length_bin(safe_text),
                "theme_labels": "",
                "sentiment": "",
                "annotation_status": "pending",
            }
        )
    del frame
    if gold_size >= len(records):
        raise ValueError(f"Only {len(records)} unique quality comments remain; gold_size must be smaller")
    gold_indices, train_indices = allocate_stratified_gold(records, gold_size)
    gold = [records[index].copy() for index in gold_indices]
    pool = [records[index].copy() for index in train_indices]
    assert_no_split_leakage(gold, pool)

    engine = ThemeEngine(model_version=model_version)
    safe_texts = [row["redacted_text"] for row in pool]
    score_rows = engine.score_texts_batch(safe_texts)
    active_rows: list[dict] = []
    for row, scores in zip(pool, score_rows):
        labels = []
        uncertainty = []
        for label, score in scores.items():
            cutoff = float(engine.thresholds.get(label, 0.50))
            if score >= cutoff:
                labels.append(label)
            if 0.35 <= score <= 0.65:
                uncertainty.append((label, round(float(score), 4)))
        reasons = []
        if uncertainty:
            reasons.append("uncertain_score_0.35_to_0.65")
        if row["rating"] is not None and not CONTRAST_RE.search(row["redacted_text"]):
            if row["rating"] <= 2 and any(label.startswith("positive::") for label in labels):
                reasons.append("low_rating_positive_theme_without_contrast")
            if row["rating"] == 5 and any(label.startswith("negative::") for label in labels):
                reasons.append("five_star_negative_theme_without_contrast")
        meaningful, _, _ = quality.score_text(row["redacted_text"])
        if meaningful and not labels:
            reasons.append("quality_comment_with_no_theme")
        if reasons:
            active_rows.append(
                {
                    "id": row["id"],
                    "safe_hash": row["safe_hash"],
                    "redacted_text": row["redacted_text"],
                    "rating": row["rating"],
                    "language": row["language"],
                    "candidate_theme_labels": "|".join(labels),
                    "uncertain_scores_json": json.dumps(dict(uncertainty), ensure_ascii=False),
                    "queue_reasons": "|".join(reasons),
                    "annotation_status": "needs_review",
                }
            )
    active_rows.sort(key=lambda row: (-len(row["queue_reasons"].split("|")), row["id"]))

    safe_columns = [
        "id", "safe_hash", "redacted_text", "rating", "source_sentiment_label", "language", "length_bin",
        "theme_labels", "sentiment", "annotation_status",
    ]
    _atomic_write_csv(output_dir / "gold_evaluation_set.csv", gold, safe_columns)
    _atomic_write_csv(output_dir / "unlabeled_training_pool.csv", pool, safe_columns)
    _atomic_write_csv(
        output_dir / "active_learning_priority_queue.csv",
        active_rows,
        ["id", "safe_hash", "redacted_text", "rating", "language", "candidate_theme_labels", "uncertain_scores_json", "queue_reasons", "annotation_status"],
    )
    metadata = {
        "inputRows": len(gold_indices) + len(train_indices) + filtered_quality + duplicate_count,
        "uniqueQualityRows": len(records),
        "goldEvaluationRows": len(gold),
        "unlabeledTrainingPoolRows": len(pool),
        "activeLearningQueueRows": len(active_rows),
        "qualityFilteredRows": filtered_quality,
        "duplicateRowsRemoved": duplicate_count,
        "redactionSpansDetected": redaction_span_count,
        "goldTrainHashOverlap": 0,
        "goldLabelsStatus": "pending_annotation_not_ready_for_evaluation",
        "themeModelUsedForSuggestions": engine.model_version,
        "rawTextSaved": False,
    }
    (output_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "data" / "themes_pipeline_v3")
    parser.add_argument("--gold-size", type=int, default=450)
    parser.add_argument("--model-version", default="v2.0.1")
    args = parser.parse_args()
    result = prepare_dataset(args.input, args.output_dir, args.gold_size, args.model_version)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, fbeta_score

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.constants import THEMES
from app.themes import ThemeEngine, split_contrast_clauses
from scripts.themes_pipeline.common import (
    assert_no_split_leakage,
    binary_brier_score,
    expected_calibration_error,
    labels_from_row,
    per_label_metrics,
)

LABELS = [f"{sentiment}::{theme}" for sentiment in ("positive", "negative") for theme in THEMES]


def _matrix(rows: list[set[str]], labels: list[str]) -> np.ndarray:
    index = {label: position for position, label in enumerate(labels)}
    out = np.zeros((len(rows), len(labels)), dtype=np.int8)
    for row_index, values in enumerate(rows):
        for label in values:
            if label in index:
                out[row_index, index[label]] = 1
    return out


def _process_peak_rss_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except ImportError:
        return None


def _measure_batch(engine: ThemeEngine, texts: list[str]) -> dict[str, float | None]:
    batch = (texts * ((100 + len(texts) - 1) // len(texts)))[:100] if texts else ["A short test comment"] * 100
    engine.predict_batch(batch[:1])
    durations = []
    peak_rss = [_process_peak_rss_mb()]
    stop_sampling = threading.Event()

    def sample_rss() -> None:
        while not stop_sampling.wait(0.01):
            current = _process_peak_rss_mb()
            if current is not None and (peak_rss[0] is None or current > peak_rss[0]):
                peak_rss[0] = current

    sampler = threading.Thread(target=sample_rss, daemon=True)
    tracemalloc.start()
    sampler.start()
    try:
        for _ in range(8):
            started = time.perf_counter()
            engine.predict_batch(batch)
            durations.append((time.perf_counter() - started) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        stop_sampling.set()
        sampler.join()
        tracemalloc.stop()
    return {
        "batchSize": 100,
        "p95LatencyMs": float(np.percentile(durations, 95)),
        "peakRssMb": peak_rss[0],
        "peakPythonHeapMb": float(peak_bytes / (1024 * 1024)),
    }


def evaluate_model(
    gold_csv: Path,
    version: str,
    output_json: Path | None = None,
    training_pool_csv: Path | None = None,
) -> dict:
    frame = pd.read_csv(gold_csv, encoding="utf-8-sig")
    text_column = "redacted_text" if "redacted_text" in frame.columns else "text"
    label_column = "theme_labels" if "theme_labels" in frame.columns else "themes"
    if text_column not in frame.columns or label_column not in frame.columns:
        raise ValueError("Gold evaluation CSV must contain redacted_text and theme_labels columns")
    if frame[label_column].isna().any():
        raise ValueError("Gold set contains missing labels; annotate each row, using blank only for an approved no-theme row")
    if "annotation_status" not in frame.columns or not frame["annotation_status"].astype(str).str.casefold().eq("approved").all():
        raise ValueError("Gold rows must have annotation_status=approved")
    if training_pool_csv is not None:
        assert_no_split_leakage(gold_csv, training_pool_csv)
    texts = frame[text_column].fillna("").astype(str).tolist()
    expected_sets = [labels_from_row(value) for value in frame[label_column]]
    if any(not row for row in expected_sets):
        raise ValueError("Gold set has a row with no theme labels; label it as a supported topic or add an explicit no-theme column")
    engine = ThemeEngine(model_version=version)
    raw_predictions = engine.predict_batch(texts)
    predicted_sets = [
        {f"{prediction.sentiment}::{prediction.name}" for prediction in item[0]}
        for item in raw_predictions
    ]
    y_true = _matrix(expected_sets, LABELS)
    y_pred = _matrix(predicted_sets, LABELS)
    if hasattr(engine, "score_texts_batch"):
        score_rows = engine.score_texts_batch(texts)
        y_scores = np.asarray([[score_rows[row].get(label, 0.0) for label in LABELS] for row in range(len(texts))], dtype=np.float64)
    else:
        y_scores = y_pred.astype(np.float64)
    per_label = per_label_metrics(y_true, y_pred, LABELS)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    mixed_indices = [
        index for index, (labels, text) in enumerate(zip(expected_sets, texts))
        if any(label.startswith("positive::") for label in labels)
        and any(label.startswith("negative::") for label in labels)
        and len(split_contrast_clauses(text)) > 1
    ]
    if mixed_indices:
        mixed_f1 = float(f1_score(y_true[mixed_indices], y_pred[mixed_indices], average="micro", zero_division=0))
    else:
        mixed_f1 = 0.0
    single_clause_indices = [index for index, text in enumerate(texts) if len(split_contrast_clauses(text)) == 1]
    contradictions = 0
    for index in single_clause_indices:
        by_topic: dict[str, set[str]] = {}
        for label in predicted_sets[index]:
            sentiment, topic = label.split("::", 1)
            by_topic.setdefault(topic, set()).add(sentiment)
        contradictions += any(len(sentiments) > 1 for sentiments in by_topic.values())
    contradiction_rate = contradictions / len(single_clause_indices) if single_clause_indices else 0.0
    calibration = {
        "ece": expected_calibration_error(y_true, y_scores),
        "brierScore": binary_brier_score(y_true, y_scores),
    }
    language_scores = {}
    if "language" in frame.columns:
        language_values = frame["language"].fillna("unknown").astype(str).tolist()
        for language in ("en", "manglish", "ml", "hi", "ar"):
            indices = [index for index, value in enumerate(language_values) if value == language]
            if indices:
                language_scores[language] = float(f1_score(y_true[indices], y_pred[indices], average="macro", zero_division=0))
    metrics = {
        "modelVersion": engine.model_version,
        "rows": len(texts),
        "macroF1": macro_f1,
        "microF1": micro_f1,
        "perLabel": per_label,
        "mixedSentimentMultiClauseF1": mixed_f1,
        "singleClauseContradictionRate": contradiction_rate,
        "calibration": calibration,
        "languageMacroF1": language_scores,
        "cpuBatch": _measure_batch(engine, texts),
    }
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-csv", type=Path, required=True)
    parser.add_argument("--version", default="v3.0.0")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--training-pool-csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate_model(args.gold_csv, args.version, args.output_json, args.training_pool_csv), indent=2))


if __name__ == "__main__":
    main()

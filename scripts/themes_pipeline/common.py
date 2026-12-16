from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score

from app.constants import parse_theme_label


def labels_from_row(value: object) -> set[str]:
    if pd.isna(value) or not str(value).strip():
        return set()
    output = set()
    for part in str(value).split("|"):
        if part.strip():
            sentiment, theme = parse_theme_label(part.strip())
            output.add(f"{sentiment}::{theme}")
    return output


def assert_no_split_leakage(gold_csv: Path, training_csv: Path) -> None:
    gold = pd.read_csv(gold_csv, encoding="utf-8-sig")
    training = pd.read_csv(training_csv, encoding="utf-8-sig")
    if "safe_hash" not in gold.columns or "safe_hash" not in training.columns:
        raise ValueError("Both files need safe_hash columns to verify split separation")
    overlap = set(gold["safe_hash"].dropna().astype(str)) & set(training["safe_hash"].dropna().astype(str))
    if overlap:
        raise ValueError(f"Gold/train text leakage detected for {len(overlap)} safe hashes")


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    truth = np.asarray(y_true, dtype=np.int8).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if truth.shape != probs.shape or truth.size == 0:
        raise ValueError("ECE expects equally sized, non-empty binary target and probability arrays")
    if np.any((probs < 0) | (probs > 1)):
        raise ValueError("ECE probabilities must be in [0, 1]")
    predicted = probs >= 0.5
    confidence = np.where(predicted, probs, 1.0 - probs)
    correct = predicted == truth
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        mask = (confidence >= edges[index]) & (confidence < edges[index + 1] if index < bins - 1 else confidence <= edges[index + 1])
        if mask.any():
            result += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return result


def binary_brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    truth = np.asarray(y_true, dtype=np.float64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if truth.shape != probs.shape or truth.size == 0:
        raise ValueError("Brier score expects equally sized, non-empty target and probability arrays")
    return float(np.mean(np.square(probs - truth)))


def per_label_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, dict[str, float]]:
    output = {}
    for index, label in enumerate(labels):
        output[label] = {
            "precision": float(precision_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "recall": float(recall_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "f1": float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "f0.5": float(fbeta_score(y_true[:, index], y_pred[:, index], beta=0.5, zero_division=0)),
        }
    return output


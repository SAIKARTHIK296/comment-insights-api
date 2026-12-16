from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from app.constants import THEMES, make_theme_label, parse_theme_label
from app.embedder import MultilingualEmbedder
from app.schemas import ThemePrediction
from app.text_utils import MODELS_DIR, clean_and_expand_hospital_text

DEFAULT_MODEL_VERSION = "v2.0.1"
MODEL_VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+$")
_NON_LATIN_RE = re.compile(r"[\u0900-\u097F\u0D00-\u0D7F\u0600-\u06FF]")
_PRONOUN_RE = re.compile(r"^(?:they|he|she|it|them|their|his|her|this|that)\b", re.IGNORECASE)
_ABBREVIATION_RE = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof)\.(?=\s)", re.IGNORECASE)
_DOCTOR_NAME_RE = re.compile(
    r"\b(?i:dr\.?|doctor)\s+(?:[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?)(?:\s+[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?){0,2}\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।؟])\s+|[\r\n]+")
_COMPOUND_SPLIT_RE = re.compile(r";\s*|,\s+(?:and|with|aur)\s+|,\s+और\s+|,\s+", re.IGNORECASE)
_PIVOT_SPLIT_RE = re.compile(
    r"(?:\s*,?\s+\b(?:but|however|although|though|except|yet|whereas|while|"
    r"pakshe|pakshae|ennalum|lekin|magar)\b\s+|"
    r"\s*(?:പക്ഷേ|എന്നാൽ|എന്നാലും|लेकिन|परंतु|मगर|لكن|ولكن)\s*)",
    re.IGNORECASE | re.UNICODE,
)
_PIVOT_PREFIX_RE = re.compile(
    r"^(?:but|however|although|though|except|yet|whereas|while|pakshe|pakshae|ennalum|lekin|magar|"
    r"പക്ഷേ|എന്നാൽ|എന്നാലും|लेकिन|परंतु|मगर|لكن|ولكن)\s+",
    re.IGNORECASE | re.UNICODE,
)
_WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_DURATION_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:hours?|hrs?|minutes?|mins?|days?|manikkooru?|ghante)\b",
    re.IGNORECASE,
)
_DELAY_CONTEXT_RE = re.compile(
    r"\b(?:wait(?:ing)?|queue|approval|insurance|billing|discharge|counteril)\b",
    re.IGNORECASE,
)
_HINGLISH_POSITIVE_RE = re.compile(r"\b(?:bahut\s+)?(?:ache|achhe|accha|acchi|acha|achha)\s+(?:the|thi|tha)\b", re.IGNORECASE)
_HINGLISH_NEGATIVE_RE = re.compile(
    r"\b(?:rude\s+tha|extra\s+charges?|update\s+nahi\s+diya|kharab|badtameez)\b",
    re.IGNORECASE,
)
_NEUTRAL_DOCTOR_FACT_RE = re.compile(
    r"\b(?:dr\.?|doctor)\s+[a-z][\w'-]*(?:\s+[a-z][\w'-]*){0,2}\s+"
    r"(?:treated|examined|saw|visited|met|consulted|assessed)\b",
    re.IGNORECASE,
)
_NEUTRAL_ACTIVITY_RE = re.compile(
    r"\b(?:visited|went\s+to|came\s+to|collect(?:ed)?|picked\s+up|booked|scheduled|registered|"
    r"arrived\s+at|attended)\b",
    re.IGNORECASE,
)
_SUBJECTIVE_CUE_RE = re.compile(
    r"\b(?:excellent|brilliant|great|good|kind|helpful|supportive|rude|dismissive|"
    r"poor|bad|wrong|ignored|painful|clear|impatient|careful|thorough|delayed|late|slow)\b",
    re.IGNORECASE,
)
DEFAULT_SENTIMENT_CUTOFF = 0.55
RECOVERY_POLARITY_CUTOFF = 0.78
RECOVERY_CUTOFF_MARGIN = 0.12
RECOVERY_MIN_CUTOFF = 0.35
DEFAULT_CLAUSE_WEIGHT = 1.0
PRONOUN_CLAUSE_WEIGHT = 0.72

_LEGACY_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;।؟\n]+|\s*,\s*|\b(?:but|however|although|though|yet|whereas|while|pakshe|pakshae)\b|പക്ഷേ|എന്നാൽ|लेकिन|परंतु|मगर|لكن|ولكن)",
    flags=re.IGNORECASE | re.UNICODE,
)
_LEGACY_CONJ_SPLIT_RE = re.compile(r"(?:\b(?:and)\b|और|तथा|കൂടാതെ|\s+و\s+)", flags=re.IGNORECASE | re.UNICODE)
_LEGACY_SUBJECT_RE = re.compile(
    r"^\s*((?:(?:the|a|an|my|our|their)\s+)?(?:night[- ]shift nurses?|nursing staff|nurses?|"
    r"attending physician|physician|consulting doctor|doctor|consultant|specialist|staff|reception staff|"
    r"receptionist|security guard|billing team|billing counter|insurance desk|cashier|housekeeping|"
    r"lab staff|laboratory staff|pharmacist|pharmacy|appointment|booking desk|waiting time|queue|"
    r"room|washroom|food|meal|parking|lift|elevator))\b",
    flags=re.IGNORECASE | re.UNICODE,
)
_LEGACY_PRONOUN_RE = re.compile(r"^\s*(?:they|them|he|him|she|her|it|this|that)\b", flags=re.IGNORECASE)


def split_contrast_clauses(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    protected = _ABBREVIATION_RE.sub(lambda match: f"{match.group(1)}\uE000", raw)
    sentences = _SENTENCE_SPLIT_RE.split(protected)
    clauses: list[str] = []
    for sentence in sentences:
        parts = _split_safe_compounds(sentence)
        for part in parts:
            for pivot in _PIVOT_SPLIT_RE.split(part):
                clause = _PIVOT_PREFIX_RE.sub("", pivot.replace("\uE000", ".").strip()).strip(" \t,;:")
                if clause:
                    clauses.append(clause)
    clauses = list(dict.fromkeys(clauses))
    if len(raw.split()) < 2:
        return [raw]
    meaningful = [clause for clause in clauses if len(re.findall(r"\w+", clause, flags=re.UNICODE)) >= 2]
    return meaningful or [raw]


def _split_safe_compounds(text: str) -> list[str]:
    for match in _COMPOUND_SPLIT_RE.finditer(text):
        left, right = text[:match.start()].strip(), text[match.end():].strip()
        if len(_WORD_RE.findall(left)) >= 4 and len(_WORD_RE.findall(right)) >= 4:
            return _split_safe_compounds(left) + _split_safe_compounds(right)
    return [text]


def _rule_sentiment(text: str) -> Optional[str]:
    if _DURATION_RE.search(text) and _DELAY_CONTEXT_RE.search(text):
        return "negative"
    if _HINGLISH_NEGATIVE_RE.search(text):
        return "negative"
    if _HINGLISH_POSITIVE_RE.search(text):
        return "positive"
    if (_NEUTRAL_DOCTOR_FACT_RE.search(text) or _NEUTRAL_ACTIVITY_RE.search(text)) and not _SUBJECTIVE_CUE_RE.search(text):
        return "neutral"
    return None


def is_pronoun_clause(text: str) -> bool:
    return bool(_PRONOUN_RE.match(text.strip()))


def normalize_doctor_names(text: str) -> str:
    return _DOCTOR_NAME_RE.sub("doctor", str(text or ""))


def fuse_embeddings(parent: np.ndarray, clause: np.ndarray, alpha: float) -> np.ndarray:
    fused = alpha * np.asarray(clause, dtype=np.float32) + (1.0 - alpha) * np.asarray(parent, dtype=np.float32)
    norm = float(np.linalg.norm(fused))
    return fused / norm if norm else fused


def _split_legacy_clauses(text: str) -> list[str]:
    primary = [c.strip() for c in _LEGACY_CLAUSE_SPLIT_RE.split(text) if c and c.strip()]
    clauses: list[str] = []
    for part in primary:
        cleaned_part = re.sub(r"^(?:and|but)\s+", "", part, flags=re.IGNORECASE).strip()
        if cleaned_part:
            clauses.append(cleaned_part)
        sub = [s.strip() for s in _LEGACY_CONJ_SPLIT_RE.split(cleaned_part) if s and len(s.strip()) >= 8]
        if len(sub) > 1:
            clauses.extend(sub)
    return list(dict.fromkeys(clauses))


def _add_legacy_context(clauses: list[str]) -> list[str]:
    contextual: list[str] = []
    previous_subject: str | None = None
    for clause in clauses:
        pronoun = _LEGACY_PRONOUN_RE.match(clause)
        if pronoun and previous_subject:
            remainder = clause[pronoun.end():].strip()
            if remainder:
                contextual.append(f"{previous_subject} {remainder}")
        subject = _LEGACY_SUBJECT_RE.match(clause)
        if subject:
            previous_subject = subject.group(1)
    return contextual


def _positive_class_probability(estimator, vectors: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(estimator.predict_proba(vectors), dtype=np.float64)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
    return probabilities[:, positive_index]


class ThemeEngine:
    def __init__(
        self,
        model_path: Optional[Path] = None,
        model_version: Optional[str] = None,
        artifact: Optional[dict] = None,
        embedder=None,
    ) -> None:
        if artifact is None:
            path = self._resolve_model_path(model_path, model_version)
            if not path.exists():
                raise RuntimeError(f"Theme model artifact not found: {path}")
            artifact = joblib.load(path)
        self.artifact = artifact
        self.model_version = str(artifact.get("model_version", artifact.get("modelVersion", "themes_v1.0.0")))
        self.themes = list(artifact.get("themes", THEMES))
        self.thresholds = dict(artifact.get("thresholds", {}))
        self.sentiment_cutoff = float(artifact.get("sentiment_cutoff", DEFAULT_SENTIMENT_CUTOFF))
        self.is_v3 = int(artifact.get("artifact_schema_version", 0)) >= 3 or "topic_heads" in artifact
        if self.is_v3:
            self.topic_heads = dict(artifact["topic_heads"])
            self.sentiment_heads = dict(artifact["sentiment_heads"])
            self.sentiment_classes = list(artifact.get("sentiment_classes", ("positive", "neutral", "negative")))
            alpha = artifact.get("alpha", {})
            self.alpha_default = float(alpha.get("alpha_default", DEFAULT_CLAUSE_WEIGHT))
            self.pronoun_clause_weight = float(alpha.get("pronoun_clause_weight", PRONOUN_CLAUSE_WEIGHT))
            self.embedder = embedder or artifact.get("embedder") or MultilingualEmbedder()
            if set(self.sentiment_classes) != {"positive", "neutral", "negative"}:
                raise ValueError("v3 sentiment head must contain positive, neutral, and negative classes")
        else:
            self.pipeline = artifact["pipeline"]
            self.labels = list(
                artifact.get("labels")
                or [make_theme_label(theme, "negative") for theme in self.themes]
            )

    @staticmethod
    def _resolve_model_path(model_path: Optional[Path], model_version: Optional[str]) -> Path:
        if model_path is not None:
            return Path(model_path)
        env_path = os.getenv("THEMES_MODEL_PATH", "").strip()
        if env_path:
            return Path(env_path)
        requested = model_version or os.getenv("MODEL_VERSION", DEFAULT_MODEL_VERSION)
        requested = requested.strip()
        if requested.startswith("themes_"):
            requested = requested.removeprefix("themes_")
        if not MODEL_VERSION_RE.fullmatch(requested):
            raise ValueError("MODEL_VERSION must use the form vMAJOR.MINOR.PATCH")
        return MODELS_DIR / f"themes_{requested}.pkl"

    def _legacy_score_texts(self, texts: list[str]) -> list[dict[str, float]]:
        safe_inputs = []
        for raw_text in texts:
            raw_text = normalize_doctor_names(raw_text.strip())
            if _NON_LATIN_RE.search(raw_text):
                safe_inputs.append(raw_text.strip())
            else:
                cleaned = clean_and_expand_hospital_text(raw_text)
                safe_inputs.append(cleaned if cleaned.strip() else raw_text.strip())
        matrix = self.pipeline.predict_proba(safe_inputs)
        return [{label: float(row[index]) for index, label in enumerate(self.labels)} for row in matrix]

    def score_texts_batch(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        if not self.is_v3:
            return self._legacy_score_texts(texts)
        return self._predict_v3_batch(texts)[1]

    def predict_text(self, text: Optional[str]) -> tuple[list[ThemePrediction], Optional[str]]:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[Optional[str]]) -> list[tuple[list[ThemePrediction], Optional[str]]]:
        if not self.is_v3:
            return [self._predict_legacy_text(text) for text in texts]
        return self._predict_v3_batch(texts)[0]

    def _predict_v3_batch(self, texts: list[Optional[str]]) -> tuple[list[tuple[list[ThemePrediction], Optional[str]]], list[dict[str, float]]]:
        results: list[tuple[list[ThemePrediction], Optional[str]]] = [([], None) for _ in texts]
        raw_scores: list[dict[str, float]] = [{} for _ in texts]
        prepared: list[tuple[int, str, list[str]]] = []
        for index, value in enumerate(texts):
            if value is None or not str(value).strip():
                results[index] = ([], "missing_or_empty_text")
                continue
            raw = str(value).strip()
            if not re.search(r"[A-Za-z\u0900-\u097F\u0D00-\u0D7F\u0600-\u06FF]", raw):
                continue
            prepared.append((index, raw, split_contrast_clauses(raw)))
        if not prepared:
            return results, raw_scores

        flat_texts: list[str] = []
        for _, parent, clauses in prepared:
            flat_texts.extend((parent, *clauses))
        normalized_texts = {text: normalize_doctor_names(text) for text in flat_texts}
        unique_texts = list(dict.fromkeys(normalized_texts.values()))
        if hasattr(self.embedder, "predict_batch"):
            encoded = self.embedder.predict_batch(unique_texts)
        else:
            encoded = self.embedder.transform(unique_texts)
        row_by_normalized_text = {text: row for row, text in enumerate(unique_texts)}
        embedding_by_text = {
            text: np.asarray(encoded[row_by_normalized_text[normalized]], dtype=np.float32)
            for text, normalized in normalized_texts.items()
        }

        clause_rows: list[tuple[int, str, np.ndarray, np.ndarray]] = []
        for item_index, parent_text, clauses in prepared:
            parent_embedding = embedding_by_text[parent_text]
            for clause in clauses:
                alpha = self.pronoun_clause_weight if is_pronoun_clause(clause) else self.alpha_default
                clause_embedding = embedding_by_text[clause]
                fused = fuse_embeddings(parent_embedding, clause_embedding, alpha)
                clause_rows.append((item_index, clause, fused, clause_embedding))

        topic_vectors = np.vstack([row[2] for row in clause_rows])
        sentiment_vectors = np.vstack([row[3] for row in clause_rows])
        topic_probabilities = np.column_stack(
            [_positive_class_probability(self.topic_heads[theme], topic_vectors) for theme in self.themes]
        )
        sentiment_probabilities = np.column_stack(
            [_positive_class_probability(self.sentiment_heads[sentiment], sentiment_vectors) for sentiment in self.sentiment_classes]
        )
        totals = sentiment_probabilities.sum(axis=1, keepdims=True)
        sentiment_probabilities = np.divide(
            sentiment_probabilities,
            totals,
            out=np.full_like(sentiment_probabilities, 1.0 / len(self.sentiment_classes)),
            where=totals > 0,
        )

        best_by_item: list[dict[tuple[str, str], tuple[float, str]]] = [dict() for _ in texts]
        clause_scores: list[tuple[int, str, np.ndarray, np.ndarray, str, Optional[str]]] = []
        for row_index, (item_index, evidence, _, _) in enumerate(clause_rows):
            sentiment_index = int(np.argmax(sentiment_probabilities[row_index]))
            model_sentiment = self.sentiment_classes[sentiment_index]
            rule_sentiment = _rule_sentiment(evidence)
            clause_scores.append(
                (item_index, evidence, topic_probabilities[row_index], sentiment_probabilities[row_index], model_sentiment, rule_sentiment)
            )
            sentiment = model_sentiment
            if rule_sentiment is not None:
                sentiment = rule_sentiment
                if sentiment == "neutral":
                    continue
                polarity_score = 1.0
            elif sentiment == "neutral" or max(
                float(sentiment_probabilities[row_index, self.sentiment_classes.index("positive")]),
                float(sentiment_probabilities[row_index, self.sentiment_classes.index("negative")]),
            ) < self.sentiment_cutoff:
                continue
            else:
                polarity_score = float(sentiment_probabilities[row_index, sentiment_index])
            for theme_index, theme in enumerate(self.themes):
                joint_score = float(topic_probabilities[row_index, theme_index]) * polarity_score
                confidence = float(np.sqrt(joint_score))
                label = make_theme_label(theme, sentiment)
                raw_scores[item_index][label] = max(raw_scores[item_index].get(label, 0.0), confidence)
                cutoff = float(np.sqrt(max(0.0, self.thresholds.get(label, 0.50))))
                if confidence < cutoff:
                    continue
                key = (theme, sentiment)
                if confidence > best_by_item[item_index].get(key, (0.0, ""))[0]:
                    best_by_item[item_index][key] = (confidence, evidence)

        for item_index, predictions in enumerate(best_by_item):
            if predictions:
                continue
            candidates: list[tuple[float, str, str, str]] = []
            for row_item_index, evidence, topic_row, sentiment_row, model_sentiment, rule_sentiment in clause_scores:
                if row_item_index != item_index or model_sentiment == "neutral":
                    continue
                positive_score = float(sentiment_row[self.sentiment_classes.index("positive")])
                negative_score = float(sentiment_row[self.sentiment_classes.index("negative")])
                if max(positive_score, negative_score) < RECOVERY_POLARITY_CUTOFF:
                    continue
                sentiment = rule_sentiment or model_sentiment
                if sentiment == "neutral":
                    continue
                polarity_score = 1.0 if rule_sentiment is not None else float(
                    sentiment_row[self.sentiment_classes.index(sentiment)]
                )
                for theme_index, theme in enumerate(self.themes):
                    label = make_theme_label(theme, sentiment)
                    confidence = float(np.sqrt(float(topic_row[theme_index]) * polarity_score))
                    standard_cutoff = float(np.sqrt(max(0.0, self.thresholds.get(label, 0.50))))
                    recovery_cutoff = max(standard_cutoff - RECOVERY_CUTOFF_MARGIN, RECOVERY_MIN_CUTOFF)
                    raw_scores[item_index][label] = max(raw_scores[item_index].get(label, 0.0), confidence)
                    if confidence >= recovery_cutoff:
                        candidates.append((confidence, theme, sentiment, evidence))
            if candidates:
                confidence, theme, sentiment, evidence = max(candidates, key=lambda item: item[0])
                best_by_item[item_index][(theme, sentiment)] = (confidence, evidence)

        for item_index, predictions in enumerate(best_by_item):
            ordered = sorted(predictions.items(), key=lambda pair: pair[1][0], reverse=True)
            results[item_index] = (
                [
                    ThemePrediction(name=theme, sentiment=sentiment, confidence=round(score, 4), evidence=evidence)
                    for (theme, sentiment), (score, evidence) in ordered
                ],
                None,
            )
        return results, raw_scores

    def _predict_legacy_text(self, text: Optional[str]) -> tuple[list[ThemePrediction], Optional[str]]:
        if text is None or not str(text).strip():
            return [], "missing_or_empty_text"
        raw = str(text).strip()
        if not re.search(r"[A-Za-z\u0900-\u097F\u0D00-\u0D7F\u0600-\u06FF]", raw):
            return [], None
        clauses = _split_legacy_clauses(raw)
        if not clauses:
            return [], None
        score_inputs = list(dict.fromkeys([raw, *clauses, *_add_legacy_context(clauses)]))
        score_rows = self._legacy_score_texts(score_inputs)
        best_per_label: dict[str, tuple[float, str]] = {}
        for source_text, scores in zip(score_inputs, score_rows):
            for label, probability in scores.items():
                sentiment, theme = parse_theme_label(label)
                threshold = self.thresholds.get(label, self.thresholds.get(theme, 0.50))
                if probability >= float(threshold) and probability > best_per_label.get(label, (0.0, ""))[0]:
                    best_per_label[label] = (probability, source_text)
        predictions = [
            ThemePrediction(
                name=parse_theme_label(label)[1],
                sentiment=parse_theme_label(label)[0],
                confidence=round(score, 4),
            )
            for label, (score, _) in sorted(best_per_label.items(), key=lambda entry: entry[1][0], reverse=True)
        ]
        return predictions, None

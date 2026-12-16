from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.themes import (
    ThemeEngine,
    _positive_class_probability,
    fuse_embeddings,
    is_pronoun_clause,
    normalize_doctor_names,
    split_contrast_clauses,
)

MISSED_ITEMS = {
    "item_2": "Dr. Suresh Menon performed my knee surgery brilliantly, and the post-operative physiotherapy team was supportive throughout recovery.",
    "item_5": "Dr. Ananya Sharma made our entire maternity stay stress-free, with attentive night nurses and hygienic rooms.",
    "item_8": "We are deeply grateful to Dr. Arjun Kapoor and the oncology nursing staff for their compassion, cleanliness, and timely updates.",
    "item_12": "Dr. Neha Verma was rude and dismissive when we asked about alternative treatments and possible side effects.",
    "item_30": "Overall, the hospital infrastructure, laboratory accuracy, and post-operative physiotherapy under Dr. Arvind Swamy were genuinely reassuring, but the discharge summary desk kept our elderly parents waiting from morning until evening without clear updates.",
    "item_32": "Dr. Ajay Thomas nalla doctor aanu, nursing staffum room cleanlinessum valare nannayirunnu.",
    "item_33": "ഡോ. സുരേഷ് വളരെ നന്നായി ചികിത്സിച്ചു, പക്ഷേ ഫാർമസിയിൽ മരുന്ന് കിട്ടാൻ ഒരുപാട് സമയം എടുത്തു.",
    "item_35": "Dr. Vivek Agarwal ke liye 3 ghante OPD mein wait kiya, kisi ne update nahi diya aur room bhi saaf nahi tha.",
    "item_42": "Dr. Vikram Rao referred patient [PATIENT_1] to Dr. Sneha Pillai; both doctors were helpful, but reception asked for Aadhaar [AADHAAR] twice and never called [PHONE_1] or emailed [EMAIL_1].",
    "item_43": "I visited the cardiology OPD desk at 10 AM on Tuesday to collect the printed ECG copy.",
}


def _sentiment_scores(engine: ThemeEngine, vector: np.ndarray) -> dict[str, float]:
    scores = {
        sentiment: float(_positive_class_probability(head, vector[None, :])[0])
        for sentiment, head in engine.sentiment_heads.items()
    }
    total = sum(scores.values())
    return {name: value / total for name, value in scores.items()} if total else scores


def print_item_scores(engine: ThemeEngine, item_id: str, text: str) -> None:
    clauses = split_contrast_clauses(text)
    normalized = list(dict.fromkeys(normalize_doctor_names(value) for value in (text, *clauses)))
    embeddings = engine.embedder.predict_batch(normalized)
    vector_by_text = dict(zip(normalized, embeddings))
    parent_vector = vector_by_text[normalize_doctor_names(text)]
    predictions, omitted_reason = engine.predict_text(text)
    tagged_evidence = {prediction.evidence for prediction in predictions}
    before = "none"
    after = ", ".join(
        f"{prediction.name}/{prediction.sentiment}={prediction.confidence:.4f}"
        for prediction in predictions
    ) or "none"
    print(f"{item_id}: before themes={before}; after themes={after}; omittedReason={omitted_reason}")
    for index, clause in enumerate(clauses, start=1):
        vector = vector_by_text[normalize_doctor_names(clause)]
        alpha = engine.pronoun_clause_weight if is_pronoun_clause(clause) else engine.alpha_default
        topic_vector = fuse_embeddings(parent_vector, vector, alpha)
        topics = {
            topic: float(_positive_class_probability(head, topic_vector[None, :])[0])
            for topic, head in engine.topic_heads.items()
        }
        sentiments = _sentiment_scores(engine, vector)
        top_topics = sorted(topics.items(), key=lambda item: item[1], reverse=True)[:2]
        topic_text = ", ".join(f"{topic}={score:.4f}" for topic, score in top_topics)
        status = "tagged" if clause in tagged_evidence else "DROPPED"
        print(
            f"  {status} clause {index}: {clause}\n"
            f"    P_pos={sentiments.get('positive', 0.0):.4f} "
            f"P_neg={sentiments.get('negative', 0.0):.4f} "
            f"P_neu={sentiments.get('neutral', 0.0):.4f}; top P_topic: {topic_text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v3.0.0")
    parser.add_argument("--items", nargs="*", default=list(MISSED_ITEMS))
    args = parser.parse_args()
    engine = ThemeEngine(model_version=args.version)
    print(f"Model: {engine.model_version}")
    for item_id in args.items:
        if item_id not in MISSED_ITEMS:
            parser.error(f"Unknown item ID: {item_id}")
        print_item_scores(engine, item_id, MISSED_ITEMS[item_id])


if __name__ == "__main__":
    main()

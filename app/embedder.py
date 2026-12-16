from __future__ import annotations

import re
import unicodedata
import logging
import os
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Global in-memory cache so the SentenceTransformer loads ONCE per server process
_MODEL_CACHE: dict[str, object] = {}

# Romanized Malayalam (Manglish) -> English bridge so pretrained multilingual
# embeddings map code-mixed hospital feedback accurately alongside native scripts.
MANGLISH_MAP: dict[str, str] = {
    "valare": "very",
    "kooduthal": "too much long",
    "kooduthalaanu": "too much long",
    "thamasam": "delay waiting",
    "thamasichu": "delayed",
    "kaathirippu": "waiting",
    "aayirunnu": "was",
    "aanu": "is",
    "pakshe": "but",
    "pakshae": "but",
    "mosham": "very bad poor",
    "vrithiked": "dirty unclean",
    "vrithikedum": "dirty unclean",
    "vrithi": "clean",
    "vrithiyilla": "not clean dirty",
    "illa": "no not available",
    "illayirunnu": "was not available",
    "kittilla": "did not receive",
    "kittan": "to get",
    "kittiyilla": "not received",
    "paranjilla": "did not explain",
    "vyakthamayi": "clearly",
    "nallathaanu": "is good",
    "nallathu": "good",
    "nannayi": "well nicely",
    "marunnu": "medicine",
    "bhakshanam": "food",
    "thanutha": "cold",
    "sahayam": "help",
    "sahayavum": "help",
    "thannilla": "did not give",
    "vannilla": "did not come",
    "manikkoor": "hours",
    "oru": "one",
    "randu": "two",
    "perumaattam": "behaviour",
    "paricharanam": "care",
}

_MANGLISH_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(MANGLISH_MAP, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

_ACRONYM_MAP = {
    "tpa": "third party administrator",
    "opd": "outpatient department",
    "ipd": "inpatient department",
    "ot": "operating theatre",
    "icu": "intensive care unit",
    "uhid": "unique hospital identifier",
    "mrn": "medical record number",
}
_ACRONYM_RE = re.compile(r"\b(" + "|".join(_ACRONYM_MAP) + r")\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_MEDICAL_ID_RE = re.compile(r"\b(?:MRN|UHID)\s*[-:#]?\s*[A-Z0-9][A-Z0-9-]{3,}\b", re.IGNORECASE)
_BRACKETED_PLACEHOLDER_RE = re.compile(r"\[[^\]]{1,80}\]")
_PHONE_RE = re.compile(r"(?<!\w)\+?\d(?:[\s().-]*\d){8,14}(?!\w)")
LOGGER = logging.getLogger(__name__)


def clean_for_embedding(text: str) -> str:
    cleaned = str(text or "")
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _MEDICAL_ID_RE.sub(" ", cleaned)
    cleaned = _BRACKETED_PLACEHOLDER_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" \t,;:")


def normalize_multilingual_text(text: str) -> str:
    """Unicode-safe normalizer preserving Malayalam, Hindi, Arabic, and English."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).strip()
    if not s:
        return ""
    s = _MANGLISH_RE.sub(lambda m: MANGLISH_MAP[m.group(0).lower()], s)
    s = _ACRONYM_RE.sub(lambda m: _ACRONYM_MAP[m.group(0).lower()], s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class MultilingualEmbedder(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer wrapping SentenceTransformers.
    Maps English, Malayalam, Manglish, Hindi, and Arabic into ONE shared 384-d space.
    Saves only `model_name` in .pkl files (keeping .pkl < 100 KB).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size: int = 64,
        backend: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.backend = (backend or os.getenv("EMBEDDER_BACKEND", "pytorch")).strip().lower()

    def _get_model(self):
        model = _MODEL_CACHE.get(self.model_name)
        if model is None:
            from sentence_transformers import SentenceTransformer

            requested = getattr(self, "backend", os.getenv("EMBEDDER_BACKEND", "pytorch")).strip().lower()
            if requested not in {"auto", "pytorch", "onnx", "openvino"}:
                raise ValueError("EMBEDDER_BACKEND must be auto, pytorch, onnx, or openvino")
            backends = ["onnx", "openvino", "pytorch"] if requested == "auto" else [requested]
            if requested in {"onnx", "openvino"}:
                backends.append("pytorch")
            last_error = None
            for backend in dict.fromkeys(backends):
                try:
                    if backend == "pytorch":
                        model = SentenceTransformer(self.model_name, device="cpu", backend="torch")
                    else:
                        model = SentenceTransformer(self.model_name, device="cpu", backend=backend)
                    self.backend = backend
                    break
                except Exception as exc:
                    last_error = exc
                    LOGGER.warning("Sentence Transformer backend %s unavailable; trying CPU fallback", backend)
            if model is None:
                raise RuntimeError("Could not load the multilingual sentence model on CPU") from last_error
            _MODEL_CACHE[self.model_name] = model
        return model

    def fit(self, X: Iterable[str], y=None) -> "MultilingualEmbedder":
        return self

    def predict_batch(self, texts: Iterable[str]) -> np.ndarray:
        normalized = [normalize_multilingual_text(clean_for_embedding(x)) for x in texts]
        if not normalized:
            return np.empty((0, 384), dtype=np.float32)
        unique_texts: list[str] = []
        positions: dict[str, int] = {}
        inverse: list[int] = []
        for text in normalized:
            if text not in positions:
                positions[text] = len(unique_texts)
                unique_texts.append(text)
            inverse.append(positions[text])
        model = self._get_model()
        embs = model.encode(
            unique_texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        unique_embeddings = np.asarray(embs, dtype=np.float32)
        return unique_embeddings[np.asarray(inverse, dtype=np.int64)]

    def transform(self, X: Iterable[str]) -> np.ndarray:
        return self.predict_batch(X)

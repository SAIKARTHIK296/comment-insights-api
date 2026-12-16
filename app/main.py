import os
import re
import sys
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.anomalies import AnomalyEngine
from app.auth import validate_auth_config, verify_token
from app.language import LanguageDetector
from app.quality import QualityEngine
from app.redact import RedactionEngine
from app.redact_views import LLMSafePseudonymizer, apply_redaction_view
from app.schemas import (
    AnomalyBatchRequest,
    AnomalyPointRequest,
    AnomalyResponse,
    QualityRequestItem,
    QualityResponseItem,
    RedactionEntity,
    RedactionRequestItem,
    RedactionResponseItem,
    ThemeRequestItem,
    ThemeResponseItem,
)
from app.themes import ThemeEngine

T = TypeVar("T")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "5000"))
SUPPORTED_THEME_LANGUAGES = {"en", "ml", "manglish", "hinglish", "hi", "ar"}
DOUBLE_LETTER_WORDS = {
    "good",
    "poor",
    "staff",
    "need",
    "needs",
    "feel",
    "keep",
    "too",
    "room",
    "rooms",
    "billing",
    "appointment",
    "better",
    "all",
    "full",
    "will",
    "well",
    "call",
    "tell",
    "less",
    "miss",
    "pass",
    "issue",
    "issues",
    "happy",
    "sorry",
    "horrible",
    "terrible",
    "excellent",
    "awesome",
    "smooth",
    "appreciated",
    "cleanliness",
    "attention",
    "support",
    "really",
    "actually",
    "overall",
    "still",
}
POSITIVE_KEYWORDS = {
    "good",
    "great",
    "excellent",
    "awesome",
    "nice",
    "best",
    "happy",
    "satisfied",
    "wonderful",
    "super",
    "superb",
    "helpful",
    "friendly",
    "caring",
    "polite",
    "thanks",
    "thank",
    "thankyou",
    "appreciated",
    "smooth",
    "love",
    "loved",
    "amazing",
    "fantastic",
    "neat",
    "clean",
    "well",
    "fine",
    "pleasant",
    "comfortable",
    "recommended",
    "recommend",
    "nallathu",
    "nallathaanu",
    "adipoli",
    "shukriya",
    "accha",
    "acha",
}
NEGATIVE_OR_CONTRAST_KEYWORDS = {
    "but",
    "however",
    "although",
    "though",
    "except",
    "yet",
    "pakshe",
    "pakshae",
    "lekin",
    "magar",
    "bad",
    "worst",
    "poor",
    "rude",
    "slow",
    "delay",
    "delayed",
    "waiting",
    "wait",
    "money",
    "costly",
    "expensive",
    "overcharged",
    "billing",
    "dirty",
    "unclean",
    "pathetic",
    "horrible",
    "terrible",
    "useless",
    "careless",
    "negligent",
    "issue",
    "issues",
    "problem",
    "problems",
    "complaint",
    "complaints",
    "disappointed",
    "not",
    "never",
    "no",
    "none",
    "nothing",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "cant",
    "can't",
    "cannot",
    "wont",
    "won't",
    "need",
    "needs",
    "improve",
    "improvement",
    "less",
    "lack",
    "missing",
    "wrong",
    "waste",
    "unprofessional",
    "late",
    "long",
    "hours",
    "charge",
    "charges",
    "charged",
    "avoid",
}


def _ensure_batch(items: Union[list[T], T], max_size: int = MAX_BATCH_SIZE) -> list[T]:
    batch = items if isinstance(items, list) else [items]
    if len(batch) > max_size:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size exceeds limit of {max_size}.",
        )
    return batch


def resolve_item_ids(items: list[Any]) -> list[str]:
    explicit_ids: list[Optional[str]] = []
    used_ids: set[str] = set()
    for item in items:
        raw_id = getattr(item, "id", None)
        item_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if item_id:
            if item_id in used_ids:
                raise HTTPException(status_code=422, detail="Duplicate explicit item IDs in batch")
            used_ids.add(item_id)
            explicit_ids.append(item_id)
        else:
            explicit_ids.append(None)

    resolved_ids: list[str] = []
    next_fallback_index = 1
    for item_id in explicit_ids:
        if item_id is not None:
            resolved_ids.append(item_id)
            continue
        while f"idno_{next_fallback_index}" in used_ids:
            next_fallback_index += 1
        fallback_id = f"idno_{next_fallback_index}"
        used_ids.add(fallback_id)
        resolved_ids.append(fallback_id)
        next_fallback_index += 1
    return resolved_ids


def _is_emoji_char(ch: str) -> bool:
    code = ord(ch)
    if code >= 0x1F000 or (0x2600 <= code <= 0x27BF):
        return True
    return unicodedata.category(ch) == "So"


def _is_supported_alpha(ch: str) -> bool:
    code = ord(ch)
    if ("a" <= ch.lower() <= "z") or (0x00C0 <= code <= 0x024F):
        return True
    if 0x0D00 <= code <= 0x0D7F:
        return True
    if 0x0900 <= code <= 0x097F:
        return True
    if (0x0600 <= code <= 0x06FF) or (0x0750 <= code <= 0x077F) or (0x08A0 <= code <= 0x08FF):
        return True
    return False


def _has_unsupported_script(text: str) -> bool:
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return False
    supported = sum(1 for ch in alpha_chars if _is_supported_alpha(ch))
    return (supported / len(alpha_chars)) < 0.5


def _is_repeated_gibberish(text: str) -> bool:
    alpha_tokens = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    if not alpha_tokens:
        return False
    joined = "".join(alpha_tokens)
    if len(joined) >= 3 and len(set(joined)) == 1:
        return True
    if all(len(tok) >= 3 and len(set(tok)) == 1 for tok in alpha_tokens):
        return True
    return False


def _normalize_stretched_word(match: re.Match[str]) -> str:
    word = match.group(0)
    double_collapsed = re.sub(r"(.)\1{2,}", r"\1\1", word, flags=re.IGNORECASE)
    if double_collapsed.lower() in DOUBLE_LETTER_WORDS:
        return double_collapsed
    single_collapsed = re.sub(r"(.)\1{2,}", r"\1", word, flags=re.IGNORECASE)
    if (
        single_collapsed.lower() in POSITIVE_KEYWORDS
        or single_collapsed.lower() in NEGATIVE_OR_CONTRAST_KEYWORDS
    ):
        return single_collapsed
    return double_collapsed


def _normalize_stretched_text(text: str) -> str:
    return re.sub(r"[A-Za-z]{3,}", _normalize_stretched_word, text)


def _theme_precheck_reason(raw_text: str, detected_lang: str, quality_engine: Any = None) -> Optional[str]:
    stripped = raw_text.strip()
    if not stripped:
        return "missing_or_empty_text"
    if not any(ch.isalpha() for ch in stripped):
        if any(_is_emoji_char(ch) for ch in stripped):
            return "emoji_only"
        return "no_alphabetic_text"
    if _is_repeated_gibberish(stripped):
        return "repeated_chars"
    if _has_unsupported_script(stripped):
        return "unsupported_language"
    if len(stripped) < 3:
        return "too_short"
    if quality_engine is not None:
        meaningful, _, quality_reason = quality_engine.score_text(stripped)
        if not meaningful:
            return quality_reason
    if detected_lang not in SUPPORTED_THEME_LANGUAGES:
        return "unsupported_language"
    return None


def _detect_language(detector: Any, text: Optional[str], override: Optional[str] = None) -> str:
    if override and str(override).strip():
        return str(override).strip().lower()
    if text is None or not str(text).strip():
        return "unknown"
    raw = str(text)
    for method_name in ("detect", "predict", "_detect_language"):
        fn = getattr(detector, method_name, None)
        if callable(fn):
            res = fn(raw)
            if isinstance(res, tuple):
                return str(res[0])
            if isinstance(res, dict):
                return str(res.get("language", "unknown"))
            return str(res)
    return "unknown"


def _extract_spans_from_redactor(redactor: Any, item: RedactionRequestItem) -> list[Any]:
    raw_text = item.text or ""
    for method_name in ("redact_text", "redact"):
        fn = getattr(redactor, method_name, None)
        if callable(fn):
            res = fn(raw_text)
            if isinstance(res, tuple):
                return list(res[1])
            if hasattr(res, "entities") and res.entities is not None:
                return list(res.entities)
            if hasattr(res, "redactions") and res.redactions is not None:
                return list(res.redactions)
            if isinstance(res, dict):
                return list(res.get("entities") or res.get("redactions") or [])
    batch_fn = getattr(redactor, "redact_batch", None)
    if callable(batch_fn):
        batch_res = batch_fn([item])
        if batch_res:
            first = batch_res[0]
            if hasattr(first, "entities") and first.entities is not None:
                return list(first.entities)
            if hasattr(first, "redactions") and first.redactions is not None:
                return list(first.redactions)
            if isinstance(first, dict):
                return list(first.get("entities") or first.get("redactions") or [])
    return []


def _coerce_quality_result(
    res: Any,
    item_id: str,
    detected_lang: str,
) -> Optional[QualityResponseItem]:
    if isinstance(res, QualityResponseItem):
        return res.model_copy(update={"id": item_id})
    if isinstance(res, dict):
        data = dict(res)
        data["id"] = item_id
        data.setdefault("language", detected_lang)
        if "is_meaningful" in data and "isMeaningful" not in data:
            data["isMeaningful"] = data.pop("is_meaningful")
        if "meaningful" in data and "isMeaningful" not in data:
            data["isMeaningful"] = data.pop("meaningful")
        if "quality_score" in data and "qualityScore" not in data:
            data["qualityScore"] = data.pop("quality_score")
        if "score" in data and "qualityScore" not in data:
            data["qualityScore"] = data.pop("score")
        if "reasons" in data and "reason" not in data:
            rsns = data.pop("reasons")
            data["reason"] = rsns[0] if isinstance(rsns, (list, tuple)) and rsns else None
        if isinstance(data.get("reason"), (list, tuple)):
            rsns = data["reason"]
            data["reason"] = rsns[0] if rsns else None
        return QualityResponseItem(**data)
    if isinstance(res, tuple):
        is_m = bool(res[0])
        sc = float(res[1]) if len(res) > 1 else (1.0 if is_m else 0.0)
        rsn = res[2] if len(res) > 2 else None
        if isinstance(rsn, (list, tuple)):
            rsn = rsn[0] if rsn else None
        return QualityResponseItem(
            id=item_id,
            isMeaningful=is_m,
            qualityScore=round(sc, 4),
            reason=rsn,
            language=detected_lang,
        )
    if hasattr(res, "model_dump"):
        data = res.model_dump()
        data["id"] = item_id
        data.setdefault("language", detected_lang)
        return QualityResponseItem(**data)
    if hasattr(res, "isMeaningful") or hasattr(res, "is_meaningful") or hasattr(res, "meaningful"):
        is_m = bool(
            getattr(
                res,
                "isMeaningful",
                getattr(res, "is_meaningful", getattr(res, "meaningful", False)),
            )
        )
        sc = float(
            getattr(
                res,
                "qualityScore",
                getattr(res, "quality_score", getattr(res, "score", 1.0 if is_m else 0.0)),
            )
        )
        rsn = getattr(res, "reason", getattr(res, "reasons", None))
        if isinstance(rsn, (list, tuple)):
            rsn = rsn[0] if rsn else None
        lang = getattr(res, "language", detected_lang) or detected_lang
        return QualityResponseItem(
            id=item_id,
            isMeaningful=is_m,
            qualityScore=round(sc, 4),
            reason=rsn,
            language=lang,
        )
    return None


def _evaluate_quality_item(
    quality_engine: Any,
    lang_detector: Any,
    item: QualityRequestItem,
    item_id: str,
) -> QualityResponseItem:
    raw_text = item.text or ""
    detected_lang = _detect_language(lang_detector, raw_text, item.language)
    single_methods = (
        "evaluate",
        "evaluate_text",
        "evaluate_comment",
        "score",
        "score_text",
        "score_comment",
        "assess",
        "assess_text",
        "check",
        "check_text",
        "predict",
        "predict_text",
        "analyze",
        "classify",
    )
    for method_name in single_methods:
        fn = getattr(quality_engine, method_name, None)
        if not callable(fn):
            continue
        res = None
        for args, kwargs in (
            ((raw_text,), {"language": detected_lang}),
            ((raw_text,), {"lang": detected_lang}),
            ((raw_text, detected_lang), {}),
            ((raw_text,), {}),
            ((item,), {}),
        ):
            try:
                res = fn(*args, **kwargs)
                break
            except TypeError:
                continue
        coerced = _coerce_quality_result(res, item_id, detected_lang)
        if coerced is not None:
            return coerced
    batch_methods = (
        "evaluate_batch",
        "score_batch",
        "assess_batch",
        "check_batch",
        "predict_batch",
    )
    for method_name in batch_methods:
        fn = getattr(quality_engine, method_name, None)
        if callable(fn):
            batch_res = fn([item])
            if batch_res:
                coerced = _coerce_quality_result(batch_res[0], item_id, detected_lang)
                if coerced is not None:
                    return coerced
    return QualityResponseItem(
        id=item_id,
        isMeaningful=bool(raw_text.strip()),
        qualityScore=1.0 if raw_text.strip() else 0.0,
        reason=None if raw_text.strip() else "empty_text",
        language=detected_lang,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_auth_config()
    app.state.lang_detector = LanguageDetector()
    app.state.theme_engine = ThemeEngine()
    app.state.redaction_engine = RedactionEngine()
    app.state.quality_engine = QualityEngine()
    app.state.anomaly_engine = AnomalyEngine()
    yield


app = FastAPI(
    title="Comment Insights API",
    version="1.1.0",
    description=(
        "Stateless hospital patient feedback microservice for multilingual complaint theme tagging, "
        "personal-data redaction (strict, staff, and reveal_all views), comment quality scoring, "
        "and daily department anomaly alerts."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health(request: Request):
    theme_engine = getattr(request.app.state, "theme_engine", None)
    lang_detector = getattr(request.app.state, "lang_detector", None)
    return {
        "status": "ok",
        "themeModelVersion": getattr(theme_engine, "model_version", "themes_v1.0.0"),
        "languageModelVersion": getattr(lang_detector, "model_version", "lang_v1.0.0"),
    }


@app.post(
    "/v1/themes",
    response_model=list[ThemeResponseItem],
    response_model_exclude_unset=True,
)
def predict_themes(
    items: Union[list[ThemeRequestItem], ThemeRequestItem],
    request: Request,
    _: None = Depends(verify_token),
):
    batch = _ensure_batch(items)
    resolved_ids = resolve_item_ids(batch)
    theme_engine: ThemeEngine = request.app.state.theme_engine
    lang_detector = request.app.state.lang_detector
    quality_engine: QualityEngine = request.app.state.quality_engine
    prepared: list[tuple[str, Optional[str], Optional[str], Optional[str]]] = []
    eligible_indices: list[int] = []
    eligible_texts: list[str] = []
    for index, item in enumerate(batch):
        raw_text = item.text or ""
        if not item.language and _has_unsupported_script(raw_text):
            lang = "unknown"
        else:
            lang = _detect_language(lang_detector, raw_text, item.language)
        reason = _theme_precheck_reason(raw_text, lang, quality_engine)
        cleaned_text = None if reason is not None else _normalize_stretched_text(raw_text)
        prepared.append((raw_text, lang, reason, cleaned_text))
        if cleaned_text is not None:
            eligible_indices.append(index)
            eligible_texts.append(cleaned_text)
    if hasattr(theme_engine, "predict_batch"):
        predicted = theme_engine.predict_batch(eligible_texts)
    else:
        predicted = [theme_engine.predict_text(text) for text in eligible_texts]
    predictions_by_index = dict(zip(eligible_indices, predicted))
    results: list[ThemeResponseItem] = []
    for index, (item_id, item) in enumerate(zip(resolved_ids, batch)):
        raw_text, lang, precheck_reason, cleaned_text = prepared[index]
        if precheck_reason is not None:
            preds, omitted = [], precheck_reason
        else:
            preds, omitted = predictions_by_index[index]
        results.append(
            ThemeResponseItem(
                id=item_id,
                themes=preds,
                language=lang,
                modelVersion=theme_engine.model_version,
                omittedReason=omitted,
            )
        )
    return results


@app.post(
    "/v1/redact",
    response_model=list[RedactionResponseItem],
    response_model_exclude_none=True,
)
def redact_comments(
    items: Union[list[RedactionRequestItem], RedactionRequestItem],
    request: Request,
    view: Literal["strict", "staff", "reveal_all", "llm_safe"] = Query(
        default="strict",
        description=(
            "strict = mask all PII (default, benchmark/test safe); "
            "staff = mask redactedText while returning matchedText + label in redactions; "
            "reveal_all = keep Name, MRN/UHID, Phone, Email visible inline with action='kept' "
            "(government IDs Aadhaar/Emirates ID/Iqama stay force-redacted); "
            "llm_safe = pseudonymize doctor names and replace patient PII with batch-scoped placeholders"
        ),
    ),
    keep_types: Optional[list[str]] = Query(
        default=None,
        description="Optional entity types to keep visible (e.g., NAME, PHONE, MRN_UHID, EMAIL)",
    ),
    include_themes: bool = Query(
        default=False,
        description="Set true to also return complaint themes for each comment",
    ),
    include_original: bool = Query(
        default=False,
        description="Set true to include the original, unredacted comment in each response",
    ),
    _: None = Depends(verify_token),
):
    batch = _ensure_batch(items)
    resolved_ids = resolve_item_ids(batch)
    redactor = request.app.state.redaction_engine
    theme_engine: ThemeEngine = request.app.state.theme_engine
    llm_safe_formatter = LLMSafePseudonymizer() if view == "llm_safe" else None
    theme_predictions: list[Optional[list]] = [None] * len(batch)
    if include_themes:
        theme_texts = [item.text or "" for item in batch]
        if hasattr(theme_engine, "predict_batch"):
            predicted = theme_engine.predict_batch(theme_texts)
        else:
            predicted = [theme_engine.predict_text(text) for text in theme_texts]
        theme_predictions = [result[0] for result in predicted]
    results: list[RedactionResponseItem] = []
    for index, (item_id, item) in enumerate(zip(resolved_ids, batch)):
        raw_text = item.text or ""
        raw_spans = _extract_spans_from_redactor(redactor, item)
        if llm_safe_formatter:
            formatted_text, formatted_dicts = llm_safe_formatter.apply(raw_text, raw_spans)
        else:
            formatted_text, formatted_dicts = apply_redaction_view(
                original_text=raw_text,
                spans=raw_spans,
                view=view,
                keep_types=keep_types,
            )
        formatted_entities = [RedactionEntity(**d) for d in formatted_dicts]
        preds = theme_predictions[index]
        if view == "strict" and not keep_types:
            results.append(
                RedactionResponseItem(
                    id=item_id,
                    originalText=raw_text if include_original else None,
                    redactedText=formatted_text,
                    entities=formatted_entities,
                    themes=preds,
                )
            )
        else:
            results.append(
                RedactionResponseItem(
                    id=item_id,
                    originalText=raw_text if include_original else None,
                    redactedText=formatted_text,
                    redactions=formatted_entities,
                    themes=preds,
                )
            )
    return results


@app.post(
    "/v1/comment-quality",
    response_model=list[QualityResponseItem],
)
def comment_quality(
    items: Union[list[QualityRequestItem], QualityRequestItem],
    request: Request,
    _: None = Depends(verify_token),
):
    batch = _ensure_batch(items)
    resolved_ids = resolve_item_ids(batch)
    quality_engine = request.app.state.quality_engine
    lang_detector = request.app.state.lang_detector
    return [
        _evaluate_quality_item(quality_engine, lang_detector, item, item_id)
        for item_id, item in zip(resolved_ids, batch)
    ]


@app.post(
    "/v1/anomalies",
    response_model=AnomalyResponse,
)
def detect_anomalies(
    payload: Union[list[AnomalyPointRequest], AnomalyPointRequest, AnomalyBatchRequest],
    request: Request,
    _: None = Depends(verify_token),
):
    anomaly_engine = request.app.state.anomaly_engine
    if isinstance(payload, AnomalyBatchRequest):
        points = payload.points
    elif isinstance(payload, AnomalyPointRequest):
        points = [payload]
    else:
        points = payload
    res = anomaly_engine.detect(points)
    if isinstance(res, AnomalyResponse):
        return res
    if hasattr(res, "model_dump"):
        return AnomalyResponse(**res.model_dump())
    if isinstance(res, dict):
        return AnomalyResponse(**res)
    return res


if __name__ == "__main__":
    import uvicorn

    os.environ.setdefault("API_TOKEN", "dev-secret-token")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)

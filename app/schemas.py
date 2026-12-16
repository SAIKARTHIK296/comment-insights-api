from datetime import date as DateType
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

TEXT_ALIAS_KEYS = ("Feedback", "feedback", "comment", "Comment", "message", "review")


def _normalize_review_input(data: Any) -> Any:
    """Map alternate review keys (e.g. 'Feedback') to the canonical 'text' field."""
    if not isinstance(data, dict):
        return data

    normalized = dict(data)
    if normalized.get("text") is None:
        for alias in TEXT_ALIAS_KEYS:
            if alias in normalized and normalized[alias] is not None:
                normalized["text"] = str(normalized[alias])
                break

    return normalized


# ---------------------------------------------------------------------------
# Themes
# ---------------------------------------------------------------------------
class ThemeRequestItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[str] = None
    text: Optional[str] = None
    language: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        return _normalize_review_input(data)


class ThemePrediction(BaseModel):
    name: str
    confidence: float
    sentiment: Literal["positive", "negative"] = "negative"
    evidence: Optional[str] = None


class ThemeResponseItem(BaseModel):
    id: str
    themes: list[ThemePrediction]
    language: str
    modelVersion: str
    omittedReason: Optional[str] = None


# ---------------------------------------------------------------------------
# Redaction (strict / staff / reveal_all)
# ---------------------------------------------------------------------------
class RedactionRequestItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[str] = None
    text: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        return _normalize_review_input(data)


class RedactionEntity(BaseModel):
    type: str
    start: int
    end: int
    replacement: Optional[str] = None
    label: Optional[str] = None
    action: Optional[Literal["redacted", "kept", "pseudonymized"]] = None
    matchedText: Optional[str] = None


RedactionSpan = RedactionEntity


class RedactionResponseItem(BaseModel):
    id: str
    originalText: Optional[str] = None
    redactedText: str
    entities: Optional[list[RedactionEntity]] = None
    redactions: Optional[list[RedactionEntity]] = None
    themes: Optional[list[ThemePrediction]] = None


# ---------------------------------------------------------------------------
# Comment Quality
# ---------------------------------------------------------------------------
class QualityRequestItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[str] = None
    text: Optional[str] = None
    language: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        return _normalize_review_input(data)


class QualityResponseItem(BaseModel):
    id: str
    isMeaningful: bool
    qualityScore: float
    reason: Optional[str] = None
    language: str


# ---------------------------------------------------------------------------
# Anomalies
# ---------------------------------------------------------------------------
class AnomalyPointRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: DateType
    departmentId: str = Field(..., min_length=1)
    metric: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        aliases = {
            "date": ("Date", "day"),
            "departmentId": ("department_id", "departmentID", "department", "Department"),
            "metric": ("Metric", "metricName", "metric_name"),
            "count": ("Count", "actualCount", "actual_count"),
        }
        for field, names in aliases.items():
            if normalized.get(field) is None:
                for name in names:
                    if normalized.get(name) is not None:
                        normalized[field] = normalized[name]
                        break
        return normalized


class AnomalyBatchRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    points: list[AnomalyPointRequest]


class ExpectedRange(BaseModel):
    low: float
    high: float


class FlaggedDay(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: DateType
    departmentId: Optional[str] = None
    metric: Optional[str] = None
    count: Optional[int] = None
    expectedRange: Optional[ExpectedRange] = None
    zScore: Optional[float] = None
    severity: Optional[str] = None
    direction: Optional[str] = None


class SkippedSeries(BaseModel):
    model_config = ConfigDict(extra="allow")

    departmentId: Optional[str] = None
    metric: Optional[str] = None
    reason: str
    pointsCount: Optional[int] = None


class AnomalyResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    flaggedDays: list[FlaggedDay] = Field(default_factory=list)
    skippedSeries: list[SkippedSeries] = Field(default_factory=list)

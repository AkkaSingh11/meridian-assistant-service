"""Enums, API request/response models, and the models LLM output is validated against."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE = re.compile(r"\s+")


def single_line(value: str) -> str:
    """Collapse to one clean line. LLM free text is untrusted output."""
    return _WHITESPACE.sub(" ", _CONTROL_CHARS.sub(" ", value)).strip()


class Intent(StrEnum):
    BALANCE_INQUIRY = "BALANCE_INQUIRY"
    DISPUTE_INITIATION = "DISPUTE_INITIATION"
    FEE_INQUIRY = "FEE_INQUIRY"
    GENERAL_FAQ = "GENERAL_FAQ"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DisputeCategory(StrEnum):
    UNAUTHORIZED_CHARGE = "UNAUTHORIZED_CHARGE"
    BILLING_ERROR = "BILLING_ERROR"
    MERCHANT_DISPUTE = "MERCHANT_DISPUTE"
    OTHER = "OTHER"


Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


# --- LLM output models -------------------------------------------------------
# extra="forbid" emits additionalProperties=false, which schema-enforced
# output modes require, and rejects stray keys from a misbehaving model.


class ChatClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    confidence_score: float = Field(ge=0.0, le=1.0)
    suggested_action: str = Field(min_length=1, max_length=300)

    @field_validator("suggested_action", mode="before")
    @classmethod
    def _clean_action(cls, value: object) -> object:
        return single_line(value) if isinstance(value, str) else value


class DisputeEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_level: RiskLevel
    dispute_category: DisputeCategory
    summary: str = Field(min_length=1, max_length=200)

    @field_validator("summary", mode="before")
    @classmethod
    def _clean_summary(cls, value: object) -> object:
        return single_line(value) if isinstance(value, str) else value


# --- Chat API ----------------------------------------------------------------


class ChatRequest(BaseModel):
    customer_id: Identifier
    session_id: Identifier
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    confidence_score: float
    suggested_action: str
    fallback: bool = Field(
        description="True when the LLM result was unusable and the safe default was returned."
    )


# --- Dispute API -------------------------------------------------------------


class DisputeRequest(BaseModel):
    customer_id: Identifier
    transaction_id: Identifier
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    dispute_reason: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class DisputeJob(BaseModel):
    job_id: str
    status: JobStatus
    customer_id: str
    transaction_id: str
    amount: Decimal
    dispute_reason: str
    attempts: int
    last_error: str | None
    enrichment: DisputeEnrichment | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class StatsResponse(BaseModel):
    queue_depth: int = Field(description="Jobs waiting for a worker.")
    workers: int
    total_jobs: int
    jobs_by_status: dict[JobStatus, int]
    average_processing_seconds: float | None = Field(
        description="Mean of finished_at - started_at over DONE jobs; null if none."
    )

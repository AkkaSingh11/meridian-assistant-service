"""One enrichment attempt for one dispute. The worker owns retries."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.structured import call_structured
from app.prompts import ENRICH_SYSTEM, ENRICH_TOOL, enrich_user
from app.schemas import DisputeEnrichment, DisputeJob


async def enrich_once(
    provider: LLMProvider,
    settings: Settings,
    job: DisputeJob,
    *,
    attempt: int,
    correction: str | None,
) -> DisputeEnrichment:
    return await call_structured(
        provider,
        system=ENRICH_SYSTEM,
        user=enrich_user(job.amount, job.dispute_reason),
        tool=ENRICH_TOOL,
        output_model=DisputeEnrichment,
        timeout_seconds=settings.enrich_call_timeout_seconds,
        correction=correction,
        attempt=attempt,
    )

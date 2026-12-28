"""Chat triage policy: one call, one corrective retry, then a safe fallback."""

from __future__ import annotations

import asyncio
import logging

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.structured import StructuredOutputError, call_structured
from app.prompts import CLASSIFY_TOOL, TRIAGE_SYSTEM, triage_user
from app.schemas import ChatClassification, ChatRequest, ChatResponse, Intent

logger = logging.getLogger("app.triage")

FALLBACK_ACTION = "Answer from the general FAQ knowledge base or offer a human agent."


async def _classify(
    provider: LLMProvider, settings: Settings, message: str
) -> ChatClassification:
    async def attempt(number: int, correction: str | None) -> ChatClassification:
        return await call_structured(
            provider,
            system=TRIAGE_SYSTEM,
            user=triage_user(message),
            tool=CLASSIFY_TOOL,
            output_model=ChatClassification,
            timeout_seconds=settings.chat_call_timeout_seconds,
            correction=correction,
            attempt=number,
        )

    try:
        return await attempt(1, None)
    except StructuredOutputError as exc:
        # Only a malformed reply earns the retry. A timeout or provider error
        # goes straight to the fallback so the customer is not kept waiting.
        return await attempt(2, exc.errors)


async def triage(
    provider: LLMProvider, settings: Settings, request: ChatRequest
) -> ChatResponse:
    """Never raises for an LLM problem: any failure yields the fallback."""
    try:
        async with asyncio.timeout(settings.chat_deadline_seconds):
            result = await _classify(provider, settings, request.message)
    except Exception as exc:  # noqa: BLE001 - the endpoint must not 500 on LLM faults
        logger.warning("triage fallback: %s", type(exc).__name__)
        return ChatResponse(
            session_id=request.session_id,
            intent=Intent.GENERAL_FAQ,
            confidence_score=0.0,
            suggested_action=FALLBACK_ACTION,
            fallback=True,
        )
    return ChatResponse(
        session_id=request.session_id,
        intent=result.intent,
        confidence_score=result.confidence_score,
        suggested_action=result.suggested_action,
        fallback=False,
    )

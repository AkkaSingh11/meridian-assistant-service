from __future__ import annotations

from fastapi import APIRouter

from app.deps import ProviderDep, SettingsDep
from app.schemas import ChatRequest, ChatResponse
from app.services.triage import triage

router = APIRouter(prefix="/assistant", tags=["assistant"])


@router.post("/chat", response_model=ChatResponse, summary="Classify a customer message")
async def chat(request: ChatRequest, provider: ProviderDep, settings: SettingsDep) -> ChatResponse:
    """Returns a classification. If the LLM output is unusable, returns the
    GENERAL_FAQ fallback with `fallback: true`; this endpoint does not fail on LLM faults."""
    return await triage(provider, settings, request)

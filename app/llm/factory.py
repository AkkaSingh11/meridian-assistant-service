"""Select the provider from settings. Unset means the keyless mock."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.mock import MockLLMProvider
from app.llm.real import RealLLMProvider

_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
}


def build_provider(settings: Settings) -> LLMProvider:
    kind = settings.llm_provider
    if kind == "mock":
        return MockLLMProvider(
            failure_rate=settings.mock_failure_rate,
            seed=settings.mock_seed,
            latency_seconds=settings.mock_latency_seconds,
        )
    if kind not in _DEFAULT_BASE_URLS:
        raise ValueError(
            f"LLM_PROVIDER={kind!r} is not supported; use mock, openai or ollama"
        )
    if not settings.llm_model:
        raise ValueError(f"LLM_MODEL must be set when LLM_PROVIDER={kind}")
    if kind == "openai" and not settings.llm_api_key:
        raise ValueError("LLM_API_KEY must be set when LLM_PROVIDER=openai")
    return RealLLMProvider(
        name=kind,
        base_url=settings.llm_base_url or _DEFAULT_BASE_URLS[kind],
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        # The service layer applies the tighter per-task timeouts.
        timeout_seconds=max(
            settings.chat_call_timeout_seconds, settings.enrich_call_timeout_seconds
        ),
    )

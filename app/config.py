"""Environment-driven settings. Every value has a keyless default."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    # LLM provider selection
    llm_provider: str = "mock"  # mock | openai | ollama
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None

    # Chat triage: one call may take chat_call_timeout; both calls together
    # (first try plus corrective retry) may take chat_deadline.
    chat_call_timeout_seconds: float = 5.0
    chat_deadline_seconds: float = 8.0

    # Dispute enrichment
    enrich_call_timeout_seconds: float = 10.0
    worker_count: int = 4
    max_attempts: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    # Mock provider behaviour
    mock_failure_rate: float = 0.2
    mock_seed: int | None = None
    mock_latency_seconds: float = 0.1

    # Storage and server
    db_path: str = "meridian.db"
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        seed = os.environ.get("MOCK_SEED")
        return cls(
            llm_provider=os.environ.get("LLM_PROVIDER", "mock").lower(),
            llm_base_url=os.environ.get("LLM_BASE_URL"),
            llm_api_key=os.environ.get("LLM_API_KEY"),
            llm_model=os.environ.get("LLM_MODEL"),
            chat_call_timeout_seconds=_float("CHAT_CALL_TIMEOUT_SECONDS", 5.0),
            chat_deadline_seconds=_float("CHAT_DEADLINE_SECONDS", 8.0),
            enrich_call_timeout_seconds=_float("ENRICH_CALL_TIMEOUT_SECONDS", 10.0),
            worker_count=_int("WORKER_COUNT", 4),
            max_attempts=_int("MAX_ATTEMPTS", 3),
            backoff_base_seconds=_float("BACKOFF_BASE_SECONDS", 0.5),
            backoff_max_seconds=_float("BACKOFF_MAX_SECONDS", 8.0),
            mock_failure_rate=_float("MOCK_FAILURE_RATE", 0.2),
            mock_seed=int(seed) if seed is not None else None,
            mock_latency_seconds=_float("MOCK_LATENCY_SECONDS", 0.1),
            db_path=os.environ.get("DB_PATH", "meridian.db"),
            host=os.environ.get("HOST", "0.0.0.0"),
            port=_int("PORT", 8000),
        )

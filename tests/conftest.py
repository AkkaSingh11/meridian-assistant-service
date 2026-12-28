"""Shared fixtures. Everything runs against MockLLMProvider: no keys, no network."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.mock import MockLLMProvider
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Fast, deterministic settings: no random failures, near-zero backoff."""
    return Settings(
        db_path=str(tmp_path / "test.db"),
        mock_failure_rate=0.0,
        mock_latency_seconds=0.0,
        backoff_base_seconds=0.001,
        backoff_max_seconds=0.002,
        chat_call_timeout_seconds=0.2,
        chat_deadline_seconds=0.5,
        enrich_call_timeout_seconds=0.2,
    )


@pytest.fixture
def provider() -> MockLLMProvider:
    return MockLLMProvider()


@asynccontextmanager
async def running_app(
    settings: Settings, provider: LLMProvider
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """Start the app (workers included) and a client on the current event loop."""
    app = create_app(settings, provider)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield app, client


@pytest_asyncio.fixture
async def app_client(settings, provider) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    async with running_app(settings, provider) as pair:
        yield pair


@pytest.fixture
def app(app_client) -> FastAPI:
    return app_client[0]


@pytest.fixture
def client(app_client) -> httpx.AsyncClient:
    return app_client[1]


def dispute_payload(transaction_id: str = "txn-1", **overrides) -> dict:
    payload = {
        "customer_id": "cust-1",
        "transaction_id": transaction_id,
        "amount": "250.00",
        "dispute_reason": "I was charged twice for the same order",
    }
    payload.update(overrides)
    return payload

"""Application factory. Shared objects live for the app's lifespan."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.factory import build_provider
from app.routers import chat, disputes, stats
from app.storage import DisputeRepository
from app.worker import DisputeWorkerPool


def create_app(
    settings: Settings | None = None, provider: LLMProvider | None = None
) -> FastAPI:
    """Pass `settings` or `provider` to override the environment (tests do)."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        llm = provider or build_provider(settings)
        repo = DisputeRepository(settings.db_path)
        pool = DisputeWorkerPool(repo, llm, settings)
        app.state.settings = settings
        app.state.provider = llm
        app.state.repo = repo
        app.state.pool = pool
        pool.start()
        try:
            yield
        finally:
            await pool.stop()
            repo.close()
            close = getattr(llm, "aclose", None)
            if close is not None:
                await close()

    app = FastAPI(
        title="Meridian Bank Assistant Service",
        description="Chat triage and asynchronous dispute enrichment.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(chat.router)
    app.include_router(disputes.router)
    app.include_router(stats.router)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()

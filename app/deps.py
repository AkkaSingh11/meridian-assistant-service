"""FastAPI dependencies. Shared objects are created in the lifespan and kept on app.state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings
from app.llm.base import LLMProvider
from app.storage import DisputeRepository
from app.worker import DisputeWorkerPool


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_provider(request: Request) -> LLMProvider:
    return request.app.state.provider


def get_repo(request: Request) -> DisputeRepository:
    return request.app.state.repo


def get_pool(request: Request) -> DisputeWorkerPool:
    return request.app.state.pool


SettingsDep = Annotated[Settings, Depends(get_settings)]
ProviderDep = Annotated[LLMProvider, Depends(get_provider)]
RepoDep = Annotated[DisputeRepository, Depends(get_repo)]
PoolDep = Annotated[DisputeWorkerPool, Depends(get_pool)]

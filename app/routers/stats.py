from __future__ import annotations

from fastapi import APIRouter

from app.deps import PoolDep, RepoDep
from app.schemas import StatsResponse

router = APIRouter(tags=["observability"])


@router.get("/stats", response_model=StatsResponse, summary="Queue and job statistics")
async def stats(repo: RepoDep, pool: PoolDep) -> StatsResponse:
    counts = repo.counts_by_status()
    return StatsResponse(
        queue_depth=pool.depth,
        workers=pool.worker_count,
        total_jobs=sum(counts.values()),
        jobs_by_status=counts,
        average_processing_seconds=repo.average_processing_seconds(),
    )


@router.get("/health", summary="Liveness check")
async def health() -> dict[str, str]:
    return {"status": "ok"}

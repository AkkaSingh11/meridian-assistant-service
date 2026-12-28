from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from app.deps import PoolDep, RepoDep
from app.schemas import DisputeJob, DisputeRequest, JobStatus

router = APIRouter(prefix="/disputes", tags=["disputes"])


@router.post(
    "",
    response_model=DisputeJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a dispute for asynchronous enrichment",
    responses={200: {"description": "This transaction_id was already submitted; existing job returned."}},
)
async def submit_dispute(
    request: DisputeRequest, response: Response, repo: RepoDep, pool: PoolDep
) -> DisputeJob:
    job, created = repo.create_or_get(request)
    if created:
        pool.enqueue(job.job_id)
    else:
        response.status_code = status.HTTP_200_OK
    return job


@router.get("", response_model=list[DisputeJob], summary="List dispute jobs")
async def list_disputes(
    repo: RepoDep,
    status_filter: Annotated[JobStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DisputeJob]:
    return repo.list(status_filter, limit, offset)


@router.get("/{job_id}", response_model=DisputeJob, summary="Get one dispute job")
async def get_dispute(job_id: str, repo: RepoDep) -> DisputeJob:
    job = repo.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "dispute job not found")
    return job


@router.post(
    "/{job_id}/retry",
    response_model=DisputeJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-queue a FAILED dispute job",
    responses={404: {"description": "Unknown job."}, 409: {"description": "Job is not FAILED."}},
)
async def retry_dispute(job_id: str, repo: RepoDep, pool: PoolDep) -> DisputeJob:
    if not repo.requeue_failed(job_id):
        job = repo.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "dispute job not found")
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"only FAILED jobs can be retried; this job is {job.status}",
        )
    pool.enqueue(job_id)
    job = repo.get(job_id)
    assert job is not None
    return job

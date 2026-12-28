"""In-process worker pool for dispute enrichment.

The queue carries job ids only. A worker claims the job in the database before
touching it, so a duplicate id in the queue is harmless.
"""

from __future__ import annotations

import asyncio
import logging
import random

from app.config import Settings
from app.llm.base import LLMError, LLMPermanentError, LLMProvider
from app.llm.structured import StructuredOutputError
from app.services.enrichment import enrich_once
from app.storage import DisputeRepository

logger = logging.getLogger("app.worker")


class DisputeWorkerPool:
    def __init__(
        self, repo: DisputeRepository, provider: LLMProvider, settings: Settings
    ) -> None:
        self._repo = repo
        self._provider = provider
        self._settings = settings
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._tasks: list[asyncio.Task[None]] = []

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    @property
    def worker_count(self) -> int:
        return len(self._tasks)

    def enqueue(self, job_id: str) -> None:
        self._queue.put_nowait(job_id)

    async def join(self) -> None:
        """Wait until every queued job has been processed. Used by tests."""
        await self._queue.join()

    def start(self) -> None:
        recovered = self._repo.recover_unfinished()
        for job_id in recovered:
            self.enqueue(job_id)
        if recovered:
            logger.info("recovered %d unfinished job(s) from the database", len(recovered))
        self._tasks = [
            asyncio.create_task(self._run(), name=f"dispute-worker-{index}")
            for index in range(self._settings.worker_count)
        ]

    async def stop(self) -> None:
        """Cancel workers. A job interrupted here stays RUNNING and is recovered at next start."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._process(job_id)
            except Exception as exc:  # noqa: BLE001 - a worker must outlive any job
                logger.exception("job %s crashed", job_id)
                self._repo.mark_failed(job_id, f"internal error: {type(exc).__name__}")
            finally:
                self._queue.task_done()

    def _backoff_seconds(self, attempt: int) -> float:
        ceiling = min(
            self._settings.backoff_max_seconds,
            self._settings.backoff_base_seconds * 2 ** (attempt - 1),
        )
        return random.uniform(ceiling / 2, ceiling)  # jitter avoids synchronised retries

    async def _process(self, job_id: str) -> None:
        if not self._repo.claim(job_id):
            return  # not QUEUED any more: another worker has it, or it is finished
        job = self._repo.get(job_id)
        assert job is not None

        max_attempts = self._settings.max_attempts
        correction: str | None = None
        error = "no attempts made"

        for attempt in range(1, max_attempts + 1):
            self._repo.record_attempt(job_id, attempt)
            try:
                enrichment = await enrich_once(
                    self._provider, self._settings, job, attempt=attempt, correction=correction
                )
            except StructuredOutputError as exc:
                # Retry, and tell the model what was wrong with its reply.
                correction = exc.errors
                error = "invalid LLM output: " + exc.errors.replace("\n", "; ")
            except LLMPermanentError as exc:
                self._repo.mark_failed(job_id, f"permanent error: {exc}")
                return
            except LLMError as exc:
                correction = None
                error = f"{type(exc).__name__}: {exc}"
            else:
                self._repo.mark_done(job_id, enrichment)
                return

            self._repo.record_error(job_id, error)
            if attempt < max_attempts:
                await asyncio.sleep(self._backoff_seconds(attempt))

        self._repo.mark_failed(job_id, f"gave up after {max_attempts} attempts; last: {error}")

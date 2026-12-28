"""Worker pool: retries, failure, manual retry, concurrency, recovery."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from app.llm.base import LLMPermanentError, LLMTimeoutError, LLMTransientError
from app.llm.mock import MockLLMProvider
from app.prompts import ENRICH_TOOL
from app.schemas import DisputeRequest
from app.storage import DisputeRepository
from tests.conftest import dispute_payload, running_app

TOOL = ENRICH_TOOL.name

VALID = {
    "risk_level": "LOW",
    "dispute_category": "OTHER",
    "summary": "Customer disputes a charge.",
}


async def submit_and_wait(app, client, transaction_id: str = "txn-1") -> dict:
    job_id = (await client.post("/disputes", json=dispute_payload(transaction_id))).json()["job_id"]
    await app.state.pool.join()
    return (await client.get(f"/disputes/{job_id}")).json()


async def test_transient_failures_are_retried_until_success(app, client, provider):
    provider.script(TOOL, LLMTransientError("503"), LLMTimeoutError("slow"), VALID)

    job = await submit_and_wait(app, client)

    assert job["status"] == "DONE"
    assert job["attempts"] == 3
    assert job["last_error"] is None
    assert job["enrichment"] == VALID
    assert len(provider.calls_for(TOOL)) == 3


async def test_job_fails_after_three_attempts(app, client, provider):
    provider.script(TOOL, *[LLMTransientError("503")] * 3, VALID)

    job = await submit_and_wait(app, client)

    assert job["status"] == "FAILED"
    assert job["attempts"] == 3
    assert job["enrichment"] is None
    assert "gave up after 3 attempts" in job["last_error"]
    assert job["finished_at"] is not None
    assert len(provider.calls_for(TOOL)) == 3  # the fourth scripted reply is never requested

    failed = (await client.get("/disputes", params={"status": "FAILED"})).json()
    assert [j["job_id"] for j in failed] == [job["job_id"]]


async def test_malformed_output_counts_as_an_attempt_and_gets_a_corrective_prompt(
    app, client, provider
):
    provider.script(TOOL, {"risk_level": "EXTREME", "dispute_category": "OTHER"}, VALID)

    job = await submit_and_wait(app, client)

    assert job["status"] == "DONE"
    assert job["attempts"] == 2
    calls = provider.calls_for(TOOL)
    assert "rejected by validation" not in calls[0].user
    assert "rejected by validation" in calls[1].user
    assert "risk_level" in calls[1].user


async def test_malformed_output_every_time_fails_the_job(app, client, provider):
    provider.script(TOOL, "garbage", "garbage", "garbage")

    job = await submit_and_wait(app, client)

    assert job["status"] == "FAILED"
    assert job["attempts"] == 3
    assert "invalid LLM output" in job["last_error"]


async def test_permanent_error_fails_immediately_without_retry(app, client, provider):
    provider.script(TOOL, LLMPermanentError("HTTP 401"))

    job = await submit_and_wait(app, client)

    assert job["status"] == "FAILED"
    assert job["attempts"] == 1
    assert "permanent error" in job["last_error"]
    assert len(provider.calls_for(TOOL)) == 1


async def test_unexpected_exception_fails_the_job_but_not_the_worker(app, client, provider):
    provider.script(TOOL, RuntimeError("bug"))

    crashed = await submit_and_wait(app, client, "txn-crash")
    healthy = await submit_and_wait(app, client, "txn-after")

    assert crashed["status"] == "FAILED"
    assert "internal error" in crashed["last_error"]
    assert healthy["status"] == "DONE"
    assert app.state.pool.worker_count == 4


async def test_slow_call_times_out_and_is_retried(app, client, provider, settings):
    provider.latency_seconds = settings.enrich_call_timeout_seconds * 3

    job_id = (await client.post("/disputes", json=dispute_payload())).json()["job_id"]
    await asyncio.sleep(settings.enrich_call_timeout_seconds * 1.5)  # first attempt times out
    provider.latency_seconds = 0.0
    await app.state.pool.join()
    job = (await client.get(f"/disputes/{job_id}")).json()

    assert job["status"] == "DONE"
    assert job["attempts"] >= 2


async def test_manual_retry_requeues_a_failed_job(app, client, provider):
    provider.script(TOOL, *[LLMTransientError("503")] * 3)
    failed = await submit_and_wait(app, client)
    assert failed["status"] == "FAILED"

    response = await client.post(f"/disputes/{failed['job_id']}/retry")

    assert response.status_code == 202
    assert response.json()["status"] == "QUEUED"
    assert response.json()["attempts"] == 0
    assert response.json()["last_error"] is None

    await app.state.pool.join()
    job = (await client.get(f"/disputes/{failed['job_id']}")).json()
    assert job["status"] == "DONE"
    assert job["attempts"] == 1
    assert job["enrichment"] is not None


async def test_retry_is_rejected_unless_failed(app, client):
    done = await submit_and_wait(app, client)
    assert done["status"] == "DONE"

    response = await client.post(f"/disputes/{done['job_id']}/retry")

    assert response.status_code == 409
    assert "DONE" in response.json()["detail"]


async def test_simultaneous_retries_requeue_once(app, client, provider):
    provider.script(TOOL, *[LLMTransientError("503")] * 3)
    failed = await submit_and_wait(app, client)
    url = f"/disputes/{failed['job_id']}/retry"

    first, second = await asyncio.gather(client.post(url), client.post(url))
    await app.state.pool.join()

    assert sorted([first.status_code, second.status_code]) == [202, 409]
    assert len(provider.calls_for(TOOL)) == 3 + 1  # three failures, one successful rerun


async def test_duplicate_queue_entries_are_processed_once(app, client, provider):
    job_id = (await client.post("/disputes", json=dispute_payload())).json()["job_id"]
    app.state.pool.enqueue(job_id)
    app.state.pool.enqueue(job_id)
    await app.state.pool.join()

    assert len(provider.calls_for(TOOL)) == 1
    assert (await client.get(f"/disputes/{job_id}")).json()["status"] == "DONE"


async def test_many_jobs_complete_concurrently(settings):
    provider = MockLLMProvider(latency_seconds=0.05)
    job_count = 40

    async with running_app(settings, provider) as (app, client):
        loop = asyncio.get_running_loop()
        started = loop.time()
        await asyncio.gather(
            *(client.post("/disputes", json=dispute_payload(f"txn-{i}")) for i in range(job_count))
        )
        await app.state.pool.join()
        elapsed = loop.time() - started
        done = (await client.get("/disputes", params={"status": "DONE", "limit": 200})).json()

    assert len(done) == job_count
    assert all(job["attempts"] == 1 for job in done)
    # 40 jobs x 50 ms is 2 s in series; four workers should need about 0.5 s.
    assert elapsed < 1.5


async def test_seeded_twenty_percent_failure_rate_leaves_no_job_stuck(settings):
    provider = MockLLMProvider(failure_rate=0.2, seed=7)
    job_count = 100

    async with running_app(settings, provider) as (app, client):
        for i in range(job_count):
            await client.post("/disputes", json=dispute_payload(f"txn-{i}"))
        await app.state.pool.join()
        stats = (await client.get("/stats")).json()
        jobs = (await client.get("/disputes", params={"limit": 200})).json()

    counts = stats["jobs_by_status"]
    assert counts["QUEUED"] == 0 and counts["RUNNING"] == 0
    assert counts["DONE"] + counts["FAILED"] == job_count
    assert counts["DONE"] >= 90  # P(three failures in a row) is 0.8%
    assert any(job["attempts"] > 1 for job in jobs)  # retries did happen
    assert all(job["attempts"] == 3 for job in jobs if job["status"] == "FAILED")


async def test_interrupted_jobs_are_recovered_on_startup(settings, provider):
    # Simulate a crash: one job left RUNNING and one left QUEUED in the database.
    repo = DisputeRepository(settings.db_path)
    running, _ = repo.create_or_get(DisputeRequest(**dispute_payload("txn-running")))
    queued, _ = repo.create_or_get(DisputeRequest(**dispute_payload("txn-queued")))
    assert repo.claim(running.job_id)
    repo.close()

    async with running_app(settings, provider) as (app, client):
        await app.state.pool.join()
        recovered = [
            (await client.get(f"/disputes/{job_id}")).json()
            for job_id in (running.job_id, queued.job_id)
        ]

    assert [job["status"] for job in recovered] == ["DONE", "DONE"]


async def test_shutdown_mid_job_leaves_it_recoverable(settings):
    slow = MockLLMProvider(latency_seconds=0.1)
    async with running_app(replace(settings, enrich_call_timeout_seconds=5), slow) as (_, client):
        job_id = (await client.post("/disputes", json=dispute_payload())).json()["job_id"]
        await asyncio.sleep(0.02)  # a worker has claimed it; the LLM call is in flight
        assert (await client.get(f"/disputes/{job_id}")).json()["status"] == "RUNNING"

    async with running_app(settings, MockLLMProvider()) as (app, client):
        await app.state.pool.join()
        assert (await client.get(f"/disputes/{job_id}")).json()["status"] == "DONE"

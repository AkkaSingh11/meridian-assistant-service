"""GET /stats and GET /health."""

from __future__ import annotations

import asyncio

from app.llm.base import LLMTransientError
from app.llm.mock import MockLLMProvider
from app.prompts import ENRICH_TOOL
from tests.conftest import dispute_payload, running_app


async def test_stats_on_an_empty_service(client):
    response = await client.get("/stats")

    assert response.status_code == 200
    assert response.json() == {
        "queue_depth": 0,
        "workers": 4,
        "total_jobs": 0,
        "jobs_by_status": {"QUEUED": 0, "RUNNING": 0, "DONE": 0, "FAILED": 0},
        "average_processing_seconds": None,
    }


async def test_stats_after_jobs_finish(app, client, provider):
    provider.script(ENRICH_TOOL.name, *[LLMTransientError("503")] * 3)
    await client.post("/disputes", json=dispute_payload("txn-fail"))
    await app.state.pool.join()
    for index in range(3):
        await client.post("/disputes", json=dispute_payload(f"txn-{index}"))
    await app.state.pool.join()

    stats = (await client.get("/stats")).json()

    assert stats["queue_depth"] == 0
    assert stats["total_jobs"] == 4
    assert stats["jobs_by_status"] == {"QUEUED": 0, "RUNNING": 0, "DONE": 3, "FAILED": 1}
    assert stats["average_processing_seconds"] is not None
    assert stats["average_processing_seconds"] >= 0


async def test_stats_show_backlog_while_workers_are_busy(settings):
    provider = MockLLMProvider(latency_seconds=0.1)
    async with running_app(settings, provider) as (app, client):
        for index in range(10):
            await client.post("/disputes", json=dispute_payload(f"txn-{index}"))
        await asyncio.sleep(0.02)

        busy = (await client.get("/stats")).json()
        await app.state.pool.join()
        idle = (await client.get("/stats")).json()

    assert busy["jobs_by_status"]["RUNNING"] == 4  # one per worker
    assert busy["jobs_by_status"]["QUEUED"] == 6
    assert busy["queue_depth"] == 6
    assert idle["queue_depth"] == 0
    assert idle["jobs_by_status"]["DONE"] == 10
    assert 0.09 <= idle["average_processing_seconds"] < 0.5


async def test_health(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

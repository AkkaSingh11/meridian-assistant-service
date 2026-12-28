"""Dispute endpoints: submission, idempotency, lifecycle reads, validation."""

from __future__ import annotations

import asyncio

import pytest

from app.prompts import ENRICH_TOOL
from tests.conftest import dispute_payload

TOOL = ENRICH_TOOL.name


async def test_submit_returns_202_with_queued_job(client):
    response = await client.post("/disputes", json=dispute_payload())

    assert response.status_code == 202
    job = response.json()
    assert job["job_id"]
    assert job["status"] == "QUEUED"
    assert job["attempts"] == 0
    assert job["enrichment"] is None
    assert job["transaction_id"] == "txn-1"


async def test_job_reaches_done_with_enrichment(app, client):
    job_id = (await client.post("/disputes", json=dispute_payload())).json()["job_id"]
    await app.state.pool.join()

    response = await client.get(f"/disputes/{job_id}")

    assert response.status_code == 200
    job = response.json()
    assert job["status"] == "DONE"
    assert job["attempts"] == 1
    assert job["last_error"] is None
    assert job["enrichment"] == {
        "risk_level": "MEDIUM",
        "dispute_category": "BILLING_ERROR",
        "summary": job["enrichment"]["summary"],
    }
    assert "\n" not in job["enrichment"]["summary"]
    assert job["created_at"] <= job["started_at"] <= job["finished_at"]


async def test_unauthorized_charge_is_high_risk(app, client):
    payload = dispute_payload(amount="12.50", dispute_reason="Unauthorized charge, card was stolen")
    job_id = (await client.post("/disputes", json=payload)).json()["job_id"]
    await app.state.pool.join()

    enrichment = (await client.get(f"/disputes/{job_id}")).json()["enrichment"]

    assert enrichment["risk_level"] == "HIGH"
    assert enrichment["dispute_category"] == "UNAUTHORIZED_CHARGE"


async def test_resubmitting_same_transaction_returns_existing_job(app, client, provider):
    first = await client.post("/disputes", json=dispute_payload())
    second = await client.post(
        "/disputes", json=dispute_payload(amount="999.00", dispute_reason="different text")
    )
    await app.state.pool.join()

    assert first.status_code == 202
    assert second.status_code == 200
    assert second.json()["job_id"] == first.json()["job_id"]
    assert second.json()["amount"] == "250.00"  # original record, not overwritten
    assert len(provider.calls_for(TOOL)) == 1  # enriched once
    assert len((await client.get("/disputes")).json()) == 1


async def test_resubmitting_after_completion_does_not_reprocess(app, client, provider):
    first = await client.post("/disputes", json=dispute_payload())
    await app.state.pool.join()

    second = await client.post("/disputes", json=dispute_payload())
    await app.state.pool.join()

    assert second.status_code == 200
    assert second.json()["job_id"] == first.json()["job_id"]
    assert second.json()["status"] == "DONE"
    assert len(provider.calls_for(TOOL)) == 1


async def test_concurrent_duplicate_submissions_create_one_job(app, client, provider):
    responses = await asyncio.gather(
        *(client.post("/disputes", json=dispute_payload()) for _ in range(20))
    )
    await app.state.pool.join()

    assert sorted(r.status_code for r in responses) == [200] * 19 + [202]
    assert len({r.json()["job_id"] for r in responses}) == 1
    assert len(provider.calls_for(TOOL)) == 1


async def test_list_filters_by_status(app, client, provider):
    from app.llm.base import LLMTransientError

    provider.script(TOOL, *[LLMTransientError("down")] * 3)  # first job fails 3 times
    failed_id = (await client.post("/disputes", json=dispute_payload("txn-fail"))).json()["job_id"]
    await app.state.pool.join()
    done_id = (await client.post("/disputes", json=dispute_payload("txn-ok"))).json()["job_id"]
    await app.state.pool.join()

    failed = (await client.get("/disputes", params={"status": "FAILED"})).json()
    done = (await client.get("/disputes", params={"status": "DONE"})).json()
    everything = (await client.get("/disputes")).json()

    assert [job["job_id"] for job in failed] == [failed_id]
    assert [job["job_id"] for job in done] == [done_id]
    assert len(everything) == 2


async def test_list_paginates(app, client):
    for index in range(5):
        await client.post("/disputes", json=dispute_payload(f"txn-{index}"))
    await app.state.pool.join()

    page = (await client.get("/disputes", params={"limit": 2, "offset": 2})).json()

    assert [job["transaction_id"] for job in page] == ["txn-2", "txn-3"]


async def test_unknown_job_is_404(client):
    assert (await client.get("/disputes/does-not-exist")).status_code == 404
    assert (await client.post("/disputes/does-not-exist/retry")).status_code == 404


async def test_invalid_status_filter_is_422(client):
    assert (await client.get("/disputes", params={"status": "BOGUS"})).status_code == 422


@pytest.mark.parametrize(
    "overrides",
    [
        {"amount": "0"},
        {"amount": "-5.00"},
        {"amount": "10.999"},
        {"amount": "abc"},
        {"transaction_id": ""},
        {"customer_id": "   "},
        {"dispute_reason": ""},
        {"dispute_reason": "x" * 1001},
    ],
)
async def test_invalid_submission_is_422_and_creates_nothing(client, overrides):
    response = await client.post("/disputes", json=dispute_payload(**overrides))

    assert response.status_code == 422
    assert (await client.get("/disputes")).json() == []


async def test_missing_field_is_422(client):
    payload = dispute_payload()
    del payload["amount"]

    assert (await client.post("/disputes", json=payload)).status_code == 422

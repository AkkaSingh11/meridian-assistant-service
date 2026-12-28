# Meridian Bank Assistant Service

A FastAPI microservice that powers a digital customer assistant for a retail bank. It does three things:

- **Chat triage:** classifies a customer message into an intent with an LLM, and falls back safely if the LLM output is unusable.
- **Dispute pipeline:** accepts a transaction dispute, returns at once, and enriches it in a background worker pool with retries.
- **Observability:** exposes job state and queue statistics.

It runs with no API keys and no network. The default LLM provider is a deterministic mock.

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app                 # serves on http://localhost:8000
```

Or with Docker:

```bash
docker compose up
```

Interactive API docs are at `http://localhost:8000/docs`.

Run the tests (keyless, about 3 seconds):

```bash
pytest
```

### Try it

```bash
# Classify a message
curl -X POST localhost:8000/assistant/chat -H 'content-type: application/json' \
  -d '{"customer_id":"c1","session_id":"s1","message":"Why was I charged an overdraft fee?"}'

# Submit a dispute (202), then read it back
curl -X POST localhost:8000/disputes -H 'content-type: application/json' \
  -d '{"customer_id":"c1","transaction_id":"t1","amount":"1500.00","dispute_reason":"I did not make this purchase"}'
curl localhost:8000/disputes/<job_id>

curl 'localhost:8000/disputes?status=FAILED'
curl -X POST localhost:8000/disputes/<job_id>/retry
curl localhost:8000/stats
```

## API

| Endpoint | Behaviour |
|---|---|
| `POST /assistant/chat` | Returns `intent`, `confidence_score`, `suggested_action`, plus `fallback` and the echoed `session_id`. Always `200` for a valid request. |
| `POST /disputes` | `202` with the new job (`status=QUEUED`). `200` with the existing job if the `transaction_id` was already submitted. |
| `GET /disputes` | Lists jobs. Optional `status`, `limit` (default 50, max 200), `offset`. |
| `GET /disputes/{id}` | Full job: status, attempts, timestamps, last error, enrichment. `404` if unknown. |
| `POST /disputes/{id}/retry` | Re-queues a `FAILED` job with a fresh attempt budget (`202`). `409` if the job is not `FAILED`, `404` if unknown. |
| `GET /stats` | Queue depth, worker count, job counts by status, average processing time. |
| `GET /health` | Liveness check. |

Invalid request bodies return `422`.

## Architecture

```
                 ┌──────────────────────── FastAPI ────────────────────────┐
 POST /assistant/chat ──► triage service ──► call_structured ──► LLMProvider
                          (1 retry, deadline,   (1 call, timeout,   ├─ MockLLMProvider
                           fallback)             Pydantic check)    └─ RealLLMProvider
                                                      ▲
 POST /disputes ──► repository ──► asyncio.Queue ──► worker pool (N tasks)
                    (SQLite,        (job ids only)   (claim, up to 3 attempts,
                     UNIQUE txn id)                   backoff, DONE or FAILED)
                         ▲                                  │
 GET /disputes, /stats ──┴──────────── reads/writes ────────┘
```

| Path | Role |
|---|---|
| [app/llm/base.py](app/llm/base.py) | `LLMProvider` interface, `ToolSpec`, `ToolCall`, error types |
| [app/llm/mock.py](app/llm/mock.py) | Keyword-rule mock with a seedable failure rate and a scripted mode |
| [app/llm/real.py](app/llm/real.py) | OpenAI-compatible client (OpenAI and Ollama) |
| [app/llm/structured.py](app/llm/structured.py) | One call under a timeout, validated with Pydantic, logged |
| [app/prompts.py](app/prompts.py) | Versioned prompts and tool specs |
| [app/services/triage.py](app/services/triage.py) | Chat policy: corrective retry, deadline, fallback |
| [app/worker.py](app/worker.py) | Queue, worker pool, backoff, startup recovery |
| [app/storage.py](app/storage.py) | SQLite repository with atomic status transitions |
| [app/routers/](app/routers/) | HTTP routes |
| [tests/](tests/) | 81 tests, all against the mock or a fake HTTP transport |

## Configuration

All settings are environment variables with keyless defaults.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`, `openai`, or `ollama` |
| `LLM_MODEL` | none | Required for `openai` and `ollama` |
| `LLM_API_KEY` | none | Required for `openai` |
| `LLM_BASE_URL` | per provider | Override for any OpenAI-compatible endpoint |
| `CHAT_CALL_TIMEOUT_SECONDS` | `5` | Timeout for one triage call |
| `CHAT_DEADLINE_SECONDS` | `8` | Total time for triage, including the retry |
| `ENRICH_CALL_TIMEOUT_SECONDS` | `10` | Timeout for one enrichment call |
| `WORKER_COUNT` | `4` | Background workers |
| `MAX_ATTEMPTS` | `3` | Enrichment attempts per job |
| `BACKOFF_BASE_SECONDS` / `BACKOFF_MAX_SECONDS` | `0.5` / `8` | Exponential backoff bounds |
| `MOCK_FAILURE_RATE` | `0.2` | Share of mock enrichment calls that fail |
| `MOCK_SEED` | none | Makes the mock's failures reproducible |
| `MOCK_LATENCY_SECONDS` | `0.1` | Simulated mock latency |
| `DB_PATH` | `meridian.db` | SQLite file |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Bind address |

### Using a real model

```bash
# Ollama (local, no key)
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:7b CHAT_CALL_TIMEOUT_SECONDS=60 CHAT_DEADLINE_SECONDS=120 python -m app

# OpenAI
LLM_PROVIDER=openai LLM_MODEL=<model> LLM_API_KEY=<key> python -m app
```

The Ollama path was exercised manually with `qwen2.5:7b`. The OpenAI path shares the same code but was not run against the live API; it is covered by tests that use a fake HTTP transport.

## Storage choice

SQLite, because a `UNIQUE` constraint on `transaction_id` makes idempotency a database guarantee and jobs survive a restart, at zero setup cost.

## Key design decisions

1. **A workflow, not an agent.** Both LLM tasks are single calls with a closed set of outputs, so application code owns the control flow. The model can only return a label and one short string; it cannot take actions. This keeps behaviour testable and time-bounded, which matters for a bank.

2. **Tool-shaped provider interface, validation outside the provider.** A provider takes a tool spec (name plus a JSON Schema generated from the Pydantic model) and returns a raw tool call. Validation, retry and fallback live in the service layer, so the mock and the real provider go through identical logic. The real provider sends the schema as a schema-enforced `response_format`. Pydantic still validates every reply, because schema enforcement guarantees shape and not meaning.

3. **One retry budget per caller.** `call_structured` makes exactly one call. Chat allows one corrective retry, only after a malformed reply, and puts the validation errors in the retry prompt. Workers get 3 attempts in total; malformed output, timeouts and transient errors all draw from that budget. Non-retryable errors (for example a bad API key) fail the job at once. No LLM framework is used, so no hidden retry loop can multiply attempts.

4. **The database is the source of truth; the queue carries only job ids.** Status changes are conditional `UPDATE`s (`... WHERE status = 'QUEUED'`), so a job cannot be claimed twice and two simultaneous manual retries enqueue once. On startup, jobs left `QUEUED` or `RUNNING` are re-queued.

5. **A mock built for testing failure paths.** In rule mode it uses keyword rules and a seedable failure rate. In scripted mode a test queues exact replies or exceptions, so sequences such as "malformed, then valid" or "fail, fail, succeed" are deterministic.

Customer text is treated as untrusted: it goes only in the user message inside tags, never into the system prompt, and input lengths are capped. LLM free text (`summary`, `suggested_action`) is collapsed to one line and length-limited before it is stored or returned.

## Decisions where the spec was open

| Question | Decision |
|---|---|
| Status code for a duplicate `POST /disputes` | `200` with the existing job; `202` only for a new job |
| Duplicate `transaction_id` with different fields | The original job is returned unchanged |
| "Up to 3 attempts" | 3 attempts in total |
| Malformed enrichment output | Counts as a failed attempt |
| Manual retry | Resets the attempt counter; `409` unless the job is `FAILED` |
| Average processing time | Mean of `finished_at - started_at` over `DONE` jobs; `null` if none |
| Queue depth | Jobs waiting for a worker |
| Mock 20% failure rate | Applies to enrichment only |
| Chat timeout on the first call | Goes straight to the fallback; the one retry is for malformed output |
| `session_id` | Echoed in the response; no conversation memory |
| "Agent tool calling" | The provider interface is tool-shaped, but no agent loop is built (decision 1) |

## Trade-offs and future improvements

- **In-process queue.** It does not scale across instances, and a crash mid-job repeats that job's LLM call on restart. The next step is a database-backed queue with leases, or a durable-execution engine.
- **Delivery is at-least-once.** This is safe today because enrichment has no external side effects. A real CRM call would need an idempotency key (the `job_id`).
- **Blocking SQLite calls on the event loop.** Each takes well under a millisecond at this scale. Under load, move to a thread or an async driver.
- **Confidence is uncalibrated.** `confidence_score` is the model's self-report, which tends to be overconfident and coarse. It should be calibrated against labelled data before any routing threshold is built on it.
- **No deterministic risk floor.** A rule such as "an unauthorised charge is never LOW risk" belongs in code, not in the model.
- **No LLM evaluation set.** A labelled set of messages, run against the real model in CI, would catch prompt regressions.
- **Not included:** authentication, rate limiting, metrics or trace export. LLM calls are logged as JSON with OpenTelemetry GenAI field names, without prompt or reply text.

## How AI coding tools were used

This project was built with Claude Code (Anthropic's coding agent).

- **Planning.** Claude read the exercise PDF, listed the gaps in the spec, and drafted a design. It then researched current practice (workflow versus agent, structured-output mechanisms, retry layering, prompt injection, confidence calibration) and revised the design with reasons. That document is [PLAN.md](PLAN.md).
- **Implementation.** Claude wrote the application code, the tests, the Docker files and this README from that plan.
- **Verification.** Claude ran the test suite repeatedly to check for flakiness, started the service and exercised each endpoint with `curl`, and ran chat and enrichment against a local Ollama model.

### My Role — Engineering Direction and AI-Assisted Development

I approached this exercise as an engineer directing an AI-assisted software development process, retaining ownership of requirements analysis, architectural decisions, engineering trade-offs, and verification while delegating code generation to the coding agent.

**Requirements analysis and planning.** Before allowing any implementation, I instructed the coding agent to analyse the assessment, identify ambiguities, break down functional and non-functional requirements, and propose an implementation plan. Particular attention was given to keyless execution, predictable LLM behaviour, concurrency, idempotency, failure recovery, and testability. The resulting plan was iteratively refined and documented in [PLAN.md](PLAN.md).

**Research-driven architecture.** Rather than relying solely on the coding agent's initial recommendations or pretrained knowledge, I asked it to research contemporary engineering practices, consult technical documentation and industry recommendations, and evaluate alternative approaches. The research focused on:

- Deterministic workflows versus autonomous agents and when agentic orchestration is justified.
- Native structured outputs, tool-calling interfaces, schema enforcement, and application-level validation.
- LLM timeout management, bounded retries, graceful degradation, and retry amplification.
- Asynchronous job processing, database-backed idempotency, atomic state transitions, and crash recovery.
- Prompt injection mitigation, confidence calibration, and GenAI observability.
- Deterministic testing strategies for probabilistic systems.

**Architectural direction and decision-making.** I contributed technical suggestions, challenged proposed approaches, and guided the selection of architectural patterns based on the requirements of this particular use case rather than adopting technologies simply because they are popular in the GenAI ecosystem.

Key decisions included:

- Choosing deterministic workflows over an autonomous agent loop, since both chat classification and dispute enrichment are well-defined tasks that do not require dynamic planning or autonomous actions.
- Avoiding unnecessary LLM orchestration frameworks to retain explicit control over execution, validation, retries, and latency.
- Combining provider-native structured outputs with Pydantic validation instead of relying exclusively on prompt instructions for JSON generation.
- Selecting SQLite over in-memory storage to enforce idempotency at the database level and support durable job state and recovery.
- Using an in-process asynchronous worker pool instead of introducing external message brokers, keeping infrastructure proportional to the assessment's scope.
- Centralising retry and timeout policies within application logic to prevent overlapping retry mechanisms and unpredictable execution times.
- Using a configurable, scriptable mock provider to make failure scenarios reproducible and automated tests independent of external LLM services.

**Implementation and iterative feedback.** Once the architectural direction was established, I delegated implementation to the coding agent against the agreed plan. My involvement focused on refining technical requirements, providing feedback, challenging assumptions, and ensuring that implementation decisions remained consistent with the original constraints.

**Verification and quality assurance.** I instructed the coding agent to perform a requirement-by-requirement audit of the implementation, identify gaps, exercise the API endpoints, and provide execution evidence rather than relying on self-reported completion. Verification included repeated execution of the 81-test automated suite, deterministic failure-path testing, concurrency and idempotency checks, and real-model integration testing using a local Ollama instance with Qwen 2.5 7B.

The objective was not simply to generate a working implementation using AI, but to apply engineering judgment throughout the development lifecycle: researching alternatives, selecting appropriate abstractions, controlling complexity, anticipating failure modes, and validating the resulting system against explicit requirements.

The application code, tests, and supporting documentation were generated using the coding agent. My contribution was in directing, refining, and evaluating that work, with architectural decisions driven by the problem's requirements and engineering trade-offs.

# Zingly Take-Home: Problem, Design Rationale and Implementation Plan

Source: `Zingly Hands On Exercise - Mid Level AI & Backend .pdf`. Time budget: 3–4 hours.

Sections 1–2 state the problem. Section 3 is the design, with the reason for each choice and what was rejected. Sections 4–7 are the build order, tests, README checklist and sources.

## 1. The problem

Build a Python microservice for **Meridian Bank's digital customer assistant**. It does three things:

1. **Chat triage (sync).** Classify a customer message into an intent using an LLM, with validated structured output and a safe fallback.
2. **Dispute pipeline (async).** Accept a transaction dispute, return immediately, and enrich it in a background worker pool with retries and idempotency.
3. **Observability.** Expose job state and system statistics.

### Hard constraints

| Constraint | Detail |
|---|---|
| Language / framework | Python 3.11+, FastAPI preferred |
| Storage | In-memory or SQLite, with a one-sentence justification in the README |
| Keyless | Must run with `pip install -r requirements.txt && python -m app` (or `docker compose up`), with no API keys, GPU, or network |
| LLM abstraction | One `LLMProvider` interface, two implementations: `MockLLMProvider` (deterministic, default) and `RealLLMProvider` (OpenAI, Anthropic, or Ollama, chosen by env vars) |
| Tests | `pytest`, fully keyless against the mock |

### API surface

| Endpoint | Behaviour |
|---|---|
| `POST /assistant/chat` | Body: `customer_id`, `session_id`, `message`. Returns `intent`, `confidence_score` (0.0–1.0), `suggested_action` (one sentence). |
| `POST /disputes` | Body: `customer_id`, `transaction_id`, `amount`, `dispute_reason`. Returns `202` with `job_id`, `status=QUEUED`. Same `transaction_id` again returns the existing job and does not re-enqueue. |
| `GET /disputes?status=FAILED` | List jobs, filterable by status. |
| `GET /disputes/{id}` | Full job state: status, attempt count, timestamps, enriched output. |
| `POST /disputes/{id}/retry` | Manually re-queue a `FAILED` job. |
| `GET /stats` | Queue depth, job counts by status, average processing time. |

Enumerations:

- **Intent:** `BALANCE_INQUIRY`, `DISPUTE_INITIATION`, `FEE_INQUIRY`, `GENERAL_FAQ`, `ESCALATE_HUMAN`
- **Job status:** `QUEUED → RUNNING → DONE | FAILED`
- **Risk level:** `LOW`, `MEDIUM`, `HIGH`
- **Dispute category:** `UNAUTHORIZED_CHARGE`, `BILLING_ERROR`, `MERCHANT_DISPUTE`, `OTHER`
- **Enrichment output:** `risk_level`, `dispute_category`, `summary` (one line, for a CRM case)

### Required failure behaviour

- **Chat:** validate LLM output with Pydantic. On malformed output, retry **once** with a corrective prompt. If that fails or times out, return `intent=GENERAL_FAQ`, `confidence_score=0.0`. An LLM formatting error or timeout must **never** produce an HTTP 500.
- **Disputes:** the mock simulates a ~20% transient failure/timeout rate during enrichment. Workers retry with exponential backoff, up to 3 attempts, then mark the job `FAILED`.

### Required tests

1. API layer: successful chat classification and dispute submission.
2. LLM validation: malformed output triggers the retry, then the fallback.
3. Workers: idempotent submission, retry-then-fail path, concurrent job completion.

### What is being graded

Code and API hygiene (typing, validation, status codes); LLM integration (structured prompting, Pydantic, timeouts, fallbacks); concurrency and failure handling; testing habits. The README is a deliverable in its own right and must include how AI coding tools were used.

## 2. Gaps in the spec and how the plan resolves them

Each choice below should be stated in the README.

| Open question | Decision |
|---|---|
| "Agent tool calling" appears in the overview but no part requires it | The provider interface is tool-shaped: a tool spec goes in, a tool call (name plus arguments) comes out. See decision 3.2. No agent loop is built. See decision 3.1. |
| Status code for a duplicate `POST /disputes` | `202` for a new job, `200` with the existing record for a duplicate. |
| Duplicate `transaction_id` with a different payload | Return the existing job unchanged (the spec says "must return the existing job record"). |
| "Up to 3 attempts" | 3 attempts in total, not 1 + 3 retries. |
| Does malformed enrichment output count as a failed attempt? | Yes. Transient errors, timeouts, and validation failures all consume an attempt from the same budget. |
| `POST /disputes/{id}/retry` on a job that is not `FAILED` | `409 Conflict`. Unknown id is `404`. A successful retry resets the attempt counter and returns `202`. |
| "Average processing time" | Mean of `finished_at − started_at` over `DONE` jobs; `null` when there are none. |
| "Queue depth" | Jobs waiting in the queue, not yet picked up by a worker. |
| Does the 20% failure rate apply to chat? | No, only to enrichment. The rate is a config value and the RNG is seedable. |
| Use of `session_id` | Echoed in the response and attached to logs. Not persisted, and no multi-turn memory. This is a change from the first draft, which stored chat turns; nothing in the spec reads them back. |

## 3. Design decisions and why

### 3.1 A workflow, not an agent

**Choice.** Two fixed LLM steps, each a single call: classify a message, enrich a dispute. Application code decides what happens before and after each call. There is no loop in which the model chooses its next action.

**Why.**
- Anthropic's "Building Effective Agents" distinguishes workflows (LLM calls on predefined code paths) from agents (the model directs its own process), and advises using the simplest thing that works. Chat triage is its **routing** pattern: classify the input, then hand off. Enrichment is one augmented call.
- Both tasks have a fixed number of steps and a closed output set. An agent loop would add latency, cost and non-determinism and remove nothing.
- In a bank, a model that can only return one of five labels has a small blast radius. A model that can choose actions does not.

**Rejected.** A ReAct-style agent with account and dispute tools. It would be more impressive to demo and worse on every graded criterion: harder to test deterministically, harder to bound in time, and harder to guarantee "never a 500".

### 3.2 Tool-shaped provider interface

**Choice.**

```python
class ToolSpec(BaseModel):
    name: str            # "classify_message" | "enrich_dispute"
    description: str
    parameters: dict     # JSON Schema, generated from the Pydantic output model

class ToolCall(BaseModel):
    name: str
    arguments: dict      # raw and unvalidated

class LLMProvider(Protocol):
    async def call_tool(self, *, system: str, user: str, tool: ToolSpec) -> ToolCall: ...
```

The schema is generated with `Model.model_json_schema()`, so the Pydantic model is the single definition of the output shape.

**Why.**
- It satisfies the spec's wording ("canned responses and tool-calling outputs") without building an agent. This follows the 12-Factor Agents idea that a tool call is just structured output which your own code then acts on.
- The interface says *what* is wanted (arguments matching a schema). *How* each backend achieves that is hidden behind it, which is what makes the provider pluggable.
- The provider returns raw data. Validation, corrective retry and fallback live in one service-layer function, so mock and real providers go through identical logic and the tests exercise the real code path.

**Rejected.** Returning a validated Pydantic object from the provider. It would move the graded behaviour (validate, retry, fall back) into each provider and make it untestable with a mock.

### 3.3 Real provider: one OpenAI-compatible client, schema-enforced output

**Choice.** `RealLLMProvider` talks to the OpenAI-compatible chat completions API with `httpx`. It sends the tool's JSON Schema as `response_format` of type `json_schema`, at temperature 0. Env vars: `LLM_PROVIDER` (`mock` default, `openai`, `ollama`), `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`.

**Why.**
- One code path covers OpenAI and Ollama. Ollama's docs confirm structured outputs work through its OpenAI-compatible endpoint, so the real path can be exercised locally with no paid key.
- Schema-enforced output is the most reliable of the available mechanisms. The sources I found rank them: prompt-only, then JSON mode, then tool calling, then schema-constrained decoding. Those sources are blogs with inconsistent numbers, so treat the ranking as directional.
- `response_format` was chosen over a forced function call because forcing a specific tool on local models is model-dependent, and I did not verify it on Ollama. This is a change from the first draft.
- No SDK dependency: `httpx` is already needed, and the request is one JSON body.

**Why Pydantic validation stays even with schema enforcement.**
- Constrained decoding guarantees shape, not meaning. A sentence of 400 words is a valid `string`.
- Truncation, refusals, timeouts and provider errors still happen.
- Ollama's docs say its cloud offering does not support structured outputs, so enforcement cannot be assumed everywhere.
- The mock deliberately returns malformed data to prove the path works.

**Rejected.** The Anthropic SDK as the real provider (equally valid; the OpenAI-compatible route was picked only because it also gives a free local option). Supporting all three providers (three code paths to test for no extra signal).

### 3.4 No LLM framework

**Choice.** No LangChain, LangGraph, Instructor or PydanticAI. The validate-and-retry helper is about 40 lines.

**Why.**
- The exercise grades exactly the behaviour those libraries hide: one corrective retry, then a fallback, never a 500. Owning that control flow makes it explicit and testable.
- Instructor's own docs warn that wrapping its retry loop in another retry layer multiplies attempts, because each outer retry starts a fresh inner budget. The worker already has a 3-attempt budget, so a hidden inner loop would break the "up to 3 attempts" requirement.
- Fewer dependencies for a service that must install and run keyless.

### 3.5 One validate-and-retry function, one retry budget per caller

**Choice.** A single helper makes one provider call under a timeout and validates the arguments against the Pydantic model. Callers own the retry policy:

| Caller | Policy |
|---|---|
| Chat | Up to 2 calls. If the first fails validation, the second includes the validation errors in the prompt. Any timeout or provider error goes straight to the fallback. An overall deadline covers both calls. |
| Worker | Up to 3 attempts, one call each. A validation failure passes its errors into the next attempt's prompt. Exponential backoff with jitter between attempts. |

**Why.**
- Feeding the validation error back to the model is the standard "re-ask" pattern (Instructor, and Factor 9 of 12-Factor Agents: compact errors into the context). A bare retry repeats the same mistake.
- An overall chat deadline stops two slow calls from doubling user-facing latency.
- Errors are classified. Timeouts, connection errors, 429 and 5xx are retryable. 400 and 401 are not, and fail the job at once. Retrying a bad API key three times with backoff only wastes time.
- The chat fallback response carries `fallback: true`, so a degraded answer is distinguishable from a real `GENERAL_FAQ`.

### 3.6 Prompts as versioned code, untrusted input kept separate

**Choice.** Prompts live in `app/prompts.py` with a `PROMPT_VERSION` constant that is logged on every call. Each prompt has a short role statement, the allowed labels with one-line definitions, and one example per label. Customer text goes only in the user message, wrapped in delimiters, never interpolated into the system prompt.

**Why.**
- Prompts change behaviour as much as code does, so they are reviewed and versioned like code (12-Factor Agents, Factor 2).
- `message` and `dispute_reason` are attacker-controlled. OWASP's guidance for prompt injection is to treat user content as untrusted, separate it from instructions, constrain the output format, and treat model output as untrusted too. It also notes that telling the model to "ignore injections" is not reliable.
- The real defence here is structural: the model's output is limited to enums plus one short string, and it triggers no actions.
- `summary` is the one free-text field and it flows to a CRM. The Pydantic model enforces a single line and a length cap, and strips control characters.
- Request models cap input length, which bounds cost and latency.

### 3.7 Confidence score is a coarse signal

**Choice.** Return `confidence_score` as the spec requires, validated to 0.0–1.0. Do not build routing thresholds on it. Document the limitation.

**Why.** Recent papers on black-box LLM classification report that self-reported confidence is often overconfident and takes only a handful of distinct values (one model produced eight). A threshold on it is not meaningful without calibration against labelled data.

**Future work.** Calibrate against a labelled set and choose an escalation threshold from the accuracy-versus-coverage trade-off.

### 3.8 SQLite as the source of truth, queue carries only ids

**Choice.** SQLite through the standard-library `sqlite3` module, WAL mode, behind a small repository class. The `asyncio.Queue` holds job ids only. All state lives in the `disputes` table.

`disputes` columns: `id` (UUID), `customer_id`, `transaction_id` (UNIQUE), `amount`, `dispute_reason`, `status`, `attempts`, `last_error`, `risk_level`, `dispute_category`, `summary`, `created_at`, `updated_at`, `started_at`, `finished_at`.

**Why.**
- README sentence: *SQLite gives a `UNIQUE` constraint on `transaction_id` that makes idempotency a database guarantee, and lets jobs survive a restart, at zero setup cost.*
- Durable-execution systems (Temporal, DBOS) work by checkpointing state so a crash resumes instead of losing work. The spec mandates an in-process queue, so this is the smallest version of that idea: state in the database, and on startup every `QUEUED` or `RUNNING` job is re-enqueued.
- State transitions are conditional updates, which makes them atomic:
  - Claim: `UPDATE … SET status='RUNNING' WHERE id=? AND status='QUEUED'`. If no row changed, the worker skips the job.
  - Manual retry: `UPDATE … SET status='QUEUED', attempts=0 WHERE id=? AND status='FAILED'`. If no row changed, return `409`.
  - This prevents double processing when a retry request races a worker or is sent twice.
- Delivery is at-least-once. That is safe because enrichment has no external side effects. If CRM case creation were added, it would need an idempotency key (the `job_id`).
- SQLite calls run directly on the event loop. Each takes well under a millisecond at this scale, and it keeps all database access serialised. Listed as a trade-off.

**Rejected.** In-memory dicts (simpler, but idempotency and recovery become hand-written logic, and all jobs vanish on restart). SQLAlchemy or an async driver (more setup than five queries justify).

### 3.9 asyncio worker pool

**Choice.** N worker tasks (default 4) started in the FastAPI lifespan, reading from one `asyncio.Queue`.

**Worker loop.**
1. Take a job id, claim it atomically, record `started_at`.
2. For each attempt up to 3: increment `attempts`, call the helper from 3.5.
3. On success: store the enrichment, set `DONE`, record `finished_at`.
4. On a retryable failure: record `last_error`, sleep `base × 2^(attempt−1)` with jitter, try again.
5. On the last failed attempt or a non-retryable error: set `FAILED`, record `finished_at`.
6. Any unexpected exception marks the job `FAILED`. A worker never exits because of a job.

**Why.**
- The work is I/O-bound (waiting on an LLM), which is what asyncio is for. A thread pool would add locking around shared state for no gain.
- Backoff base, worker count and timeouts are config values, so tests run with near-zero delays.
- On shutdown the lifespan cancels the workers. Jobs caught mid-flight are recovered at next startup.

### 3.10 Mock provider built for testing

**Choice.**
- Chat: keyword rules map to intents; unknown text is `GENERAL_FAQ`.
- Enrichment: keyword rules on `dispute_reason` plus amount thresholds for risk.
- `failure_rate` (default 0.2, enrichment only) driven by a seeded `random.Random`. Failures are a mix of raised transient errors and simulated timeouts.
- A scripted mode: a queue of responses or exceptions that the mock returns in order.

**Why.** Tests of failure handling must not depend on chance. Scripted mode forces exact sequences such as "malformed, malformed" or "fail, fail, succeed". The seeded rate allows one statistical test that is still reproducible.

### 3.11 Observability

**Choice.** One structured log line per LLM call with task, provider, model, prompt version, attempt, latency, outcome, and token counts when the provider reports them. Field names follow the OpenTelemetry GenAI conventions (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`). No OpenTelemetry dependency. Customer text is not logged.

**Why.**
- Using the convention's names costs nothing now and makes later export straightforward.
- The GenAI conventions are still marked "Development" and moved to their own repository in 2026, so depending on the SDK for a take-home is not justified.
- Messages and dispute reasons can contain personal and financial data.

### 3.12 Project layout

```
app/
  __main__.py        # uvicorn entry point for `python -m app`
  main.py            # app factory, lifespan, dependency wiring
  config.py          # env-driven settings
  schemas.py         # request/response models, enums, LLM output models
  prompts.py         # prompt text, PROMPT_VERSION
  storage.py         # SQLite repository
  llm/
    base.py          # LLMProvider, ToolSpec, ToolCall, error types
    mock.py
    real.py
    factory.py
    structured.py    # call + validate helper
  services/
    triage.py        # chat policy: corrective retry, deadline, fallback
    enrichment.py    # one enrichment attempt
  worker.py          # queue, worker pool, backoff, recovery
  routers/
    chat.py
    disputes.py
    stats.py
tests/
  conftest.py        # app fixture: temp DB, scripted mock, zero backoff
  test_chat.py
  test_disputes_api.py
  test_worker.py
  test_stats.py
  golden_chat.jsonl  # labelled messages (stretch)
requirements.txt
Dockerfile
docker-compose.yml
README.md
```

## 4. Build order

| Step | Work | Time |
|---|---|---|
| 1 | Scaffold: config, schemas, enums, app factory, `python -m app` | 20 min |
| 2 | Provider interface, error types, mock with keyword rules and scripted mode | 30 min |
| 3 | Validate helper, prompts, triage service, `POST /assistant/chat`, chat tests | 40 min |
| 4 | SQLite repository, `POST /disputes` with idempotency, `GET /disputes`, `GET /disputes/{id}` | 35 min |
| 5 | Worker pool: atomic claim, retries, backoff, `FAILED`, startup recovery, retry endpoint | 45 min |
| 6 | `GET /stats`, structured LLM logging | 15 min |
| 7 | Worker and idempotency tests | 30 min |
| 8 | `RealLLMProvider` and factory | 20 min |
| 9 | README, Dockerfile, docker-compose, clean-venv run-through | 25 min |

Total: about 4 hours 20 minutes, slightly over the 3–4 hour expectation.

**Cut order if time runs short:** Docker, then the golden-set eval, then startup recovery. Do not cut tests or the README.

**Stretch, only if time remains:** a golden set of about 30 labelled chat messages. The keyless suite asserts every row yields a schema-valid result. An opt-in `pytest -m real_llm` run asserts an accuracy floor against a real model. Golden-set regression tests are the common practice for catching prompt regressions; the sizes quoted in the sources (30 to 50 for classification) are rules of thumb.

## 5. Test plan

| Requirement | Tests |
|---|---|
| API layer | Each intent classifies correctly from a representative message. Dispute submission returns `202` with `QUEUED`. Invalid bodies return `422`. Unknown job id returns `404`. |
| LLM validation and fallback | Malformed then valid: exactly two provider calls, correct result, and the second prompt contains the validation error. Malformed twice: fallback with `200` and `fallback: true`. Out-of-range confidence and unknown intent are rejected. Timeout and provider exception both yield the fallback, never a `500`. |
| Idempotency | Same `transaction_id` twice returns the same `job_id`, second response is `200`, and the provider is called for one job only. Twenty concurrent submissions of one `transaction_id` create one job. |
| Retries | Fail, fail, succeed: `DONE` with `attempts == 3`. Fail three times: `FAILED` with `attempts == 3`, visible in `GET /disputes?status=FAILED`. Non-retryable error: `FAILED` after one attempt. Retry endpoint moves a failed job to `QUEUED` and it completes. Retry on a `DONE` job returns `409`. Two simultaneous retry requests enqueue once. |
| Concurrency | Many distinct disputes with failure rate 0 and several workers all reach `DONE`. With a seeded 20% rate, every job ends in `DONE` or `FAILED` and none is stuck. |
| Recovery | A job left `RUNNING` in the database is re-enqueued on startup and completes. |
| Stats | Counts by status match, queue depth is 0 after drain, average processing time is set. |

Tests wait for jobs with `queue.join()` or a short polling helper, not fixed sleeps.

## 6. README checklist

- Architecture overview with a small request and worker flow diagram
- Setup: pip, `python -m app`, docker compose, running tests, switching to a real provider
- Storage justification in one sentence (from 3.8)
- Key design decisions, drawn from section 3:
  1. Workflow, not agent (3.1)
  2. Tool-shaped provider interface with validation in the service layer (3.2)
  3. One retry budget per caller, with corrective re-ask (3.5)
  4. Database as source of truth with atomic state transitions (3.8)
  5. Scripted mock for deterministic failure tests (3.10)
- Spec-gap decisions from section 2
- Trade-offs and future work:
  - In-process queue does not scale across instances; next step is a database-backed queue with leases, or a durable-execution engine
  - Blocking `sqlite3` calls on the event loop
  - Confidence is uncalibrated (3.7)
  - No deterministic risk floor: a rule such as "large unauthorised charge is at least MEDIUM" should sit in code, not in the model
  - No auth, rate limiting, or metrics and tracing export
- How AI coding tools were used

## 7. Sources

Primary or official:

- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [12-Factor Agents (HumanLayer)](https://github.com/humanlayer/12-factor-agents)
- [Ollama: Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs)
- [Instructor: Retrying](https://python.useinstructor.com/concepts/retrying/)
- [OpenTelemetry: GenAI client spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/)
- [OpenTelemetry blog: GenAI Observability](https://opentelemetry.io/blog/2026/genai-observability/)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [The Score Granularity Gap in Black-Box LLM Classification](https://arxiv.org/pdf/2606.22179)
- [Evaluation Pitfalls and Sparsity Limitations in LLM-based Confidence Estimates](https://arxiv.org/pdf/2608.04899)

Secondary (blogs and vendor material, used for direction only):

- [Structured outputs in production](https://tianpan.co/blog/2025-10-29-structured-outputs-llm-production)
- [Wiz: OWASP LLM Top 10 guide](https://www.wiz.io/academy/ai-security/owasp-llm-top-10)
- [Durable execution for AI agents](https://www.developersdigest.tech/blog/durable-execution-for-ai-agents)
- [Inngest: durable execution and agents](https://www.inngest.com/blog/durable-execution-key-to-harnessing-ai-agents)
- [Langfuse: LLM regression testing](https://langfuse.com/resources/engineering/llm-regression-testing)

Limits of the research: the Anthropic article's search snippet was truncated, so its summary here relies on the well-known content of that article. The reliability ranking of structured-output mechanisms comes from blogs, not controlled benchmarks. Forced tool choice on Ollama was not verified.

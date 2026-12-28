"""One provider call, under a timeout, validated against a Pydantic model.

This helper makes exactly one call. Callers own the retry policy, so there is
a single retry budget per caller and no hidden inner loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMError, LLMProvider, LLMTimeoutError, ToolSpec
from app.prompts import PROMPT_VERSION, with_correction

logger = logging.getLogger("app.llm")

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """The model replied, but the reply did not match the schema."""

    def __init__(self, errors: str) -> None:
        super().__init__(errors)
        self.errors = errors


def _describe(exc: ValidationError) -> str:
    """Compact error list that is safe to send back to the model."""
    lines = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "(root)"
        lines.append(f"- {location}: {error['msg']}")
    return "\n".join(lines)


async def call_structured(
    provider: LLMProvider,
    *,
    system: str,
    user: str,
    tool: ToolSpec,
    output_model: type[T],
    timeout_seconds: float,
    correction: str | None = None,
    attempt: int = 1,
) -> T:
    """Raises LLMTimeoutError, another LLMError, or StructuredOutputError."""
    prompt = with_correction(user, correction) if correction else user
    started = time.perf_counter()
    outcome = "ok"
    call = None
    try:
        try:
            call = await asyncio.wait_for(
                provider.call_tool(system=system, user=prompt, tool=tool),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            outcome = "timeout"
            raise LLMTimeoutError(f"no reply within {timeout_seconds}s") from exc
        except LLMError as exc:
            outcome = type(exc).__name__
            raise

        try:
            if isinstance(call.arguments, (str, bytes)):
                return output_model.model_validate_json(call.arguments)
            return output_model.model_validate(call.arguments)
        except ValidationError as exc:
            outcome = "invalid_output"
            raise StructuredOutputError(_describe(exc)) from exc
    finally:
        # Field names follow the OpenTelemetry GenAI conventions. Prompt and
        # reply text are never logged: they can hold personal data.
        logger.info(
            json.dumps(
                {
                    "event": "llm_call",
                    "gen_ai.operation.name": tool.name,
                    "gen_ai.provider.name": provider.name,
                    "gen_ai.request.model": provider.model,
                    "gen_ai.usage.input_tokens": call.input_tokens if call else None,
                    "gen_ai.usage.output_tokens": call.output_tokens if call else None,
                    "prompt_version": PROMPT_VERSION,
                    "attempt": attempt,
                    "corrective": correction is not None,
                    "outcome": outcome,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
        )

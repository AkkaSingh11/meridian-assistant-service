"""Provider interface. Tool spec in, raw tool call out; validation happens elsewhere."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema generated from a Pydantic model


class ToolCall(BaseModel):
    name: str
    # Raw and unvalidated: a parsed object, or the provider's raw text.
    arguments: Any
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMError(Exception):
    """Base class for provider failures."""


class LLMTransientError(LLMError):
    """Worth retrying: connection errors, 429, 5xx."""


class LLMTimeoutError(LLMTransientError):
    """The call did not finish in time."""


class LLMPermanentError(LLMError):
    """Not worth retrying: bad credentials, bad request."""


class LLMProvider(Protocol):
    name: str
    model: str

    async def call_tool(self, *, system: str, user: str, tool: ToolSpec) -> ToolCall: ...

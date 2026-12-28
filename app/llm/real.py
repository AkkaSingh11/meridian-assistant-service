"""Real provider over the OpenAI-compatible chat completions API.

One code path serves OpenAI and Ollama. The tool's JSON Schema is sent as a
schema-enforced `response_format`, and the reply text is returned raw for the
caller to validate.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.llm.base import (
    LLMPermanentError,
    LLMTimeoutError,
    LLMTransientError,
    ToolCall,
    ToolSpec,
)

# Value constraints that strict schema modes may reject. Pydantic still
# enforces every one of them after the call.
_UNSUPPORTED_KEYWORDS = frozenset(
    {"title", "default", "minLength", "maxLength", "minimum", "maximum",
     "exclusiveMinimum", "exclusiveMaximum", "pattern", "format"}
)


def to_strict_schema(schema: Any) -> Any:
    """Drop keywords that strict structured-output modes do not accept."""
    if isinstance(schema, dict):
        return {
            key: to_strict_schema(value)
            for key, value in schema.items()
            if key not in _UNSUPPORTED_KEYWORDS or not isinstance(value, (str, int, float))
        }
    if isinstance(schema, list):
        return [to_strict_schema(item) for item in schema]
    return schema


class RealLLMProvider:
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def call_tool(self, *, system: str, user: str, tool: ToolSpec) -> ToolCall:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": tool.name,
                    "description": tool.description,
                    "strict": True,
                    "schema": to_strict_schema(tool.parameters),
                },
            },
        }
        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{self.name}: request timed out") from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(f"{self.name}: {type(exc).__name__}") from exc

        status = response.status_code
        if status == 429 or status >= 500:
            raise LLMTransientError(f"{self.name}: HTTP {status}")
        if status >= 400:
            raise LLMPermanentError(f"{self.name}: HTTP {status}")

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMTransientError(f"{self.name}: unexpected response shape") from exc

        usage = body.get("usage") or {}
        return ToolCall(
            name=tool.name,
            arguments=content,  # raw JSON text; validated by the caller
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )

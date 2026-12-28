"""RealLLMProvider against a fake HTTP transport. No network, no keys."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.llm.base import LLMPermanentError, LLMTimeoutError, LLMTransientError
from app.llm.factory import build_provider
from app.llm.mock import MockLLMProvider
from app.llm.real import RealLLMProvider, to_strict_schema
from app.llm.structured import call_structured
from app.prompts import CLASSIFY_TOOL
from app.schemas import ChatClassification

REPLY = '{"intent": "FEE_INQUIRY", "confidence_score": 0.7, "suggested_action": "Explain."}'


def provider_with(handler) -> RealLLMProvider:
    return RealLLMProvider(
        name="openai",
        base_url="http://llm.test/v1",
        model="test-model",
        api_key="test-key",
        timeout_seconds=1,
        transport=httpx.MockTransport(handler),
    )


def completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 18},
        },
    )


async def test_sends_schema_enforced_request_and_returns_raw_text():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return completion(REPLY)

    call = await provider_with(handler).call_tool(system="sys", user="usr", tool=CLASSIFY_TOOL)

    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["model"] == "test-model"
    assert body["temperature"] == 0
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    schema_format = body["response_format"]
    assert schema_format["type"] == "json_schema"
    assert schema_format["json_schema"]["strict"] is True
    assert schema_format["json_schema"]["schema"]["additionalProperties"] is False
    assert call.arguments == REPLY
    assert (call.input_tokens, call.output_tokens) == (120, 18)


async def test_reply_validates_through_the_shared_helper():
    result = await call_structured(
        provider_with(lambda request: completion(REPLY)),
        system="sys",
        user="usr",
        tool=CLASSIFY_TOOL,
        output_model=ChatClassification,
        timeout_seconds=1,
    )

    assert result.intent == "FEE_INQUIRY"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, LLMTransientError),
        (500, LLMTransientError),
        (503, LLMTransientError),
        (400, LLMPermanentError),
        (401, LLMPermanentError),
        (404, LLMPermanentError),
    ],
)
async def test_http_errors_are_classified(status, expected):
    provider = provider_with(lambda request: httpx.Response(status, json={"error": "x"}))

    with pytest.raises(expected):
        await provider.call_tool(system="s", user="u", tool=CLASSIFY_TOOL)


async def test_network_failures_are_transient():
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMTimeoutError):
        await provider_with(timeout).call_tool(system="s", user="u", tool=CLASSIFY_TOOL)
    with pytest.raises(LLMTransientError):
        await provider_with(refused).call_tool(system="s", user="u", tool=CLASSIFY_TOOL)


async def test_unexpected_response_shape_is_transient():
    provider = provider_with(lambda request: httpx.Response(200, json={"choices": []}))

    with pytest.raises(LLMTransientError):
        await provider.call_tool(system="s", user="u", tool=CLASSIFY_TOOL)


def test_strict_schema_drops_value_constraints_but_keeps_structure():
    strict = to_strict_schema(CLASSIFY_TOOL.parameters)
    text = json.dumps(strict)

    for keyword in ("minLength", "maxLength", "minimum", "maximum", '"title"'):
        assert keyword not in text
    assert set(strict["properties"]) == {"intent", "confidence_score", "suggested_action"}
    assert set(strict["required"]) == {"intent", "confidence_score", "suggested_action"}
    assert "BALANCE_INQUIRY" in text  # enum values survive


def test_factory_defaults_to_the_mock():
    assert isinstance(build_provider(Settings()), MockLLMProvider)


def test_factory_builds_real_provider_for_ollama():
    provider = build_provider(Settings(llm_provider="ollama", llm_model="some-model"))

    assert isinstance(provider, RealLLMProvider)
    assert provider.name == "ollama"


@pytest.mark.parametrize(
    "settings",
    [
        Settings(llm_provider="ollama"),  # no model
        Settings(llm_provider="openai", llm_model="m"),  # no key
        Settings(llm_provider="something-else", llm_model="m"),
    ],
)
def test_factory_rejects_incomplete_configuration(settings):
    with pytest.raises(ValueError):
        build_provider(settings)

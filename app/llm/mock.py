"""Deterministic provider. No keys, no network.

Two modes:
- Rule mode (default): keyword rules produce a canned tool call. Enrichment
  calls fail at `failure_rate`, driven by a seedable RNG.
- Scripted mode: `script()` queues exact responses or exceptions for a tool,
  which take priority over the rules. Tests use this to force failure paths.
"""

from __future__ import annotations

import asyncio
import random
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from app.llm.base import LLMTimeoutError, LLMTransientError, ToolCall, ToolSpec
from app.prompts import AMOUNT_TAG, CLASSIFY_TOOL, ENRICH_TOOL, MESSAGE_TAG, REASON_TAG


@dataclass(frozen=True)
class RecordedCall:
    tool: str
    system: str
    user: str


def _tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def _has(text: str, *words: str) -> bool:
    return any(word in text for word in words)


class MockLLMProvider:
    name = "mock"
    model = "mock-rules-v1"

    def __init__(
        self,
        *,
        failure_rate: float = 0.0,
        seed: int | None = None,
        latency_seconds: float = 0.0,
    ) -> None:
        self.failure_rate = failure_rate
        self.latency_seconds = latency_seconds
        self._rng = random.Random(seed)
        self._scripts: dict[str, deque[Any]] = defaultdict(deque)
        self.calls: list[RecordedCall] = []

    def script(self, tool_name: str, *items: Any) -> None:
        """Queue responses for a tool. An item is raw arguments, or an Exception to raise."""
        self._scripts[tool_name].extend(items)

    def calls_for(self, tool_name: str) -> list[RecordedCall]:
        return [call for call in self.calls if call.tool == tool_name]

    async def call_tool(self, *, system: str, user: str, tool: ToolSpec) -> ToolCall:
        self.calls.append(RecordedCall(tool=tool.name, system=system, user=user))
        if self.latency_seconds:
            await asyncio.sleep(self.latency_seconds)

        scripted = self._scripts[tool.name]
        if scripted:
            item = scripted.popleft()
            if isinstance(item, BaseException):
                raise item
            return ToolCall(name=tool.name, arguments=item)

        if tool.name == CLASSIFY_TOOL.name:
            return ToolCall(name=tool.name, arguments=self._classify(user))
        if tool.name == ENRICH_TOOL.name:
            self._maybe_fail()
            return ToolCall(name=tool.name, arguments=self._enrich(user))
        raise LLMTransientError(f"mock has no rule for tool {tool.name!r}")

    def _maybe_fail(self) -> None:
        if self._rng.random() >= self.failure_rate:
            return
        if self._rng.random() < 0.5:
            raise LLMTimeoutError("mock: simulated timeout")
        raise LLMTransientError("mock: simulated transient upstream error")

    @staticmethod
    def _classify(user: str) -> dict[str, Any]:
        text = _tag(user, MESSAGE_TAG).lower()
        if _has(text, "human", "agent", "representative", "real person", "supervisor"):
            return {
                "intent": "ESCALATE_HUMAN",
                "confidence_score": 0.95,
                "suggested_action": "Hand the conversation to a human agent.",
            }
        if _has(text, "dispute", "unauthorized", "unauthorised", "didn't make",
                "did not make", "fraud", "chargeback", "not recognize", "not recognise"):
            return {
                "intent": "DISPUTE_INITIATION",
                "confidence_score": 0.9,
                "suggested_action": "Collect the transaction details and open a dispute.",
            }
        if _has(text, "fee", "charged me", "overdraft", "maintenance charge"):
            return {
                "intent": "FEE_INQUIRY",
                "confidence_score": 0.85,
                "suggested_action": "Explain the fee and when it applies.",
            }
        if _has(text, "balance", "how much", "available funds"):
            return {
                "intent": "BALANCE_INQUIRY",
                "confidence_score": 0.9,
                "suggested_action": "Look up and share the current account balance.",
            }
        return {
            "intent": "GENERAL_FAQ",
            "confidence_score": 0.6,
            "suggested_action": "Answer from the general FAQ knowledge base.",
        }

    @staticmethod
    def _enrich(user: str) -> dict[str, Any]:
        reason = _tag(user, REASON_TAG)
        text = reason.lower()
        try:
            amount = Decimal(_tag(user, AMOUNT_TAG))
        except InvalidOperation:
            amount = Decimal(0)

        if _has(text, "unauthorized", "unauthorised", "fraud", "stolen", "didn't make",
                "did not make", "not recognize", "not recognise"):
            category = "UNAUTHORIZED_CHARGE"
        elif _has(text, "twice", "duplicate", "double", "wrong amount", "overcharged",
                  "cancelled", "canceled"):
            category = "BILLING_ERROR"
        elif _has(text, "never arrived", "not received", "defective", "damaged",
                  "not as described", "refund", "merchant"):
            category = "MERCHANT_DISPUTE"
        else:
            category = "OTHER"

        if category == "UNAUTHORIZED_CHARGE" or amount >= 1000:
            risk = "HIGH"
        elif amount >= 100:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        label = category.replace("_", " ").capitalize()
        return {
            "risk_level": risk,
            "dispute_category": category,
            "summary": f"{label} of {amount}: {reason}"[:200],
        }

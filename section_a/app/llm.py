"""OpenAI-compatible LLM client with strict per-case call budget enforcement."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import AsyncOpenAI


class BudgetExceededError(RuntimeError):
    """Raised when a case tries to exceed the per-case LLM call budget."""


class CaseLLMBudget:
    """Tracks LLM calls within a single case (default hard limit: 10)."""

    def __init__(self, max_calls: int = 10) -> None:
        self.max_calls = max_calls
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.used)

    def consume(self) -> int:
        if self.used >= self.max_calls:
            raise BudgetExceededError(f"Exceeded max LLM calls per case ({self.max_calls}).")
        self.used += 1
        return self.used


class LLMClient:
    """Wrapper around AsyncOpenAI supporting any OpenAI-compatible endpoint or local Ollama."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0) -> None:
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "ollama",
            timeout=timeout_s,
            max_retries=6,
        )
        self.model = model

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        budget: CaseLLMBudget,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.0,
    ) -> Any:
        import asyncio

        budget.consume()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
            kwargs["parallel_tool_calls"] = True
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "parallel_tool_calls" in msg and "parallel_tool_calls" in kwargs:
                    kwargs.pop("parallel_tool_calls", None)
                    continue
                if "tool_use_failed" in msg and attempt < 3:
                    if "attempted to call tool 'json'" in msg or "tool choice is none" in msg:
                        kwargs.pop("tools", None)
                        kwargs.pop("tool_choice", None)
                        kwargs.pop("parallel_tool_calls", None)
                        kwargs["messages"] = list(kwargs["messages"]) + [
                            {"role": "user", "content": "Return ONLY raw JSON text directly. Do NOT emit any tool call."}
                        ]
                        continue
                if ("429" in msg or "rate" in msg or "timeout" in msg) and attempt < 3:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise last_exc  # pragma: no cover


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, handling fenced markdown blocks cleanly."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)

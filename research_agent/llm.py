"""Thin wrapper around OpenRouter's chat API (OpenAI-compatible).

Pipeline stages depend on the LLM protocol below, not on OpenRouter directly,
so a different provider or a test fake can be swapped in.
"""

import copy
import json
import threading
import time
from typing import Dict, Optional, Protocol

from .config import (
    DEFAULT_INPUT_PRICE_PER_M,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_PRICE_PER_M,
    OPENROUTER_BASE_URL,
)

# USD per million tokens; estimate_cost_usd accepts overrides (see config.Settings).
INPUT_PRICE_PER_M = DEFAULT_INPUT_PRICE_PER_M
OUTPUT_PRICE_PER_M = DEFAULT_OUTPUT_PRICE_PER_M

USAGE_NUMERIC_KEYS = (
    "llm_calls", "prompt_tokens", "completion_tokens", "llm_seconds", "cost_usd",
    "tool_calls", "tool_seconds", "tool_errors",
)


class UsageMeter:
    """Thread-safe counters for LLM tokens/latency and tool calls/latency/errors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, float] = {key: 0 for key in USAGE_NUMERIC_KEYS}
        self._counts["llm_seconds"] = 0.0
        self._counts["tool_seconds"] = 0.0
        self._counts["cost_usd"] = 0.0
        self._tools_by_name: Dict[str, int] = {}

    def record_llm(self, prompt_tokens: int, completion_tokens: int, seconds: float,
                   cost_usd: float = 0.0) -> None:
        """cost_usd is the provider-reported cost of the call (0 if unknown)."""
        with self._lock:
            self._counts["cost_usd"] += float(cost_usd or 0.0)
            self._counts["llm_calls"] += 1
            self._counts["prompt_tokens"] += int(prompt_tokens or 0)
            self._counts["completion_tokens"] += int(completion_tokens or 0)
            self._counts["llm_seconds"] += float(seconds or 0.0)

    def record_tool(self, name: str, seconds: float, error: bool) -> None:
        with self._lock:
            self._counts["tool_calls"] += 1
            self._counts["tool_seconds"] += float(seconds or 0.0)
            if error:
                self._counts["tool_errors"] += 1
            self._tools_by_name[name] = self._tools_by_name.get(name, 0) + 1

    def snapshot(self) -> dict:
        """A detached copy; later calls never change a snapshot already taken."""
        with self._lock:
            result = dict(self._counts)
            result["tools_by_name"] = copy.deepcopy(self._tools_by_name)
        return result


def diff_usage(before: dict, after: dict) -> dict:
    """Usage accrued between two snapshots (after - before), key by key."""
    result = {}
    for key in USAGE_NUMERIC_KEYS:
        result[key] = (after.get(key) or 0) - (before.get(key) or 0)
    before_tools = before.get("tools_by_name") or {}
    after_tools = after.get("tools_by_name") or {}
    tools = {}
    for name in set(before_tools) | set(after_tools):
        delta = after_tools.get(name, 0) - before_tools.get(name, 0)
        if delta:
            tools[name] = delta
    result["tools_by_name"] = tools
    return result


def estimate_cost_usd(
    usage: dict,
    model: str = DEFAULT_MODEL,
    input_price: Optional[float] = None,
    output_price: Optional[float] = None,
) -> float:
    """USD cost of a usage snapshot/diff.

    Uses the provider-reported cost (OpenRouter returns it per call) when there
    is one; otherwise estimates from token counts at per-million-token prices.
    """
    if usage.get("cost_usd"):
        return float(usage["cost_usd"])
    input_price = INPUT_PRICE_PER_M if input_price is None else input_price
    output_price = OUTPUT_PRICE_PER_M if output_price is None else output_price
    prompt = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    return (prompt * input_price + completion * output_price) / 1_000_000


class LLM(Protocol):
    def complete_json(self, system_prompt: str, user_text: str) -> dict:
        """Return the model's reply parsed as a JSON object."""

    def complete_text(self, prompt: str, temperature: Optional[float] = None) -> str:
        """Return the model's plain-text reply to a single user prompt."""


def parse_json_object(text: str) -> dict:
    """Parse the single JSON object in a model reply.

    Code fences and leading prose before the first "{" are tolerated. Anything
    other than whitespace after the object (a second object, trailing text) is
    rejected: `{"status": "PASS"} {"status": "FAIL"}` must not read as PASS.
    """
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if text.rstrip().endswith("```"):
        text = text.rstrip()[:-3]
    start = text.find("{")
    if start == -1:
        raise ValueError("Model reply contained no JSON object.")
    value, end = json.JSONDecoder().raw_decode(text, start)
    if text[end:].strip():
        raise ValueError("Model reply had content after the JSON object.")
    if not isinstance(value, dict):
        raise ValueError("Model reply was not a JSON object.")
    return value


def _message_content(response) -> str:
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("Model returned no content.")
    return content


def _usage_tokens(response) -> tuple:
    """(prompt tokens, completion tokens, reported USD cost) from a response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0.0
    cost = getattr(usage, "cost", None)
    if cost is None and isinstance(getattr(usage, "model_extra", None), dict):
        cost = usage.model_extra.get("cost")  # OpenRouter's extra field on the OpenAI SDK model
    try:
        cost = float(cost or 0.0)
    except (TypeError, ValueError):
        cost = 0.0
    return (getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0, cost)


def friendly_error(error: Exception) -> str:
    """Plain-English message for common provider failures (raw text otherwise)."""
    status = getattr(error, "status_code", None)
    text = str(error)
    lowered = text.lower()
    if status == 402 or "insufficient" in lowered and "balance" in lowered or "credits" in lowered:
        return ("The OpenRouter account is out of credit. Add credit at "
                "https://openrouter.ai/settings/credits and run again.")
    if status == 401 or "invalid api key" in lowered or "no auth credentials" in lowered:
        return "The OpenRouter API key was rejected (expired or invalid). Update OPENROUTER_API_KEY in .env."
    if status == 429 or "rate limit" in lowered:
        return "OpenRouter is rate-limiting requests. Wait a minute and run again."
    if status in (502, 503) or "overloaded" in lowered:
        return "The model provider is temporarily unavailable. Try again shortly."
    return text


class OpenRouterLLM:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = OPENROUTER_BASE_URL,
        meter: Optional[UsageMeter] = None,
        timeout: float = 60.0,
    ):
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            default_headers={"X-Title": "Research desk"},  # app name shown in OpenRouter's dashboard
        )
        self.model = model
        self.meter = meter

    def _create(self, **kwargs):
        """One API call, metered (tokens + latency) whether it succeeds or fails."""
        started = time.perf_counter()
        response = None
        try:
            response = self._client.chat.completions.create(model=self.model, **kwargs)
            return response
        finally:
            if self.meter is not None:
                prompt_tokens, completion_tokens, cost = _usage_tokens(response)
                self.meter.record_llm(prompt_tokens, completion_tokens, time.perf_counter() - started, cost)

    def complete_json(self, system_prompt: str, user_text: str, attempts: int = 2) -> dict:
        """JSON reply; retries once if the model returns unparseable output."""
        for attempt in range(attempts):
            response = self._create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                response_format={"type": "json_object"},
            )
            try:
                return parse_json_object(_message_content(response))
            except ValueError:  # json.JSONDecodeError is a ValueError
                if attempt == attempts - 1:
                    raise

    def complete_text(self, prompt: str, temperature: Optional[float] = None) -> str:
        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._create(
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return _message_content(response)

import pytest

from research_agent.llm import parse_json_object


@pytest.mark.parametrize("text", [
    '{"status": "PASS", "issues": []}',
    '  {"status": "PASS", "issues": []}  \n',
    '```json\n{"status": "PASS", "issues": []}\n```',
    '```\n{"status": "PASS", "issues": []}\n```\n',
    'Here is the JSON:\n{"status": "PASS", "issues": []}',
    'Here you go:\n```json\n{"status": "PASS", "issues": []}\n```',
])
def test_accepts_single_object(text):
    assert parse_json_object(text) == {"status": "PASS", "issues": []}


@pytest.mark.parametrize("text", [
    '{"status": "PASS"} {"status": "FAIL"}',
    '{"status": "PASS"}\n{"status": "FAIL"}',
    '{"status": "PASS"} and that is my verdict',
    '```json\n{"status": "PASS"}\n```\nextra',
    '',
    '   ',
    'no json here',
    '{"status": "PASS", "issues": [',
    '[{"status": "PASS"}]',
    '{"a": 1',
])
def test_rejects_ambiguous_or_broken_replies(text):
    with pytest.raises(ValueError):
        parse_json_object(text)


def test_none_is_rejected():
    with pytest.raises(ValueError):
        parse_json_object(None)


# ---------------- Usage metering ----------------
import types  # noqa: E402

from fakes import fake_tools  # noqa: E402

from research_agent.llm import OpenRouterLLM, UsageMeter, diff_usage, estimate_cost_usd  # noqa: E402
from research_agent.tools import meter_tools  # noqa: E402


def test_meter_snapshot_is_detached_and_diff_subtracts():
    meter = UsageMeter()
    meter.record_llm(100, 20, 0.5)
    meter.record_tool("web", 0.25, error=False)
    before = meter.snapshot()
    meter.record_llm(50, 10, 0.25)
    meter.record_tool("web", 0.5, error=True)
    meter.record_tool("filings", 0.25, error=False)
    after = meter.snapshot()

    assert before["tools_by_name"] == {"web": 1}  # not mutated by later calls
    assert set(after) == {"llm_calls", "prompt_tokens", "completion_tokens", "llm_seconds", "cost_usd",
                          "tool_calls", "tool_seconds", "tool_errors", "tools_by_name"}
    delta = diff_usage(before, after)
    assert delta["llm_calls"] == 1 and delta["prompt_tokens"] == 50 and delta["completion_tokens"] == 10
    assert delta["llm_seconds"] == pytest.approx(0.25)
    assert delta["tool_calls"] == 2 and delta["tool_errors"] == 1
    assert delta["tool_seconds"] == pytest.approx(0.75)
    assert delta["tools_by_name"] == {"web": 1, "filings": 1}


def test_cost_estimate_uses_list_prices_and_overrides():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert estimate_cost_usd(usage) == pytest.approx(0.12 + 0.17)  # deepseek-v4-flash list prices
    assert estimate_cost_usd(usage, input_price=1.0, output_price=2.0) == pytest.approx(3.0)
    assert estimate_cost_usd({}) == 0


def test_meter_tools_counts_calls_and_errors():
    def filings(ticker):
        raise KeyError("offline")

    meter = UsageMeter()
    tools = meter_tools(
        fake_tools(financials=lambda ticker: [{"error": "no ticker"}], filings=filings), meter
    )
    assert tools.run("web", "AI chips", None)[0]["url"].startswith("https://example.com/")
    assert tools.run("financials", "snapshot", None) == [{"error": "no ticker"}]
    with pytest.raises(KeyError):
        tools.run("filings", "10-K", "NVDA")

    snap = meter.snapshot()
    assert snap["tool_calls"] == 3 and snap["tool_errors"] == 2
    assert snap["tools_by_name"] == {"web": 1, "financials": 1, "filings": 1}


class _FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)

    def create(self, **kwargs):
        content, usage = self.replies.pop(0)
        message = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage)


def _llm_with(replies, meter):
    llm = OpenRouterLLM("test-key", meter=meter, timeout=5.0)
    assert llm._client.timeout == 5.0
    llm._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_FakeCompletions(replies)))
    return llm


def test_llm_records_usage_on_every_call_including_retries():
    usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=3)
    meter = UsageMeter()
    llm = _llm_with([("not json", usage), ('{"ok": true}', usage), ("plain", None)], meter)

    assert llm.complete_json("sys", "user") == {"ok": True}
    assert llm.complete_text("hello") == "plain"  # usage=None is tolerated
    snap = meter.snapshot()
    assert snap["llm_calls"] == 3
    assert snap["prompt_tokens"] == 20 and snap["completion_tokens"] == 6


def test_friendly_errors_for_common_provider_failures():
    from research_agent.llm import friendly_error

    class APIError(Exception):
        def __init__(self, status, text):
            super().__init__(text)
            self.status_code = status

    assert "out of credit" in friendly_error(APIError(402, "Insufficient Balance"))
    assert "API key was rejected" in friendly_error(APIError(401, "No auth credentials found"))
    assert "rate-limiting" in friendly_error(APIError(429, "Rate limit exceeded"))
    assert friendly_error(RuntimeError("planner exploded")) == "planner exploded"


def test_reported_cost_is_used_when_present():
    usage = types.SimpleNamespace(prompt_tokens=1000, completion_tokens=100, cost=0.0042)
    meter = UsageMeter()
    llm = _llm_with([('{"ok": true}', usage)], meter)
    llm.complete_json("sys", "user")
    snap = meter.snapshot()
    assert abs(snap["cost_usd"] - 0.0042) < 1e-12
    assert abs(estimate_cost_usd(snap) - 0.0042) < 1e-12  # actual cost beats the estimate
    assert estimate_cost_usd({"prompt_tokens": 1_000_000, "completion_tokens": 0}) == 0.12

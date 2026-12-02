from fakes import FakeLLM, fake_tools, make_services

from research_agent.pipeline import build_evidence_graph, initial_evidence_state
from research_agent.research import run_research


class HTTPError(OSError):
    """Shaped like requests.HTTPError from raise_for_status()."""

    def __init__(self, status_code):
        super().__init__(f"{status_code} Server Error")
        self.response = type("Response", (), {"status_code": status_code})()


PLAN = [
    {"task": "news", "source_type": "web", "ticker": None},
    {"task": "filings", "source_type": "filings", "ticker": "NVDA"},
    {"task": "price", "source_type": "financials", "ticker": "NVDA"},
]


def _filings_failing(status_code, calls):
    def filings(ticker):
        calls.append(ticker)
        raise HTTPError(status_code)
    return filings


def test_tool_exception_is_isolated_to_its_task():
    calls, sleeps = [], []
    tools = fake_tools(filings=_filings_failing(503, calls),
                       financials=lambda t: [{"title": "snap", "url": "https://f", "content": "{}"}])
    results = run_research(PLAN, tools, sleep=sleeps.append)
    assert [item["task"] for item in results] == ["news", "filings", "price"]
    assert "error" not in results[0]["results"][0]
    assert results[1]["results"] == [{"error": "HTTPError: 503 Server Error"}]
    assert results[2]["results"][0]["title"] == "snap"
    assert len(calls) == 2 and len(sleeps) == 1  # one bounded retry for a transient 503


def test_non_transient_error_is_not_retried():
    calls, sleeps = [], []
    results = run_research(PLAN, fake_tools(filings=_filings_failing(404, calls)), sleep=sleeps.append)
    assert len(calls) == 1 and sleeps == []
    assert "404" in results[1]["results"][0]["error"]


def test_transient_error_recovers_on_retry():
    calls = []

    def flaky(ticker):
        calls.append(ticker)
        if len(calls) == 1:
            raise ConnectionError("reset")
        return [{"title": "ok", "url": "https://ok", "content": "x"}]
    results = run_research(PLAN, fake_tools(filings=flaky), sleep=lambda _: None)
    assert results[1]["results"][0]["title"] == "ok"


def test_programming_error_in_tool_does_not_abort_workflow(tmp_path):
    def broken_web(query):
        raise KeyError("results")
    services = make_services(FakeLLM(), str(tmp_path / "t.db"), fake_tools(web=broken_web))
    state = build_evidence_graph(services).invoke(initial_evidence_state("q"))
    assert state["evidence_records"] == []
    assert state["coverage"][0]["tool_errors"] == ["KeyError: 'results'"]


# ---------------- Budgets and SEC metadata (review items 4, 8) ----------------
import pytest  # noqa: E402

from research_agent.planner import MAX_PLAN_TASKS, parse_plan  # noqa: E402
from research_agent.research import (  # noqa: E402
    MAX_SOURCES_PER_TASK,
    MIN_TRUNCATED_SOURCE_CHARS,
    apply_source_budget,
)


def test_plan_is_deduped_and_capped():
    tasks = [
        {"task": "NVIDIA data center revenue", "source_type": "web", "ticker": None},
        {"task": "  nvidia DATA-center revenue! ", "source_type": "web", "ticker": None},  # duplicate
        {"task": "NVIDIA data center revenues", "source_type": "web", "ticker": None},     # near-duplicate
        {"task": "NVIDIA data center revenue", "source_type": "filings", "ticker": "nvda"},  # other source: kept
    ] + [{"task": topic, "source_type": "web", "ticker": None} for topic in [
        "AMD accelerator roadmap", "Export control rules for chips", "Hyperscaler capex plans",
        "TSMC packaging capacity", "Startup inference chip funding", "Gaming GPU pricing trends",
    ]]
    plan = parse_plan({"tasks": tasks})
    assert len(plan) == MAX_PLAN_TASKS == 6
    assert [t["task"] for t in plan[:2]] == ["NVIDIA data center revenue"] * 2
    assert plan[1] == {"task": "NVIDIA data center revenue", "source_type": "filings", "ticker": "NVDA"}


def test_sources_per_task_capped_but_errors_kept():
    many = [{"title": f"t{n}", "url": f"https://e/{n}", "content": "x"} for n in range(9)]
    tools = fake_tools(web=lambda q: many + [{"error": "partial failure"}])
    [item] = run_research([PLAN[0]], tools)
    sources = [r for r in item["results"] if "error" not in r]
    assert len(sources) == MAX_SOURCES_PER_TASK
    assert item["results"][-1] == {"error": "partial failure"}


def test_run_budget_truncates_least_relevant_tail_first():
    relevant = "nvidia revenue data center " * 100
    irrelevant = "unrelated gardening tips " * 100
    items = [
        {"task": "other", "source_type": "web", "ticker": None,
         "results": [{"title": "b", "url": "https://b", "content": irrelevant}]},
        {"task": "nvidia revenue", "source_type": "web", "ticker": None,
         "results": [{"title": "a", "url": "https://a", "content": relevant}]},
    ]
    budget = len(relevant) + MIN_TRUNCATED_SOURCE_CHARS + 100
    fitted = apply_source_budget(items, max_total_chars=budget)
    kept_relevant = fitted[1]["results"][0]
    kept_other = fitted[0]["results"][0]
    assert kept_relevant["content"] == relevant and "truncated" not in kept_relevant
    assert kept_other["truncated"] and irrelevant.startswith(kept_other["content"])  # head kept
    assert sum(len(i["results"][0]["content"]) for i in fitted) <= budget
    assert items[0]["results"][0]["content"] == irrelevant  # inputs not mutated

    dropped = apply_source_budget(items, max_total_chars=len(relevant) + 10)
    assert dropped[0]["results"] == [] and dropped[1]["results"][0]["content"] == relevant


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_sec_results_are_labeled_metadata_with_filing_date():
    from research_agent.tools.sec import get_sec_filings

    def http_get(url, headers, timeout):
        if "company_tickers" in url:
            return _Response({"0": {"ticker": "NVDA", "cik_str": 1045810}})
        return _Response({"filings": {"recent": {
            "form": ["4", "10-K"], "filingDate": ["2025-03-01", "2025-02-26"],
            "accessionNumber": ["a", "0001045810-25-000023"], "primaryDocument": ["x.htm", "nvda.htm"],
        }}})
    [result] = get_sec_filings("nvda", "agent test@example.com", http_get=http_get)
    assert result["title"] == "SEC filing index: nvda 10-K (2025-02-26)"
    assert result["content_type"] == "metadata"
    assert result["published_date"] == result["filing_date"] == "2025-02-26"
    assert result["url"].startswith("https://www.sec.gov/")


@pytest.mark.parametrize("tasks", [[], "x"])
def test_plan_still_rejects_empty(tasks):
    with pytest.raises(ValueError):
        parse_plan({"tasks": tasks})

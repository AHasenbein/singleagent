"""Research tools and the dispatcher that routes a plan task to the right one.

To add a source type: write a tool returning List[SourceResult], add it to
ResearchTools, and add the type to planner.SOURCE_TYPES and the Planner prompt.
"""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from ..types import SourceResult

if TYPE_CHECKING:  # pragma: no cover
    from ..llm import UsageMeter

WebSearch = Callable[[str], List[SourceResult]]
TickerTool = Callable[[Optional[str]], List[SourceResult]]


@dataclass
class ResearchTools:
    web: WebSearch
    financials: TickerTool
    filings: TickerTool

    def run(self, source_type: str, task: str, ticker: Optional[str]) -> List[SourceResult]:
        if source_type == "web":
            return self.web(task)
        if source_type == "financials":
            return self.financials(ticker)
        if source_type == "filings":
            return self.filings(ticker)
        return [{"error": f"Unknown source type: {source_type}"}]


def default_tools(tavily_api_key: str, sec_user_agent: str) -> ResearchTools:
    """Live tools: Tavily web search, yfinance snapshots, SEC EDGAR filings."""
    from .financials import get_financials
    from .sec import get_sec_filings
    from .web import TavilyWebSearch

    return ResearchTools(
        web=TavilyWebSearch(tavily_api_key),
        financials=get_financials,
        filings=lambda ticker: get_sec_filings(ticker, sec_user_agent),
    )


def _has_error(result: Any) -> bool:
    """A tool result signals failure via an "error" key (on the dict or any list item)."""
    if isinstance(result, dict):
        return "error" in result
    if isinstance(result, list):
        return any(isinstance(item, dict) and "error" in item for item in result)
    return False


def _metered(name: str, tool: Callable, meter: "UsageMeter") -> Callable:
    def call(*args, **kwargs):
        started = time.perf_counter()
        try:
            result = tool(*args, **kwargs)
        except Exception:
            meter.record_tool(name, time.perf_counter() - started, error=True)
            raise
        meter.record_tool(name, time.perf_counter() - started, error=_has_error(result))
        return result

    return call


def meter_tools(tools: ResearchTools, meter: "UsageMeter") -> ResearchTools:
    """Same tools, each call recording name, latency and error into `meter`.

    Errors are raised exceptions (re-raised unchanged, so retries still work) or
    results carrying an "error" key.
    """
    return ResearchTools(
        web=_metered("web", tools.web, meter),
        financials=_metered("financials", tools.financials, meter),
        filings=_metered("filings", tools.filings, meter),
    )

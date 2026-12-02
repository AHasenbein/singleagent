"""Research stage: run every Planner task through its tool, and the Week 3
plain-language response written from those results."""

import json
import re
import time
from typing import Callable, List

from .llm import LLM
from .tools import ResearchTools
from .types import PlanTask, ResearchItem, SourceResult

RESPONSE_PROMPT_TEMPLATE = """
You are the response step in a single-agent business research workflow.

Answer the original question using only the research results supplied below.
Combine useful information from multiple Planner tasks. If a tool failed or a
planned area lacks useful information, say so briefly rather than inventing it.

This is still a Week 3 research response, not the final semester report.

Question:
{question}

Planner research results:
{research_text}
""".strip()


# Budgets enforced in code. Content beyond them is never sent to the model.
MAX_SOURCES_PER_TASK = 5
MAX_SOURCE_CHARS = 12_000  # per source result
MAX_RUN_SOURCE_CHARS = 120_000  # all source content in one run (extraction prompts)
# A source that would be cut below this is dropped instead of kept as a stub.
MIN_TRUNCATED_SOURCE_CHARS = 500

RETRY_DELAY_SECONDS = 1.0
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


def is_transient(error: Exception) -> bool:
    """Rate limits, 5xx responses, timeouts and connection drops are worth one retry."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        return status in TRANSIENT_HTTP_STATUSES
    # requests' ConnectionError/Timeout are OSError subclasses; so is TimeoutError.
    return isinstance(error, OSError)


def run_task(
    tools: ResearchTools, item: PlanTask, sleep: Callable[[float], None] = time.sleep
) -> List[SourceResult]:
    """Run one task; a tool failure becomes an error result instead of an exception."""
    def attempt() -> List[SourceResult]:
        return tools.run(item["source_type"], item["task"], item.get("ticker"))

    try:
        try:
            results = attempt()
        except Exception as error:
            if not is_transient(error):
                raise
            sleep(RETRY_DELAY_SECONDS)
            results = attempt()
    except Exception as error:
        return [{"error": f"{type(error).__name__}: {error}"}]
    return cap_sources(results)


def cap_sources(results: List[SourceResult], limit: int = MAX_SOURCES_PER_TASK) -> List[SourceResult]:
    """Keep every error entry and at most `limit` source results, in tool order."""
    kept, sources = [], 0
    for result in results or []:
        if isinstance(result, dict) and "error" not in result:
            if sources >= limit:
                continue
            sources += 1
        kept.append(result)
    return kept


_KEYWORD = re.compile(r"[a-z0-9]{4,}")


def _relevance(task: str, content: str) -> float:
    query = set(_KEYWORD.findall(str(task or "").lower()))
    if not query:
        return 0.0
    return len(query & set(_KEYWORD.findall(content.lower()))) / len(query)


def _truncate(text: str, limit: int) -> str:
    """Cut the tail (never the head, so offsets into the kept text stay valid),
    at a word boundary when one is near."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit * 0.8 else cut


def apply_source_budget(
    research_results: List[ResearchItem],
    max_total_chars: int = MAX_RUN_SOURCE_CHARS,
    max_source_chars: int = MAX_SOURCE_CHARS,
) -> List[ResearchItem]:
    """Fit all source content in the run's character budget.

    Each source is first capped at max_source_chars; then the most relevant
    sources (keyword overlap with their task) keep their content and the least
    relevant are truncated, or dropped if almost nothing would be left.
    Returns new items; tool results are not mutated.
    """
    items = [{**item, "results": [dict(r) if isinstance(r, dict) else r for r in item.get("results") or []]}
             for item in research_results]
    entries = []  # (rank key, item index, result)
    for item_index, item in enumerate(items):
        for position, result in enumerate(item["results"]):
            if not isinstance(result, dict) or "error" in result or not isinstance(result.get("content"), str):
                continue
            if len(result["content"]) > max_source_chars:
                result["content"] = _truncate(result["content"], max_source_chars)
                result["truncated"] = True
            entries.append(((-_relevance(item["task"], result["content"]), item_index, position), result))

    remaining = max_total_chars
    dropped = set()
    for _, result in sorted(entries, key=lambda entry: entry[0]):
        content = result["content"]
        if len(content) <= remaining:
            remaining -= len(content)
        elif remaining >= MIN_TRUNCATED_SOURCE_CHARS:
            result["content"] = _truncate(content, remaining)
            result["truncated"] = True
            remaining -= len(result["content"])
        else:
            dropped.add(id(result))
    for item in items:
        item["results"] = [r for r in item["results"] if id(r) not in dropped]
    return items


def run_research(
    plan: List[PlanTask], tools: ResearchTools, sleep: Callable[[float], None] = time.sleep
) -> List[ResearchItem]:
    """Execute the Planner's FULL plan; one failing tool does not abort the others.

    Sources are capped per task and the run's source content is fitted to the
    character budget before anything reaches a model prompt.
    """
    return apply_source_budget([
        {
            "task": item["task"],
            "source_type": item["source_type"],
            "ticker": item.get("ticker"),
            "results": run_task(tools, item, sleep),
        }
        for item in plan
    ])


def write_response(llm: LLM, question: str, research_results: List[ResearchItem]) -> str:
    prompt = RESPONSE_PROMPT_TEMPLATE.format(
        question=question,
        research_text=json.dumps(research_results, indent=2, default=str),
    )
    return llm.complete_text(prompt, temperature=0.3)

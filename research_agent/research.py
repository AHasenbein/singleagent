"""Research stage: run every Planner task through its tool, and the Week 3
plain-language response written from those results."""

import json
from typing import List

from .llm import LLM
from .tools import ResearchTools
from .types import PlanTask, ResearchItem

RESPONSE_PROMPT_TEMPLATE = """
You are the response step in a single-agent business research workflow.

Answer the original question using only the research results supplied below.
Keep the response concise and easy to scan: aim for 100-150 words, open with a
direct one-sentence takeaway, then give 3-5 short bullets with the most useful
findings. Combine related points instead of repeating details from each task.
Mention a source by its supplied title when useful, but never invent facts,
citations, numbers, or source details. If a tool failed or evidence is limited,
end with one short "Limitation:" sentence rather than guessing.

This is still a Week 3 research response, not the final semester report.

Question:
{question}

Planner research results:
{research_text}
""".strip()


def run_research(plan: List[PlanTask], tools: ResearchTools) -> List[ResearchItem]:
    """Execute the Planner's FULL plan with the appropriate research tool."""
    research_results = []
    for item in plan:
        ticker = item.get("ticker")
        research_results.append(
            {
                "task": item["task"],
                "source_type": item["source_type"],
                "ticker": ticker,
                "results": tools.run(item["source_type"], item["task"], ticker),
            }
        )
    return research_results


def write_response(llm: LLM, question: str, research_results: List[ResearchItem]) -> str:
    prompt = RESPONSE_PROMPT_TEMPLATE.format(
        question=question,
        research_text=json.dumps(research_results, indent=2, default=str),
    )
    return llm.complete_text(prompt, temperature=0.3)

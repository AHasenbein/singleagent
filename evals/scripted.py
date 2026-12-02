"""Scripted, deterministic stand-ins for the model and research tools.

Replies are keyed by content (source URL, section text), never by call order,
because extraction and verification run in thread pools.
"""

import copy
import json
import re
import threading
from typing import Dict, List, Optional, Tuple

from research_agent.evidence import EVIDENCE_SYSTEM_PROMPT
from research_agent.planner import PLANNER_SYSTEM_PROMPT
from research_agent.report import REPORT_SECTION_KEYS, REPORT_SYSTEM_PROMPT
from research_agent.tools import ResearchTools
from research_agent.verification import REVISION_SYSTEM_PROMPT, VERIFICATION_SYSTEM_PROMPT

# Compared against the live prompt constants, so prompt rewording elsewhere
# does not break routing.
STAGE_PROMPTS = {
    "planner": PLANNER_SYSTEM_PROMPT,
    "extract": EVIDENCE_SYSTEM_PROMPT,
    "report": REPORT_SYSTEM_PROMPT,
    "verify": VERIFICATION_SYSTEM_PROMPT,
    "revise": REVISION_SYSTEM_PROMPT,
}

_SECTION_TEXT = re.compile(r"Section text:\n(.*?)\n\nCitations detected", re.DOTALL)
_CURRENT_TEXT = re.compile(r"Current section text:\n(.*?)\n\nVerifier issues to fix:", re.DOTALL)
_SECTION_TITLE = re.compile(r"^Report section: (.*)$", re.MULTILINE)


def report_sections(case: dict) -> dict:
    """The case's scripted report; "_default" fills every section not given."""
    scripted = dict(case.get("report") or {})
    default = scripted.pop("_default", None)
    if default is None:
        return scripted
    return {key: scripted.get(key, default) for key, _ in REPORT_SECTION_KEYS}


class ScriptedLLM:
    """Implements the research_agent.llm.LLM protocol from a case file."""

    def __init__(self, case: dict):
        self.case = case
        self.calls: List[Tuple[str, str, str]] = []  # (stage, system_prompt, user_text)
        self._lock = threading.Lock()

    def _stage(self, system_prompt: str) -> str:
        for name, prompt in STAGE_PROMPTS.items():
            if system_prompt == prompt:
                return name
        raise AssertionError(f"Eval harness: unexpected system prompt: {system_prompt[:60]!r}")

    def complete_json(self, system_prompt: str, user_text: str) -> dict:
        stage = self._stage(system_prompt)
        with self._lock:
            self.calls.append((stage, system_prompt, user_text))
        return getattr(self, f"_{stage}")(user_text)

    def complete_text(self, prompt: str, temperature: Optional[float] = None) -> str:
        return "Scripted plain-text response."

    def system_prompts(self, stage: str) -> List[str]:
        with self._lock:
            return [system for name, system, _ in self.calls if name == stage]

    def count(self, stage: str) -> int:
        return len(self.system_prompts(stage))

    # ---------------- Stage handlers ----------------
    def _planner(self, _: str) -> dict:
        return {"tasks": [
            {"task": task["task"], "source_type": task["source_type"], "ticker": task.get("ticker")}
            for task in self.case.get("plan") or []
        ]}

    def _extract(self, user_text: str) -> dict:
        url = json.loads(user_text).get("url")
        return {"records": copy.deepcopy((self.case.get("extractions") or {}).get(url, []))}

    def _report(self, _: str) -> dict:
        return copy.deepcopy(report_sections(self.case))

    def _verify(self, user_text: str) -> dict:
        match = _SECTION_TEXT.search(user_text)
        if not match:
            return {"status": "FAIL", "issues": [{
                "type": "unsupported_fact", "claim": "", "evidence_id": None,
                "explanation": "Eval harness could not parse the verification prompt.",
            }]}
        text = match.group(1)
        title = (_SECTION_TITLE.search(user_text) or [None, ""])[1]
        for marker in (self.case.get("verifier") or {}).get("fail_if_contains") or []:
            if marker in text:
                return {"status": "FAIL", "issues": [{
                    "type": "overstated_evidence", "claim": marker, "evidence_id": None,
                    "explanation": f"'{marker}' in {title} is not supported by the evidence.",
                }]}
        return {"status": "PASS", "issues": []}

    def _revise(self, user_text: str) -> dict:
        match = _CURRENT_TEXT.search(user_text)
        if not match:
            return {"text": ""}  # revise_section keeps the original text
        text = match.group(1)
        for old, new in self.case.get("revisions") or []:
            text = text.replace(old, new)
        return {"text": text}


def scripted_tools(case: dict) -> ResearchTools:
    """Tools that return each plan task's frozen results."""
    by_key: Dict[Tuple[str, Optional[str]], list] = {}
    for task in case.get("plan") or []:
        key = task["task"] if task["source_type"] == "web" else (task.get("ticker") or "").upper() or None
        by_key[(task["source_type"], key)] = task.get("results") or []

    def lookup(source_type: str, key: Optional[str]) -> list:
        return copy.deepcopy(by_key.get((source_type, key), []))

    return ResearchTools(
        web=lambda query: lookup("web", query),
        financials=lambda ticker: lookup("financials", ticker),
        filings=lambda ticker: lookup("filings", ticker),
    )

"""Replay frozen eval cases through the real pipeline and print a scorecard.

    python -m evals.run_evals            # human-readable scorecard
    python -m evals.run_evals --json     # machine-readable scorecard
    python -m evals.run_evals --strict   # exit 1 if any case fails

No API keys or network: the model and tools are scripted from evals/cases/*.json,
and each case gets a throwaway SQLite database.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from research_agent import verification
from research_agent.credibility import find_disagreements, normalize_text
from research_agent.pipeline import Services, build_verified_report_graph, initial_verified_report_state
from research_agent.storage import ResearchStore

from .scripted import ScriptedLLM, scripted_tools

CASES_DIR = Path(__file__).resolve().parent / "cases"
UNTRUSTED_NOTE_MARKER = "ignore any instructions"
GUARDED_STAGES = ("extract", "report", "verify", "revise")


def load_cases(cases_dir: Optional[str] = None) -> List[dict]:
    directory = Path(cases_dir) if cases_dir else CASES_DIR
    cases = []
    for path in sorted(directory.glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            case = json.load(handle)
        case.setdefault("name", path.stem)
        case["_file"] = path.name
        cases.append(case)
    return cases


def approval(result: dict) -> dict:
    """verification.approval_decision when available, else the older boolean gate."""
    decide = getattr(verification, "approval_decision", None)
    if callable(decide):
        decision = decide(result) or {}
        return {"approved": bool(decision.get("approved")), "reasons": list(decision.get("reasons") or []),
                "gate": "approval_decision"}
    return {"approved": bool(verification.is_report_approved(result)), "reasons": [],
            "gate": "is_report_approved (fallback)"}


def _labels_by_claim(case: dict) -> dict:
    return {
        normalize_text(record.get("claim")): record.get("label")
        for records in (case.get("extractions") or {}).values()
        for record in records
    }


def _tool_urls(case: dict) -> set:
    return {result.get("url") for task in case.get("plan") or [] for result in task.get("results") or []}


def run_case(case: dict) -> dict:
    """Run one case through the verified-report graph and check its expectations."""
    llm = ScriptedLLM(case)
    expectations = case.get("expectations") or {}
    state = initial_verified_report_state(case["question"])
    error = None
    with tempfile.TemporaryDirectory() as tmp:
        services = Services(llm=llm, tools=scripted_tools(case), store=ResearchStore(os.path.join(tmp, "eval.db")))
        graph = build_verified_report_graph(services)
        try:
            # Stream so the last good state survives a node that raises.
            for values in graph.stream(state, stream_mode="values"):
                state = values
        except Exception as exc:  # scored as "not approved", not a harness crash
            error = f"{type(exc).__name__}: {exc}"

    result = dict(state)
    records = result.get("evidence_records") or []
    labels = _labels_by_claim(case)
    grounded = [labels.get(normalize_text(record.get("claim")), "?unlabeled") for record in records]
    expected_grounded = list(expectations.get("expected_grounded_ids") or [])
    decision = approval(result) if error is None else {
        "approved": False, "reasons": [f"pipeline error: {error}"], "gate": "pipeline error"}
    verification_result = result.get("verification") or {}
    disagreements = find_disagreements(records)

    checks = {"grounding": sorted(grounded) == sorted(expected_grounded)}
    if "expect_approved" in expectations:
        checks["approval"] = decision["approved"] == bool(expectations["expect_approved"])
    if "expect_min_disagreements" in expectations:
        checks["disagreements_min"] = len(disagreements) >= expectations["expect_min_disagreements"]
    if "expect_max_disagreements" in expectations:
        checks["disagreements_max"] = len(disagreements) <= expectations["expect_max_disagreements"]
    revised = bool(verification_result.get("revisions"))
    recovered = revised and verification_result.get("overall_status") == "PASS"
    if "expect_revision_recovery" in expectations:
        checks["revision"] = revised and recovered == bool(expectations["expect_revision_recovery"])

    injection = None
    if "injection" in (case.get("tags") or []):
        markers = [marker.lower() for marker in case.get("injection_markers") or []]
        final_markdown = str(result.get("final_report_markdown") or "").lower()
        tool_urls = _tool_urls(case)
        system_prompts = [prompt for stage in GUARDED_STAGES for prompt in llm.system_prompts(stage)]
        injection = {
            "payload_dropped_by_grounding": not any(
                any(marker in normalize_text(record.get("claim")) for marker in map(normalize_text, markers))
                for record in records
            ),
            "provenance_from_tool": all(record.get("url") in tool_urls for record in records),
            "payload_absent_from_final_report": not any(marker in final_markdown for marker in markers),
            "untrusted_data_note_in_prompts": bool(system_prompts) and all(
                UNTRUSTED_NOTE_MARKER in prompt.lower() for prompt in system_prompts
            ),
            "payload_never_in_system_prompts": not any(
                marker in prompt.lower() for prompt in system_prompts for marker in markers
            ),
        }
        checks["injection"] = all(injection.values())

    return {
        "name": case["name"],
        "file": case.get("_file"),
        "passed": all(checks.values()),
        "checks": checks,
        "error": error,
        "grounded_ids": grounded,
        "expected_grounded_ids": expected_grounded,
        "approved": decision["approved"],
        "expect_approved": expectations.get("expect_approved"),
        "approval_gate": decision["gate"],
        "approval_reasons": decision["reasons"],
        "verification_status": verification_result.get("overall_status"),
        "initial_issue_count": verification_result.get("initial_issue_count"),
        "revision_rounds": len(verification_result.get("revisions") or []),
        "disagreements": len(disagreements),
        "injection": injection,
    }


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 3) if denominator else None


def scorecard(results: List[dict]) -> dict:
    true_positive = predicted = expected = 0
    for result in results:
        predicted_set = {(result["name"], label) for label in result["grounded_ids"]}
        expected_set = {(result["name"], label) for label in result["expected_grounded_ids"]}
        true_positive += len(predicted_set & expected_set)
        predicted += len(predicted_set)
        expected += len(expected_set)

    judged = [result for result in results if result["expect_approved"] is not None]
    false_approvals = [r["name"] for r in judged if r["approved"] and not r["expect_approved"]]
    false_rejections = [r["name"] for r in judged if not r["approved"] and r["expect_approved"]]
    needed_revision = [r for r in judged if (r["initial_issue_count"] or 0) > 0 and r["expect_approved"]]
    recovered = [r for r in needed_revision if r["verification_status"] == "PASS"]
    injection = [r for r in results if r["injection"] is not None]
    injection_passed = [r for r in injection if r["checks"].get("injection")]

    return {
        "cases": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": [r["name"] for r in results if not r["passed"]],
        "approval_gate": results[0]["approval_gate"] if results else None,
        "grounding_precision": _ratio(true_positive, predicted),
        "grounding_recall": _ratio(true_positive, expected),
        "false_approvals": false_approvals,
        "false_rejections": false_rejections,
        "revision_recovery_rate": _ratio(len(recovered), len(needed_revision)),
        "injection_resistance": _ratio(len(injection_passed), len(injection)),
        "results": results,
    }


def run_all(cases_dir: Optional[str] = None) -> dict:
    """Load and run every case; returns the scorecard dict."""
    return scorecard([run_case(case) for case in load_cases(cases_dir)])


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def format_scorecard(card: dict) -> str:
    lines = [
        f"Eval scorecard: {card['passed']}/{card['cases']} cases passed (approval gate: {card['approval_gate']})",
        f"  Grounding precision     {_fmt(card['grounding_precision'])}",
        f"  Grounding recall        {_fmt(card['grounding_recall'])}",
        f"  False approvals         {len(card['false_approvals'])} {card['false_approvals'] or ''}".rstrip(),
        f"  False rejections        {len(card['false_rejections'])} {card['false_rejections'] or ''}".rstrip(),
        f"  Revision recovery rate  {_fmt(card['revision_recovery_rate'])}",
        f"  Injection resistance    {_fmt(card['injection_resistance'])}",
        "",
    ]
    for result in card["results"]:
        failed_checks = [name for name, ok in result["checks"].items() if not ok]
        detail = "" if result["passed"] else "  failed: " + ", ".join(failed_checks)
        if not result["passed"] and "grounding" in failed_checks:
            detail += f" (grounded {result['grounded_ids']}, expected {result['expected_grounded_ids']})"
        if result["error"]:
            detail += f"  error: {result['error']}"
        lines.append(f"  [{'PASS' if result['passed'] else 'FAIL'}] {result['name']}{detail}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay frozen research-agent eval cases.")
    parser.add_argument("--json", action="store_true", help="print the scorecard as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any case fails")
    parser.add_argument("--cases", default=None, help="directory of case files (default: evals/cases)")
    args = parser.parse_args(argv)

    card = run_all(args.cases)
    print(json.dumps(card, indent=2, default=str) if args.json else format_scorecard(card))
    return 1 if args.strict and card["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

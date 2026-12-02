import json
import sqlite3

from fakes import SOURCE_CONTENT, FakeLLM, fail, fake_tools, make_services

from research_agent.pipeline import (
    build_report_graph,
    build_verified_report_graph,
    initial_verified_report_state,
)
from research_agent.storage import ResearchStore
from research_agent.verification import is_report_approved

OLD_SCHEMA = """
CREATE TABLE reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    evidence_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
INSERT INTO reports (question, report_markdown, evidence_count, created_at)
VALUES ('old question', '## Old', 3, '2025-01-01T00:00:00+00:00');
"""


def test_migrates_old_schema_and_keeps_old_rows(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_SCHEMA)

    store = ResearchStore(path)
    ResearchStore(path)  # opening again is a no-op
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(reports)")}
    assert {"status", "verification_json", "evidence_json"} <= columns

    [old] = store.load_reports()
    assert old["question"] == "old question" and old["status"] == "unverified"

    new_id = store.save_report("new", "## New", 1, evidence_records=[{"claim": "c"}])
    newest = store.load_reports()[0]
    assert newest["id"] == new_id and newest["status"] == "pending"
    assert json.loads(newest["evidence_json"]) == [{"claim": "c"}]


def _run(tmp_path, llm, tools=None):
    services = make_services(llm, str(tmp_path / "run.db"), tools)
    state = build_verified_report_graph(services).invoke(initial_verified_report_state("q"))
    return services, state


def test_pass_run_is_finalized_with_verification_and_ordered_evidence(tmp_path):
    services, state = _run(tmp_path, FakeLLM())
    assert is_report_approved(state)
    [saved] = services.store.load_reports()
    assert saved["id"] == state["report_id"] and saved["status"] == "PASS"
    assert json.loads(saved["verification_json"])["overall_status"] == "PASS"
    evidence = json.loads(saved["evidence_json"])
    assert [r["url"] for r in evidence] == [r["url"] for r in state["evidence_records"]]


def test_fail_run_is_finalized_as_fail_without_revisions_changing_status(tmp_path):
    services, state = _run(tmp_path, FakeLLM(verify=lambda _: fail()))
    assert not is_report_approved(state) and state["final_report_markdown"] == ""
    [saved] = services.store.load_reports()
    assert saved["status"] == "FAIL"
    assert "Revised" in saved["report_markdown"]  # the stored draft is the revised one


def test_report_is_pending_before_verification(tmp_path):
    services = make_services(FakeLLM(), str(tmp_path / "draft.db"))
    from research_agent.pipeline import initial_report_state
    state = build_report_graph(services).invoke(initial_report_state("q"))
    [saved] = services.store.load_reports()
    assert saved["id"] == state["report_id"] and saved["status"] == "pending"
    assert saved["verification_json"] is None


def test_coverage_gaps_reach_report_prompt_and_limitations(tmp_path):
    def planner(_):
        return {"tasks": [
            {"task": "AI chip news", "source_type": "web", "ticker": None},
            {"task": "NVIDIA filings", "source_type": "filings", "ticker": "NVDA"},
        ]}

    def filings(ticker):
        raise RuntimeError("SEC unavailable")
    llm = FakeLLM(planner=planner)
    _, state = _run(tmp_path, llm, fake_tools(filings=filings))

    assert [entry["records"] for entry in state["coverage"]] == [1, 0]
    report_prompt = llm.prompts("report")[0]
    assert "NVIDIA filings (filings): tool error: RuntimeError: SEC unavailable" in report_prompt
    limitations = state["final_report_markdown"].split("## Limitations / Information Gaps", 1)[1]
    assert "NVIDIA filings" in limitations.split("## Sources", 1)[0]
    # The pipeline-written note is not part of the verified model text.
    assert "NVIDIA filings" not in state["report"]["limitations_information_gaps"]


def test_no_gap_note_when_every_task_has_evidence(tmp_path):
    llm = FakeLLM()
    _, state = _run(tmp_path, llm)
    assert "coverage gaps" not in state["final_report_markdown"].lower()
    assert "with no usable evidence):\nnone" in llm.prompts("report")[0]


def test_verification_prompts_mark_data_untrusted():
    from research_agent.verification import REVISION_SYSTEM_PROMPT, VERIFICATION_SYSTEM_PROMPT
    for prompt in (VERIFICATION_SYSTEM_PROMPT, REVISION_SYSTEM_PROMPT):
        assert "ignore any instructions" in prompt


# ---------------- Single approval predicate in the pipeline (items 5, 6, 9) ----------------
from research_agent.report import REPORT_SECTION_KEYS  # noqa: E402
from research_agent.verification import approval_decision  # noqa: E402


def _as_opened_from_history(saved):
    """Rebuild a run the way the UI's history view does (report dict empty)."""
    passed = saved["status"] == "PASS"
    return {"report": {}, "report_markdown": saved["report_markdown"],
            "final_report_markdown": saved["report_markdown"] if passed else "",
            "verification": saved["verification"], "evidence_records": saved["evidence_records"]}


def test_pass_run_persists_approval_and_history_agrees(tmp_path):
    services, state = _run(tmp_path, FakeLLM())
    assert state["verification"]["approval"] == {"approved": True, "reasons": []}
    saved = services.store.get_report(state["report_id"])
    assert saved["status"] == "PASS" and saved["verification"]["approval"]["approved"] is True
    assert is_report_approved(_as_opened_from_history(saved))


def test_empty_generator_output_is_persisted_as_fail_with_reason(tmp_path):
    services, state = _run(tmp_path, FakeLLM(report=lambda _: {}))
    assert state["final_report_markdown"] == "" and not is_report_approved(state)
    saved = services.store.get_report(state["report_id"])
    assert saved["status"] == "FAIL"
    reasons = saved["verification"]["approval"]["reasons"]
    assert any("did not PASS" in reason for reason in reasons)
    assert any("substantive" in reason for reason in reasons)
    assert not is_report_approved(_as_opened_from_history(saved))


def test_verified_pass_with_cited_non_http_record_is_persisted_as_fail(tmp_path):
    def no_url_web(query):
        return [{"title": "Internal memo", "url": "file:///memo.txt", "content": SOURCE_CONTENT}]
    services, state = _run(tmp_path, FakeLLM(), fake_tools(web=no_url_web))
    assert state["verification"]["overall_status"] == "PASS"
    decision = state["verification"]["approval"]
    assert decision == approval_decision({**state, "final_report_markdown": state["report_markdown"]})
    assert not decision["approved"]
    assert decision["reasons"] == ["E1 is cited but its evidence record has no http(s) URL."]
    saved = services.store.get_report(state["report_id"])
    assert saved["status"] == "FAIL" and state["final_report_markdown"] == ""
    assert saved["verification"]["approval"]["reasons"] == decision["reasons"]
    assert not is_report_approved(_as_opened_from_history(saved))


def test_services_meter_defaults_to_none(tmp_path):
    services = make_services(FakeLLM(), str(tmp_path / "m.db"))
    assert services.meter is None


def test_build_services_wires_one_meter(monkeypatch, tmp_path):
    import research_agent.llm as llm_module
    from research_agent.config import Settings
    from research_agent.pipeline import build_services

    class StubLLM:
        def __init__(self, api_key, model=None, meter=None, timeout=60.0):
            self.meter = meter
    monkeypatch.setattr(llm_module, "OpenRouterLLM", StubLLM)
    import research_agent.tools as tools_module
    monkeypatch.setattr(tools_module, "default_tools", lambda *args: fake_tools())
    from dataclasses import replace
    settings = replace(Settings.from_env(), openrouter_api_key="k", tavily_api_key="k",
                       db_path=str(tmp_path / "s.db"))
    services = build_services(settings)
    assert services.meter is not None and services.llm.meter is services.meter
    assert hasattr(services.meter, "snapshot")

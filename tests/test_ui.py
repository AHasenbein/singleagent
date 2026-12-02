"""Streamlit AppTest of the research desk with fake services (no network)."""

from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeLLM, fail, make_services
from streamlit.testing.v1 import AppTest

import research_agent.pipeline as pipeline

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")
QUESTION = "How is NVIDIA positioning itself against AMD in the AI chip market?"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Returns start(llm, run=True) -> AppTest, optionally after a research run."""
    def start(llm, run=True):
        st.cache_resource.clear()  # cached services/graph would otherwise leak between tests
        monkeypatch.setattr(pipeline, "build_services", lambda settings: make_services(llm, str(tmp_path / "ui.db")))
        at = AppTest.from_file(APP, default_timeout=30).run()
        assert not at.exception, at.exception
        if run:
            at.text_area(key="question").input(QUESTION).run()
            at.button(key="run").click().run()
            assert not at.exception, at.exception
            at = wait_for_job(at)
        return at
    yield start
    st.cache_resource.clear()


def wait_for_job(at, timeout=20.0):
    """Rerun the page (as its 1s fragment would) until the background run settles."""
    import time as _time

    deadline = _time.time() + timeout
    while _time.time() < deadline:
        status = at.session_state["job_status"] if "job_status" in at.session_state else "idle"
        if status != "running":
            at.run()  # one more pass so a finished run opens (or an error renders)
            assert not at.exception, at.exception
            return at
        _time.sleep(0.1)
        at.run()
        assert not at.exception, at.exception
    raise AssertionError("background research run did not finish")


def _ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


def _markdown(at):
    return [m.value for m in at.markdown]


def _downloads(at):
    return at.get("download_button")


def _status(at):
    return " ".join(m for m in _markdown(at) if 'class="report-status"' in m)


def test_landing_has_blank_question_and_disabled_run(app):
    at = app(FakeLLM(), run=False)
    assert at.text_area(key="question").value == ""
    assert at.button(key="run").disabled
    assert any("New research" in m for m in _markdown(at))


def test_pass_shows_report_downloads_and_linked_citations(app):
    at = app(FakeLLM())
    assert "PASS" in _status(at)
    assert len(_downloads(at)) == 4  # markdown, csv, printable html, json bundle
    md = _markdown(at)
    assert any("Executive Summary" in m for m in md)
    # [E1] is a link to the source; the reference list moved to the Sources tab
    assert any("[[E1]](<https://" in m for m in md)
    assert not any("## Sources / References" in m for m in md)


def test_fail_has_no_download_and_draft_is_hidden(app):
    at = app(FakeLLM(verify=lambda _: fail()))
    assert "FAIL" in _status(at) and len(_downloads(at)) == 0
    assert any("Unapproved draft" in e.label for e in at.expander)


def test_citation_inspector_shows_passage_and_outcome(app):
    at = app(FakeLLM())
    at.selectbox(key="report_inspect").select("E1").run()
    assert not at.exception, at.exception
    inspector = [m for m in _markdown(at) if 'class="inspector"' in m]
    assert inspector and "record data center revenue" in inspector[0]
    assert "No verifier issues" in inspector[0]


def test_followups_accumulate_and_survive_reruns(app):
    at = app(FakeLLM())
    _ask(at, "What drove revenue?")
    _ask(at, "And what about margins?")
    md = _markdown(at)
    assert any("What drove revenue?" in m for m in md)
    assert any("And what about margins?" in m for m in md)
    assert sum("Revenue hit a record" in m for m in md) == 2
    assert any("Executive Summary" in m for m in md), "report lost after rerun"


def test_followup_thread_is_saved_with_the_report(app):
    at = app(FakeLLM())
    _ask(at, "What drove revenue?")
    at = app(FakeLLM(), run=False)  # fresh session, same database
    [button] = [b for b in at.button if b.key and b.key.startswith("history_")]
    button.click().run()
    assert not at.exception, at.exception
    assert any("What drove revenue?" in m for m in _markdown(at))


def test_unsupported_followup_is_hidden(app):
    llm = FakeLLM()
    at = app(llm)
    llm.handlers["answer"] = lambda _: {"answer": "Invented claim [E99].", "cited_ids": ["E99"]}
    _ask(at, "Something unsupported?")
    assert not any("Invented claim" in m for m in _markdown(at))
    assert any("Could not produce a supported answer" in e.value for e in at.error)


def test_changed_question_flags_stale_report(app):
    at = app(FakeLLM())
    assert not any("earlier question" in w.value for w in at.warning)
    at.text_area(key="question").input("A completely different question").run()
    assert any("earlier question" in w.value for w in at.warning)


def test_history_reopens_saved_report(app):
    at = app(FakeLLM())
    history = [b for b in at.button if b.key and b.key.startswith("history_")]
    assert len(history) == 1 and "PASS" in history[0].label

    at = app(FakeLLM(), run=False)  # fresh session, same database
    assert not _status(at)
    [button] = [b for b in at.button if b.key and b.key.startswith("history_")]
    button.click().run()
    assert not at.exception, at.exception
    assert "PASS" in _status(at) and len(_downloads(at)) == 4
    assert any("Report #" in m for m in _markdown(at))
    assert any("[[E1]](<https://" in m for m in _markdown(at))


def test_example_fills_question(app):
    at = app(FakeLLM(), run=False)
    at.button(key="example_1").click().run()
    assert at.text_area(key="question").value.startswith("What are the main risks to Tesla")


def test_evidence_table_links_sources_and_escapes_html(app):
    def extract(_):
        return {"records": [{
            "claim": "<script>alert(1)</script> NVIDIA had record data center revenue.",
            "source": "x", "url": "x", "source_type": "web",
            "evidence": "NVIDIA reported record data center revenue of 30 billion dollars in the quarter.",
            "confidence": "high",
        }]}
    at = app(FakeLLM(extract=extract))
    tables = [m for m in _markdown(at) if 'class="data-table"' in m]
    assert tables, "evidence table missing"
    assert any('href="https://' in m for m in tables)
    assert not any("<script>" in m for m in tables)


def test_run_cost_tab_renders_stage_timings(app):
    at = app(FakeLLM())
    # Every run records per-stage timings; token columns are zero without a live meter.
    assert any("Model calls" in m and "Verify" in m for m in _markdown(at))


def test_pipeline_stages_and_progress_stay_visible_after_run(app):
    at = app(FakeLLM())
    stages = [m for m in _markdown(at) if 'class="workflow-progress-steps"' in m]
    assert stages and stages[0].count("is-complete") == 5
    assert any(p.value == 100 for p in at.get("progress"))


def test_slow_stage_keeps_ticking_and_completes(app):
    """A stage slower than the 0.5s redraw tick exercises the timer loop."""
    import time as _time

    def slow_plan(_):
        _time.sleep(1.3)
        return {"tasks": [{"task": "AI chip revenue", "source_type": "web", "ticker": None}]}

    at = app(FakeLLM(planner=slow_plan))
    assert "PASS" in _status(at)
    stages = [m for m in _markdown(at) if 'class="workflow-progress-steps"' in m]
    assert stages and stages[0].count("is-complete") == 5


def test_pipeline_error_on_worker_thread_is_reported(app):
    def broken_plan(_):
        raise RuntimeError("planner exploded")

    at = app(FakeLLM(planner=broken_plan))
    assert any("planner exploded" in e.value or "Research stopped" in e.value for e in at.error)


def test_browse_previous_report_while_new_run_continues(app):
    import time as _time

    llm = FakeLLM()
    at = app(llm)  # report #1 exists

    def slow_plan(_):
        _time.sleep(1.5)
        return {"tasks": [{"task": "AI chip revenue", "source_type": "web", "ticker": None}]}

    llm.handlers["planner"] = slow_plan
    at.text_area(key="question").input("A second question about AMD").run()
    at.button(key="run").click().run()
    assert at.session_state["job_status"] == "running"
    assert at.button(key="run").disabled  # one run at a time

    # Open the earlier report while the new run is still going.
    at.button(key="history_1").click().run()
    assert not at.exception, at.exception
    assert any("Researching" in m for m in _markdown(at)), "live panel should stay visible"
    assert any(QUESTION in m for m in _markdown(at)), "the earlier report should be open"

    at = wait_for_job(at)
    # The user was browsing, so the finished run waits for them instead of replacing the view.
    assert any(QUESTION in m for m in _markdown(at)), "finished run must not replace the open report"
    assert at.button(key="open_job"), "user gets an Open button instead"
    at.button(key="open_job").click().run()
    assert not at.exception, at.exception
    assert any("A second question about AMD" in m for m in _markdown(at))
    assert at.session_state["job_status"] == "idle"

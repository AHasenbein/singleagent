import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from research_agent.config import Settings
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


def _store(tmp_path, name="s.db"):
    return ResearchStore(str(tmp_path / name))


def test_workspaces_are_isolated(tmp_path):
    default = _store(tmp_path)
    alpha = default.for_workspace("alpha")
    beta = ResearchStore(default.db_path, workspace="beta")

    d_id = default.save_report("default q", "## D", 1)
    a_id = alpha.save_report("alpha q", "## A", 2)

    assert [r["id"] for r in default.list_reports()] == [d_id]
    assert [r["id"] for r in alpha.list_reports()] == [a_id]
    assert beta.list_reports() == [] and beta.load_reports() == []
    assert [r["id"] for r in alpha.load_reports()] == [a_id]
    assert default.count_reports() == 1 and alpha.count_reports() == 1 and beta.count_reports() == 0

    assert alpha.get_report(a_id)["question"] == "alpha q"
    assert alpha.get_report(d_id) is None
    assert default.get_report(a_id) is None

    # Mutators are scoped too: another workspace cannot overwrite the report.
    beta.update_report(a_id, "## hijacked")
    beta.finalize_report(a_id, "## hijacked", "PASS", {}, [])
    assert alpha.get_report(a_id)["report_markdown"] == "## A"


def test_migrates_db_without_workspace_column(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_SCHEMA)

    store = ResearchStore(path)
    ResearchStore(path)  # idempotent
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(reports)")}
    assert {"workspace", "status", "verification_json", "evidence_json"} <= columns

    [old] = store.list_reports()
    assert old["question"] == "old question" and old["status"] == "unverified"
    assert store.get_report(old["id"])["workspace"] == "default"
    other = store.for_workspace("x")
    assert other.list_reports() == [] and other.get_report(old["id"]) is None


def test_run_metrics_round_trip(tmp_path):
    store = _store(tmp_path)
    report_id = store.save_report("q", "## R", 1)
    assert store.get_run_metrics(report_id) is None

    metrics = {"llm_calls": 4, "prompt_tokens": 1200, "tools_by_name": {"web": 2}, "seconds": 3.5}
    store.save_run_metrics(report_id, metrics)
    assert store.get_run_metrics(report_id) == metrics
    store.save_run_metrics(report_id, {"llm_calls": 5})
    assert store.get_run_metrics(report_id) == {"llm_calls": 5}

    other = store.for_workspace("other")
    assert other.get_run_metrics(report_id) is None
    with pytest.raises(KeyError):
        other.save_run_metrics(report_id, {"llm_calls": 1})


def test_followup_thread_round_trip_and_replace(tmp_path):
    store = _store(tmp_path)
    report_id = store.save_report("q", "## R", 1)
    assert store.load_followup_thread(report_id) == {"followups": [], "evidence_records": []}

    followups = [{"question": "why?", "answer": "Because [E1].", "supported": True}]
    evidence = [{"claim": "c1", "url": "https://example.com/1"}]
    store.save_followup_thread(report_id, followups, evidence)
    assert store.load_followup_thread(report_id) == {"followups": followups, "evidence_records": evidence}

    longer = followups + [{"question": "and margins?", "answer": "Unknown.", "supported": False}]
    store.save_followup_thread(report_id, longer, evidence * 2)
    thread = store.load_followup_thread(report_id)
    assert thread["followups"] == longer and len(thread["evidence_records"]) == 2

    assert store.for_workspace("x").load_followup_thread(report_id) == {
        "followups": [], "evidence_records": []}


def test_stale_pending_becomes_interrupted(tmp_path):
    store = _store(tmp_path)
    stale = store.save_report("stale", "## S", 1, status="pending")
    fresh = store.save_report("fresh", "## F", 1, status="pending")
    done = store.save_report("done", "## D", 1, status="PASS")
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE reports SET created_at = ? WHERE id IN (?, ?)", (old, stale, done))

    assert store.mark_stale_pending(older_than_minutes=30) == 1
    assert store.get_report(stale)["status"] == "interrupted"
    assert store.get_report(fresh)["status"] == "pending"
    assert store.get_report(done)["status"] == "PASS"
    statuses = {r["id"]: r["status"] for r in store.list_reports()}
    assert statuses[stale] == "interrupted"
    assert store.mark_stale_pending(older_than_minutes=30) == 0


def test_update_report_resets_approval(tmp_path):
    store = _store(tmp_path)
    body = "## Key Findings\n\nRevenue reached a record in the quarter [E1]."
    report_id = store.save_report("q", body, 1)
    evidence = [{"claim": "c", "url": "https://example.com/c"}]
    store.finalize_report(report_id, body, "PASS", {"overall_status": "PASS"}, evidence)
    approved = store.get_report(report_id)
    assert approved["status"] == "PASS"
    assert is_report_approved({**approved, "final_report_markdown": approved["report_markdown"]})

    store.update_report(report_id, "## Edited")
    edited = store.get_report(report_id)
    assert edited["report_markdown"] == "## Edited"
    assert edited["status"] == "pending"
    assert edited["verification"] == {} and edited["verification_json"] is None
    assert edited["evidence_records"] == evidence
    assert not is_report_approved({**edited, "final_report_markdown": edited["report_markdown"]})


def test_list_reports_query_filter(tmp_path):
    store = _store(tmp_path)
    nvda = store.save_report("NVIDIA data center outlook", "## N", 1)
    store.save_report("AMD margins", "## A", 1)
    pct = store.save_report("Did 50% of revenue come from AI?", "## P", 1)

    assert [r["id"] for r in store.list_reports(20, "nvidia")] == [nvda]
    assert [r["id"] for r in store.list_reports(query="50%")] == [pct]
    assert store.list_reports(query="_") == []  # not a LIKE wildcard
    assert len(store.list_reports(20, "  ")) == 3
    assert len(store.list_reports(2)) == 2  # positional limit still works


def test_settings_workspace_privacy_and_prices(monkeypatch):
    for name in ("RESEARCH_WORKSPACE", "RESEARCH_PRIVATE_SESSIONS",
                 "LLM_INPUT_PRICE_PER_M", "LLM_OUTPUT_PRICE_PER_M"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.workspace == "default" and settings.private_sessions is False
    assert settings.llm_input_price_per_m == 0.12 and settings.llm_output_price_per_m == 0.17

    monkeypatch.setenv("RESEARCH_WORKSPACE", "team-a")
    monkeypatch.setenv("RESEARCH_PRIVATE_SESSIONS", "true")
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_M", "0.5")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_M", "not-a-number")
    settings = Settings.from_env()
    assert settings.workspace == "team-a" and settings.private_sessions is True
    assert settings.llm_input_price_per_m == 0.5 and settings.llm_output_price_per_m == 0.17

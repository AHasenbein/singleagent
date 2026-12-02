from research_agent.compare import compare_reports


def rec(claim, url):
    return {"claim": claim, "url": url, "source": "S", "evidence": claim}


def report(records, markdown, status="PASS"):
    return {"id": 1, "question": "q", "status": status, "report_markdown": markdown,
            "evidence_records": records, "created_at": "2026-01-01T00:00:00+00:00"}


OLD_MD = """## Executive Summary

NVIDIA revenue hit a record [E1].

## Key Findings

- Gaming was flat [E2].

## Sources / References

- [E1] S — https://a.com/1
"""


def test_matches_by_claim_and_url_not_position():
    old = report([
        rec("NVIDIA reported record data center revenue", "https://a.com/1"),
        rec("Gaming revenue was flat year over year", "https://b.com/2"),
        rec("AMD launched a new accelerator", "https://c.com/3"),
    ], OLD_MD, status="FAIL")
    new = report([
        rec("Intel cut its dividend", "https://d.com/4"),
        rec("Gaming revenue was flat year over year", "https://b.com/2"),
        rec("NVIDIA reported record data center revenue of 30 billion dollars", "https://a.com/1"),
    ], OLD_MD.replace("[E1]", "[E3]").replace("[E2]", "[E2, E1]"))

    diff = compare_reports(old, new)
    assert diff["unchanged_count"] == 1
    assert len(diff["changed"]) == 1
    change = diff["changed"][0]
    assert change["old_id"] == "E1" and change["new_id"] == "E3"
    assert "30 billion" in change["new_claim"] and "30 billion" not in change["old_claim"]
    assert [item["claim"] for item in diff["added"]] == ["Intel cut its dividend"]
    assert diff["added"][0]["id"] == "E1"
    assert [item["claim"] for item in diff["removed"]] == ["AMD launched a new accelerator"]
    assert diff["sources_added"] == ["https://d.com/4"]
    assert diff["sources_removed"] == ["https://c.com/3"]
    assert diff["status"] == {"old": "FAIL", "new": "PASS"}
    # Only E-labels moved, so no section body changed.
    assert diff["sections_changed"] == []


def test_sections_changed_detects_text_and_heading_changes():
    new_md = OLD_MD.replace("hit a record", "fell sharply") + "\n## Risks / Opportunities\n\nNew risk [E1].\n"
    diff = compare_reports(report([], OLD_MD), report([], new_md))
    assert diff["sections_changed"] == ["Executive Summary", "Risks / Opportunities"]


def test_legacy_reports_without_evidence_or_status():
    old = {"id": 1, "question": "q", "status": None, "report_markdown": "## Old", "evidence_records": None}
    diff = compare_reports(old, {})
    assert diff["added"] == [] and diff["removed"] == [] and diff["changed"] == []
    assert diff["unchanged_count"] == 0
    assert diff["status"] == {"old": "unverified", "new": "unverified"}
    assert diff["sections_changed"] == ["Old"]


def test_unrelated_claims_from_same_url_are_not_matched():
    old = report([rec("NVIDIA revenue grew", "https://a.com/1")], "")
    new = report([rec("Board approved a buyback program", "https://a.com/1")], "")
    diff = compare_reports(old, new)
    assert len(diff["added"]) == 1 and len(diff["removed"]) == 1 and diff["changed"] == []
    assert diff["sources_added"] == [] and diff["sources_removed"] == []

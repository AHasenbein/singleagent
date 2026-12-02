import csv
import io
import json

from research_agent.export import report_bundle, report_html, safe_csv


def test_safe_csv_neutralizes_formulas():
    rows = [
        {"claim": "=HYPERLINK(\"http://evil\",\"x\")", "n": "+1", "m": "-2", "a": "@SUM(A1)"},
        {"claim": "  =1+1", "n": "\tcmd", "m": "\r=x", "a": "plain", "extra": None},
        {"claim": "\x01=cmd", "n": ["a", "b"], "m": {"k": 1}, "a": "safe = fine"},
    ]
    text = safe_csv(rows)
    parsed = list(csv.reader(io.StringIO(text)))
    assert parsed[0] == ["claim", "n", "m", "a", "extra"]
    first, second, third = parsed[1:]
    assert all(cell.startswith("'") for cell in first[:4]) and first[4] == ""
    assert second[0] == "'  =1+1" and second[1] == "'\tcmd" and second[2] == "'\r=x"
    assert second[3] == "plain" and second[4] == ""
    assert third[0].startswith("'")
    assert json.loads(third[1]) == ["a", "b"] and json.loads(third[2]) == {"k": 1}
    assert third[3] == "safe = fine"


def test_safe_csv_empty():
    assert safe_csv([]).strip() == ""


RESULT = {
    "question": "How is <NVIDIA> doing?",
    "final_report_markdown": "",
    "report_markdown": (
        "## Executive Summary\n\n"
        "**Record** revenue [E1] and *growth* [E2, E3]. <script>alert(1)</script>\n"
        "Click [here](javascript:alert(1)) or ![img](https://tracker.example/p.png) "
        "or [E1](https://evil.example/x).\n\n"
        "- bullet one [E2]\n- bullet `two`\n\n"
        "## Sources / References\n\n- [E1] Model-made list https://evil.example/ref\n"
    ),
    "verification": {"overall_status": "FAIL", "issues": []},
    "coverage": [{"task": "t", "records": 1}],
    "evidence_records": [
        {"claim": "c1", "source": "Reuters", "url": "https://www.reuters.com/a?x=1&y=\"2\"",
         "evidence": "e1", "publication_date": "2026-01-01", "source_span": [0, 2]},
        {"claim": "c2", "source": "Bad", "url": "javascript:alert(1)", "evidence": "e2"},
        {"claim": "c3", "source": "<b>Tool</b>", "url": "", "evidence": "e3"},
    ],
}


def test_report_bundle_shape():
    bundle = json.loads(report_bundle(RESULT, metrics={"latency": 1.5}, followups=[{"q": "why"}]))
    assert set(bundle) >= {"question", "status", "report_markdown", "verification", "evidence",
                           "coverage", "metrics", "followups", "generated_at", "schema_version"}
    assert bundle["status"] == "FAIL"
    assert bundle["report_markdown"].startswith("## Executive Summary")
    assert [item["id"] for item in bundle["evidence"]] == ["E1", "E2", "E3"]
    assert bundle["evidence"][0]["source_span"] == [0, 2]
    assert bundle["metrics"] == {"latency": 1.5} and bundle["followups"] == [{"q": "why"}]
    saved = json.loads(report_bundle({"status": "PASS", "report_markdown": "x", "evidence_records": None}))
    assert saved["status"] == "PASS" and saved["evidence"] == [] and saved["metrics"] == {}


def test_report_html_escapes_and_drops_untrusted_links():
    page = report_html(RESULT)
    assert "<script" not in page.lower()
    assert "&lt;script&gt;" in page
    assert "<title>How is &lt;NVIDIA&gt; doing?</title>" in page
    body = page.split("<h2>Sources</h2>")[0]
    assert "javascript:" not in body  # model link reduced to its text
    assert "Click here" in body
    assert 'href="javascript' not in page
    assert "evil.example" not in page
    assert "tracker.example" not in page
    assert "<img" not in page and "<link" not in page
    assert "<strong>Record</strong>" in page and "<em>growth</em>" in page
    assert "<li>bullet one" in page and "<code>two</code>" in page


def test_report_html_citations_link_only_to_evidence_urls():
    page = report_html(RESULT)
    hrefs = [part.split('"', 1)[0] for part in page.split('href="')[1:]]
    assert hrefs and set(hrefs) == {"https://www.reuters.com/a?x=1&amp;y=&quot;2&quot;"}
    assert '<a class="cite" href="https://www.reuters.com/a?x=1&amp;y=&quot;2&quot;"' in page
    assert '<span class="cite missing">E2</span>' in page  # non-http URL: no link
    assert '<span class="cite missing">E3</span>' in page  # no URL: no link
    # Our own numbered Sources list replaces the model-visible references section.
    assert page.count('<li id="src-E') == 3
    assert "Model-made list" not in page
    assert "&lt;b&gt;Tool&lt;/b&gt;" in page


def test_bundle_ids_are_not_overridden_by_record_ids():
    bundle = json.loads(report_bundle({"evidence_records": [{"id": 42, "claim": "c"}]}))
    assert bundle["evidence"][0]["id"] == "E1" and bundle["evidence"][0]["record_id"] == 42


def test_adjacent_citations_both_render():
    result = {"report_markdown": "Revenue rose [E1][E2].\n[E1]: not a reference definition",
              "evidence_records": [{"url": "https://a.com/1"}, {"url": "https://b.com/2"}]}
    body = report_html(result).split("<h2>Sources</h2>")[0]
    assert body.count('class="cite"') == 3  # E1, E2, and the [E1] line kept as text
    assert "not a reference definition" in body

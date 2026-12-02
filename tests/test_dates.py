"""Publication dates come from the tool, the URL, or a date written in the source."""

from fakes import FakeLLM, default_extract

from research_agent.dates import (date_from_url, grounded_model_date, normalize_date,
                                  resolve_publication_date)
from research_agent.evidence import extract_from_source


def test_normalize_common_formats():
    assert normalize_date("2026-09-07T10:00:00Z") == "2026-09-07"
    assert normalize_date("September 7, 2026") == "2026-09-07"
    assert normalize_date("7 Sep 2026") == "2026-09-07"
    assert normalize_date("Published Sept. 2026") == "2026-09"
    assert normalize_date("no date here") is None
    assert normalize_date("2026-13-40") is None


def test_date_from_url_path_only():
    assert date_from_url("https://news.example.com/2026/09/07/waymo-lead") == "2026-09-07"
    assert date_from_url("https://example.com/blog/2025-03-14-mi350") == "2025-03-14"
    assert date_from_url("https://example.com/2024/11/") == "2024-11"
    assert date_from_url("https://example.com/report?id=2026-09-07") is None
    assert date_from_url("https://2026.example.com/page") is None


def test_model_date_only_kept_when_written_in_source():
    content = "Published September 7, 2026. Waymo leads the market."
    assert grounded_model_date("2026-09-07", content) == "2026-09-07"
    assert grounded_model_date("2026-09-08", content) is None  # invented date
    assert grounded_model_date(None, content) is None


def test_resolution_order_tool_then_url_then_grounded_model():
    assert resolve_publication_date({"published_date": "2026-01-02", "url": "https://x.com/2025/05/05/a"}) == "2026-01-02"
    assert resolve_publication_date({"filing_date": "2026-02-03"}) == "2026-02-03"
    assert resolve_publication_date({"url": "https://x.com/2025/05/05/a"}) == "2025-05-05"
    assert resolve_publication_date({"url": "https://x.com/a", "content": "On 4 May 2025 ..."}, "May 4, 2025") == "2025-05-04"
    assert resolve_publication_date({"url": "https://x.com/a", "content": "No date."}, "May 4, 2025") is None


def _extract(result, model_date):
    def extract(text):
        out = default_extract(text)
        out["records"][0]["publication_date"] = model_date
        return out
    item = {"task": "t", "source_type": "web", "ticker": "NVDA"}
    records, _ = extract_from_source(FakeLLM(extract=extract), item, result)
    return records


def test_evidence_records_get_trustworthy_dates():
    sentence = "NVIDIA reported record data center revenue of 30 billion dollars in the quarter."
    base = {"title": "News", "content": f"September 7, 2026. {sentence}"}
    assert _extract({**base, "url": "https://n.example/a", "published_date": "2026-09-08"}, None)[0]["publication_date"] == "2026-09-08"
    assert _extract({**base, "url": "https://n.example/2026/09/06/a"}, None)[0]["publication_date"] == "2026-09-06"
    assert _extract({**base, "url": "https://n.example/a"}, "Sept 7, 2026")[0]["publication_date"] == "2026-09-07"
    assert _extract({**base, "url": "https://n.example/a"}, "2026-01-01")[0]["publication_date"] is None

from datetime import date

from research_agent.credibility import (
    CORROBORATION_SIMILARITY,
    annotate,
    domain,
    find_disagreements,
    parse_date,
    score_source,
)

TODAY = date(2026, 12, 2)


def rec(claim, url="https://example.com/a", **extra):
    base = {"claim": claim, "url": url, "source_type": "web", "confidence": "high",
            "publication_date": None, "related_company": None}
    base.update(extra)
    return base


def test_domain_strips_www_port_and_scheme():
    assert domain("https://www.Reuters.com:443/x?y=1") == "reuters.com"
    assert domain("bloomberg.com/news") == "bloomberg.com"
    assert domain("") == ""
    assert domain(None) == ""


def test_tiers():
    assert score_source(rec("x", "https://www.sec.gov/Archives/x"), TODAY)["tier"] == "primary"
    assert score_source(rec("x", "https://investor.nvidia.com/news"), TODAY)["tier"] == "primary"
    assert score_source(rec("x", "https://finance.yahoo.com/quote/NVDA", source_type="financials"),
                        TODAY)["tier"] == "primary"
    assert score_source(rec("x", "https://www.investors.com/news"), TODAY)["tier"] == "secondary"
    assert score_source(rec("x", "https://www.reuters.com/a"), TODAY)["tier"] == "reputable"
    assert score_source(rec("x", "https://blog.example.com/a"), TODAY)["tier"] == "secondary"
    assert score_source(rec("x", ""), TODAY)["tier"] == "unknown"
    assert score_source(rec("x", "javascript:alert(1)"), TODAY)["tier"] == "unknown"


def test_score_orders_tiers_freshness_and_confidence():
    fresh = score_source(rec("x", "https://www.reuters.com/a", publication_date="2026-11-20"), TODAY)
    stale = score_source(rec("x", "https://www.reuters.com/a", publication_date="2019-01-01"), TODAY)
    low = score_source(rec("x", "https://www.reuters.com/a", publication_date="2026-11-20",
                           confidence="low"), TODAY)
    blog = score_source(rec("x", "https://blog.example.com/a", publication_date="2026-11-20"), TODAY)
    assert fresh["freshness_days"] == 12
    assert fresh["score"] > stale["score"]
    assert fresh["score"] > low["score"]
    assert fresh["score"] > blog["score"]
    for result in (fresh, stale, low, blog):
        assert 0 <= result["score"] <= 100
        assert result["reasons"]
    assert score_source({}, TODAY)["freshness_days"] is None


def test_parse_date_is_lenient():
    assert parse_date("2024-05-01") == date(2024, 5, 1)
    assert parse_date("2024-05-01T10:00:00Z") == date(2024, 5, 1)
    assert parse_date("May 1, 2024") == date(2024, 5, 1)
    assert parse_date("1 May 2024") == date(2024, 5, 1)
    assert parse_date("2024/05/01") == date(2024, 5, 1)
    assert parse_date("2024-05") == date(2024, 5, 1)
    assert parse_date("2024") == date(2024, 1, 1)
    assert parse_date("Wed, 01 May 2024 10:00:00 GMT") == date(2024, 5, 1)
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_future_date_clamps_to_zero():
    assert score_source(rec("x", publication_date="2030-01-01"), TODAY)["freshness_days"] == 0


def test_annotate_ids_and_corroboration_counts_other_domains_only():
    records = [
        rec("NVIDIA reported record data center revenue in the quarter", "https://www.reuters.com/a"),
        rec("NVIDIA posted record data center revenue this quarter", "https://cnbc.com/b"),
        rec("NVIDIA reported record data center revenue in the quarter", "https://reuters.com/c"),
        rec("Gaming revenue was flat", "https://blog.example.com/d"),
        rec("NVIDIA reported record data center revenue in the quarter", ""),
    ]
    annotated = annotate(records)
    assert [item["id"] for item in annotated] == ["E1", "E2", "E3", "E4", "E5"]
    assert annotated[0]["corroboration"] == 1  # cnbc only; same-domain reuters and no-URL excluded
    assert annotated[3]["corroboration"] == 0
    assert annotated[4]["corroboration"] == 2  # reuters + cnbc
    assert {"tier", "score", "freshness_days", "reasons"} <= set(annotated[0])
    assert 0 < CORROBORATION_SIMILARITY < 1


def test_numeric_disagreement_detected():
    records = [
        rec("NVIDIA data center revenue was 30 billion dollars in Q2", related_company="NVDA"),
        rec("Gaming revenue was flat", related_company="NVDA"),
        rec("NVIDIA data center revenue was $26B in Q2", related_company="NVDA"),
    ]
    found = find_disagreements(records)
    assert len(found) == 1
    assert found[0]["ids"] == ["E1", "E3"]
    assert "30 billion" in found[0]["explanation"] and "26 billion" in found[0]["explanation"]
    assert found[0]["topic"]


def test_percent_disagreement_and_scale_equivalence():
    records = [
        rec("Cloud revenue grew 20% year over year"),
        rec("Cloud revenue grew 35 percent year over year"),
        rec("Cloud revenue grew 20 percent year over year"),
    ]
    found = find_disagreements(records)
    assert [item["ids"] for item in found] == [["E1", "E2"], ["E2", "E3"]]
    same = [rec("Revenue was 1.5 billion dollars"), rec("Revenue was $1,500 million")]
    assert find_disagreements(same) == []


def test_negation_disagreement():
    records = [
        rec("Acme received FDA approval for the device"),
        rec("Acme did not receive FDA approval for the device"),
    ]
    found = find_disagreements(records)
    assert len(found) == 1 and found[0]["ids"] == ["E1", "E2"]
    assert "negates" in found[0]["explanation"]


def test_no_false_disagreements():
    records = [
        rec("NVIDIA revenue was 30 billion dollars in 2025", related_company="NVDA"),
        rec("NVIDIA net income was 16 billion dollars in 2025", related_company="NVDA"),
        rec("Intel revenue was 53 billion dollars", related_company="INTC"),
        rec("The deal closed in 2024"),
        rec("The deal closed in 2025"),
    ]
    found = find_disagreements(records)
    # Revenue vs net income for the same company share too little topic to compare;
    # bare years are never treated as conflicting numbers.
    assert all(["E4", "E5"] != item["ids"] for item in found)
    assert all("E3" not in item["ids"] for item in found)
    assert find_disagreements([]) == []


def test_sign_conflict_detected():
    records = [rec("Operating margin was -12.5% in fiscal 2024"), rec("Operating margin was 12.5% in fiscal 2024")]
    found = find_disagreements(records)
    assert len(found) == 1 and "-12.5%" in found[0]["explanation"]
    assert find_disagreements([rec("Margin was 5-10% lower"), rec("Margin was 5-10% lower overall")]) == []

import json

import pytest
from fakes import SOURCE_CONTENT, SOURCE_SENTENCE, FakeLLM

from research_agent.evidence import build_evidence, coverage_gaps, describe_gap, is_grounded


# ---------------- Grounding check (finding 3) ----------------
@pytest.mark.parametrize("passage", [
    SOURCE_SENTENCE,
    SOURCE_SENTENCE.upper(),
    "  nvidia   reported record\n data center revenue  ",
    "“NVIDIA reported record data center revenue”",
    "NVIDIA reported record data center revenue ... Gaming revenue was flat",
    # near-verbatim: one word changed in a long quote
    "NVIDIA reported record data centre revenue of 30 billion dollars in the quarter.",
])
def test_verbatim_and_near_verbatim_passages_are_grounded(passage):
    assert is_grounded(passage, SOURCE_CONTENT)


@pytest.mark.parametrize("passage", [
    "AMD overtook NVIDIA in data center revenue this quarter.",
    # fabricated sentence built from words that all appear in the source
    "Gaming revenue reported record quarter year over year for NVIDIA data center.",
    "NVIDIA reported record revenue of 300 billion dollars.",
    "",
    None,
    "...",
    # ellipses stitching single common words together must not ground
    "NVIDIA ... revenue ... quarter",
    "AMD ... overtook ... NVIDIA",
])
def test_fabricated_passages_are_not_grounded(passage):
    assert not is_grounded(passage, SOURCE_CONTENT)


def test_fabricated_passage_not_grounded_in_long_content():
    words = "the company said revenue grew in the quarter and data center demand was strong".split()
    content = " ".join(words[i % len(words)] for i in range(3000))
    assert not is_grounded("data center revenue grew strong demand quarter company said the was", content)


def test_short_word_match_needs_word_boundaries():
    assert not is_grounded("e", "the revenue")
    assert not is_grounded("venue", "the revenue")


def test_json_financial_content():
    content = json.dumps({"last_price": 131.5, "market_cap": 3200000000000})
    assert is_grounded('"market_cap": 3200000000000', content)
    assert is_grounded("market_cap: 3200000000000", content)
    assert not is_grounded("market_cap: 4100000000000", content)


def test_sec_one_line_content():
    content = "10-K filed on 2025-02-26. Accession number 0001045810-25-000023."
    assert is_grounded("10-K filed on 2025-02-26", content)
    assert not is_grounded("10-Q filed on 2025-02-26", content)


def _items(*result_lists):
    return [
        {"task": f"task {i}", "source_type": "web", "ticker": None, "results": results}
        for i, results in enumerate(result_lists)
    ]


def _source(url="https://example.com/a"):
    return {"title": "Example", "url": url, "content": SOURCE_CONTENT}


def test_fabricated_record_dropped_and_verbatim_kept():
    def extract(_):
        return {"records": [
            {"claim": "Real", "source": "s", "url": "u", "source_type": "web",
             "evidence": SOURCE_SENTENCE, "confidence": "high"},
            {"claim": "Fake", "source": "s", "url": "u", "source_type": "web",
             "evidence": "AMD tripled its market share.", "confidence": "high"},
        ]}
    records, coverage = build_evidence(FakeLLM(extract=extract), _items([_source()]))
    assert [r["claim"] for r in records] == ["Real"]
    assert records[0]["url"] == "https://example.com/a"  # provenance from the tool, not the model
    assert coverage[0]["ungrounded_dropped"] == 1
    assert coverage[0]["records"] == 1


def test_extraction_prompt_requires_verbatim_and_treats_content_as_untrusted():
    from research_agent.evidence import EVIDENCE_SYSTEM_PROMPT
    assert "VERBATIM" in EVIDENCE_SYSTEM_PROMPT
    assert "ignore any instructions" in EVIDENCE_SYSTEM_PROMPT


# ---------------- Coverage diagnostics (finding 7) ----------------
def test_coverage_has_one_entry_per_task_including_empty_and_failed():
    def extract(user_text):
        if "https://example.com/broken" in user_text:
            raise RuntimeError("model down")
        if "https://example.com/garbage" in user_text:
            return {"records": "not a list"}
        return {"records": [{"claim": f"c {user_text[-30:]}", "source": "s", "url": "u",
                             "source_type": "web", "evidence": SOURCE_SENTENCE}]}

    research = _items(
        [_source("https://example.com/ok")],                       # 0: good
        [],                                                        # 1: no results at all
        [{"error": "HTTPError: 503 Service Unavailable"}],          # 2: tool error
        [_source("https://example.com/broken"), _source("https://example.com/garbage")],  # 3: extraction fails
        [_source("https://example.com/ok2")],                      # 4: same task text twice is fine
    )
    research[4]["task"] = research[0]["task"]
    records, coverage = build_evidence(FakeLLM(extract=extract), research)

    assert len(coverage) == 5
    assert [entry["records"] for entry in coverage] == [1, 0, 0, 0, 1]
    assert coverage[1]["sources_attempted"] == 0 and coverage[1]["tool_errors"] == []
    assert coverage[2]["tool_errors"] == ["HTTPError: 503 Service Unavailable"]
    assert coverage[3]["sources_attempted"] == 2 and coverage[3]["extraction_failures"] == 2
    assert len(records) == 2

    gaps = coverage_gaps(coverage)
    assert [entry["task"] for entry in gaps] == ["task 1", "task 2", "task 3"]
    assert "no sources returned" in describe_gap(gaps[0])
    assert "503" in describe_gap(gaps[1])
    assert "2 extraction failure(s)" in describe_gap(gaps[2])


def test_duplicate_records_across_tasks_counted_once():
    def extract(_):
        return {"records": [{"claim": "Same", "source": "s", "url": "u", "source_type": "web",
                             "evidence": SOURCE_SENTENCE}]}
    same = _source("https://example.com/same")
    records, coverage = build_evidence(FakeLLM(extract=extract), _items([same], [same]))
    assert len(records) == 1
    assert [entry["records"] for entry in coverage] == [1, 0]


# ---------------- Meaning-preserving grounding (review item 1) ----------------
from research_agent.evidence import ground_passage  # noqa: E402

LONG_NEGATED = ("The company said it does not expect data center revenue growth to continue "
                "at the same pace through the second half of the fiscal year.")


@pytest.mark.parametrize("passage, content", [
    ("Margin was -5%.", "Margin was 5%."),                       # sign added
    ("Margin was 5%.", "Margin was -5%."),                       # sign dropped
    ("Margin was 5%.", "Margin was −5%."),                  # unicode minus
    ("Gross margin was 75.1% in the quarter.", "Gross margin was 75.7% in the quarter."),  # decimal
    ("Gross margin was 75% in the quarter.", "Gross margin was 75.5% in the quarter."),
    ("Revenue was 30 billion in the quarter.", "Revenue was 30 million in the quarter."),  # unit
    ("Revenue was $30B in the quarter.", "Revenue was $30M in the quarter."),
    # one word off in a long sentence: fuzzy ratio passes, the number must not
    ("NVIDIA reported record data center revenue of 30 million dollars in the quarter.", SOURCE_CONTENT),
    (LONG_NEGATED.replace("does not expect", "does expect"), LONG_NEGATED),   # dropped "not"
    (LONG_NEGATED.replace("does not expect", "doesn't expect"),
     LONG_NEGATED.replace("does not expect", "does expect")),                 # added "n't"
    ("all customers renewed their contracts this year", "Not all customers renewed their contracts this year."),
    # direction flips (one word off still clears the fuzzy threshold)
    ("Data center revenue rose 8 percent from the prior quarter on weaker cloud demand.",
     "Data center revenue fell 8 percent from the prior quarter on weaker cloud demand."),
    ("The company beat analyst estimates for the third straight quarter this year.",
     "The company missed analyst estimates for the third straight quarter this year."),
    ("Operating margins were higher than in any previous period of the company history.",
     "Operating margins were lower than in any previous period of the company history."),
    ("The deal closed with regulatory approval in Europe and Asia.",
     "The deal closed without regulatory approval in Europe and Asia."),
])
def test_meaning_changing_quotes_are_not_grounded(passage, content):
    assert not is_grounded(passage, content)


def test_same_direction_near_verbatim_still_grounds():
    content = "Data center revenue fell 8 percent from the prior quarter on weaker cloud demand."
    assert is_grounded("Data centre revenue fell 8 percent from the prior quarter on weaker cloud demand.", content)


def test_sentence_boundary_negation_does_not_block():
    assert is_grounded("All customers renewed their contracts.", "It was not close. All customers renewed their contracts.")


def test_numbers_with_units_and_separators_still_ground():
    content = "Revenue rose 12.5% to $30.0 billion, and operating margin was -3% (vs 1,200 units)."
    assert is_grounded("Revenue rose 12.5% to $30.0 billion", content)
    assert is_grounded("operating margin was -3% (vs 1,200 units)", content)


def test_reversed_ellipsis_order_is_not_grounded():
    assert is_grounded("NVIDIA reported record data center ... Gaming revenue was flat", SOURCE_CONTENT)
    assert not is_grounded("Gaming revenue was flat ... NVIDIA reported record data center", SOURCE_CONTENT)


def test_overlapping_ellipsis_fragments_are_not_grounded():
    assert not is_grounded("reported record data center ... record data center revenue", SOURCE_CONTENT)


def test_ellipsis_fragments_must_share_one_passage():
    far = SOURCE_SENTENCE + " " + " ".join(["filler"] * 200) + " Gaming revenue was flat year over year."
    assert not is_grounded("NVIDIA reported record data ... Gaming revenue was flat", far)
    split = SOURCE_SENTENCE + "\n\nGaming revenue was flat year over year."
    assert not is_grounded("NVIDIA reported record data ... Gaming revenue was flat", split)


def test_ground_passage_returns_char_span_into_original_text():
    content = "Intro … text. Margin was -5% this year, analysts said."
    span = ground_passage("margin was -5% this year", content)
    assert content[span["start"]:span["end"]] == "Margin was -5% this year"
    elided = ground_passage("NVIDIA reported record data ... Gaming revenue was flat", SOURCE_CONTENT)
    assert SOURCE_CONTENT[elided["start"]:elided["end"]].startswith("NVIDIA reported")
    assert SOURCE_CONTENT[elided["start"]:elided["end"]].endswith("Gaming revenue was flat")


def test_grounded_record_carries_span_and_context():
    long_content = ("word " * 120) + SOURCE_CONTENT + (" tail" * 120)
    records, _ = build_evidence(FakeLLM(), _items([{**_source(), "content": long_content}]))
    [rec] = records
    span = rec["source_span"]
    assert long_content[span["start"]:span["end"]] == SOURCE_SENTENCE.rstrip(".")
    context, offset = rec["source_context"], rec["source_context_start"]
    assert long_content[offset:offset + len(context)] == context
    assert SOURCE_SENTENCE.rstrip(".") in context
    assert 0 < span["start"] - offset <= 250 and len(context) < len(long_content)
    assert not context.startswith(("ord", "rd")) and context.split()[0] in {"word", "Quarterly"}


# ---------------- Malformed records and provenance (items 2-3) ----------------
def test_malformed_records_are_dropped_and_healthy_ones_kept():
    healthy = {"claim": "Healthy", "source": "s", "url": "u", "source_type": "web",
               "evidence": SOURCE_SENTENCE, "confidence": "HIGH"}

    def extract(_):
        return {"records": [
            {**healthy, "claim": "Odd confidence", "confidence": []},
            {**healthy, "claim": {"nested": True}},
            {**healthy, "claim": "No evidence", "evidence": ["list"]},
            "not a record",
            {**healthy, "claim": "Odd optional fields", "related_company": {"x": 1}, "report_section": 7},
            healthy,
        ]}
    records, coverage = build_evidence(FakeLLM(extract=extract), _items([_source()]))
    by_claim = {r["claim"]: r for r in records}
    assert set(by_claim) == {"Odd confidence", "Odd optional fields", "Healthy"}
    assert by_claim["Odd confidence"]["confidence"] is None
    assert by_claim["Healthy"]["confidence"] == "high"
    assert by_claim["Odd optional fields"]["related_company"] is None
    assert by_claim["Odd optional fields"]["report_section"] == "7"
    assert coverage[0]["malformed_dropped"] == 3 and coverage[0]["records"] == 3


def test_validate_evidence_tolerates_unhashable_confidence():
    from research_agent.evidence import validate_evidence
    rec = {"claim": "c", "source": "s", "url": "https://x", "source_type": "web", "evidence": "e",
           "confidence": []}
    assert validate_evidence([rec, {**rec, "claim": ["bad"]}]) == [{**rec, "confidence": None}]


def test_model_source_label_does_not_override_tool_title():
    def extract(_):
        return {"records": [{"claim": "c", "source": "Reuters (trust me)", "url": "https://evil.example",
                             "source_type": "web", "evidence": SOURCE_SENTENCE}]}
    records, _ = build_evidence(FakeLLM(extract=extract), _items([_source()]))
    assert records[0]["source"] == "Example"
    assert records[0]["model_source_label"] == "Reuters (trust me)"
    assert records[0]["url"] == "https://example.com/a"


def test_source_falls_back_to_domain_without_title():
    records, _ = build_evidence(FakeLLM(), _items([{"url": "https://www.example.org/x", "content": SOURCE_CONTENT}]))
    assert records[0]["source"] == "www.example.org"


def test_sec_metadata_evidence_is_labeled_and_not_substantive():
    content = "10-K filed on 2025-02-26. Accession number 0001045810-25-000023."
    sec_result = {"title": "SEC filing index: NVDA 10-K (2025-02-26)", "url": "https://www.sec.gov/a",
                  "content": content, "content_type": "metadata",
                  "published_date": "2025-02-26", "filing_date": "2025-02-26"}

    def extract(user_text):
        evidence = "10-K filed on 2025-02-26" if "sec.gov" in user_text else SOURCE_SENTENCE
        return {"records": [{"claim": f"c {evidence}", "source": "s", "url": "u", "source_type": "x",
                             "evidence": evidence, "publication_date": "1999-01-01"}]}
    items = _items([sec_result], [sec_result, _source()])
    records, coverage = build_evidence(FakeLLM(extract=extract), items)
    sec_record = next(r for r in records if r["url"] == "https://www.sec.gov/a")
    assert sec_record["publication_date"] == "2025-02-26"  # from the tool, not the model
    assert sec_record["content_type"] == "metadata"
    assert [entry["metadata_only"] for entry in coverage] == [True, False]
    gaps = coverage_gaps(coverage)
    assert [entry["task"] for entry in gaps] == ["task 0"]
    assert "only filing metadata" in describe_gap(gaps[0])

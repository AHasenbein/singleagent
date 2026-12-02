"""Shared record shapes passed between pipeline stages.

These are TypedDicts (plain dicts at runtime) so they serialize with json.dumps,
insert into SQLite, and render with st.json without conversion. Optional[...] is
used instead of `X | None` because the project runs on Python 3.9.
"""

from typing import Dict, List, Optional, TypedDict


class PlanTask(TypedDict):
    task: str
    source_type: str  # "web" | "financials" | "filings"
    ticker: Optional[str]


class SourceResult(TypedDict, total=False):
    title: str
    url: str
    content: str
    published_date: Optional[str]
    content_type: str  # "metadata" for index entries (e.g. SEC filing lists); else text
    filing_date: Optional[str]
    site: str
    truncated: bool  # content was cut to fit the run's character budget
    error: str  # present instead of the other fields when a tool fails


class ResearchItem(TypedDict):
    task: str
    source_type: str
    ticker: Optional[str]
    results: List[SourceResult]


class EvidenceRecord(TypedDict, total=False):
    claim: str
    source: str
    url: str
    publication_date: Optional[str]
    source_type: str
    evidence: str
    confidence: Optional[str]  # "high" | "medium" | "low"
    related_company: Optional[str]
    report_section: Optional[str]
    # Added by the evidence stage (not stored in the evidence table's columns):
    model_source_label: Optional[str]  # source name the model wrote; display uses `source`
    content_type: str  # "metadata" or "text", from the tool result
    source_span: Dict[str, int]  # {"start", "end"} char offsets into the source content
    source_context: str  # matched source text plus ~250 chars each side, word-trimmed
    source_context_start: int  # offset of source_context in the source content


class CoverageEntry(TypedDict):
    """Per plan task: what was attempted, what failed, and what survived."""

    task: str
    source_type: str
    ticker: Optional[str]
    sources_attempted: int
    tool_errors: List[str]
    extraction_failures: int  # model call failed or returned no "records" list
    ungrounded_dropped: int  # passage not found in the source content
    malformed_dropped: int  # record had wrong field types / missing claim or evidence
    records: int  # validated records in the final evidence list
    metadata_only: bool  # every record came from index metadata, not source text


EVIDENCE_COLUMNS = [
    "claim",
    "source",
    "url",
    "publication_date",
    "source_type",
    "evidence",
    "confidence",
    "related_company",
    "report_section",
]

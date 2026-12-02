"""Compare two saved reports: which findings, sources and sections changed.

Evidence labels (E1, E2, ...) are positional and shift between runs, so
findings are matched by claim similarity and source URL, never by label.
"""

import re
from typing import Dict, List, Optional, Tuple

from .credibility import claim_tokens, jaccard, normalize_text

# A pair from the same URL needs less claim overlap than a pair across sources.
SAME_URL_MATCH_THRESHOLD = 0.3
CROSS_URL_MATCH_THRESHOLD = 0.6

_HEADING = re.compile(r"^##[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_CITATION_GROUP = re.compile(r"\[\s*E\d+(?:\s*[,;]\s*E\d+)*\s*\]", re.IGNORECASE)


def _records(report: Optional[dict]) -> List[dict]:
    records = (report or {}).get("evidence_records") or []
    return [record for record in records if isinstance(record, dict)]


def _url(record: dict) -> str:
    return str(record.get("url") or "").strip()


def _finding(record: dict, index: int) -> dict:
    return {
        "id": f"E{index + 1}",
        "claim": str(record.get("claim") or ""),
        "source": record.get("source"),
        "url": _url(record),
    }


def _match(old: List[dict], new: List[dict]) -> List[Tuple[int, int, float]]:
    """Greedy one-to-one matching, best score first; deterministic on ties."""
    old_tokens = [claim_tokens(record.get("claim")) for record in old]
    new_tokens = [claim_tokens(record.get("claim")) for record in new]
    old_norm = [normalize_text(record.get("claim")) for record in old]
    new_norm = [normalize_text(record.get("claim")) for record in new]
    candidates = []
    for i, old_record in enumerate(old):
        for j, new_record in enumerate(new):
            same_url = bool(_url(old_record)) and _url(old_record) == _url(new_record)
            identical = bool(old_norm[i]) and old_norm[i] == new_norm[j]
            similarity = 1.0 if identical else jaccard(old_tokens[i], new_tokens[j])
            threshold = SAME_URL_MATCH_THRESHOLD if same_url else CROSS_URL_MATCH_THRESHOLD
            if similarity >= threshold:
                score = similarity + (0.25 if same_url else 0.0) + (0.5 if identical else 0.0)
                candidates.append((-score, i, j, similarity))
    used_old, used_new, pairs = set(), set(), []
    for _, i, j, similarity in sorted(candidates):
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        pairs.append((i, j, similarity))
    return pairs


def _sections(markdown: str) -> Dict[str, str]:
    """"## Heading" -> body normalized for comparison ([E#] labels and spacing ignored)."""
    markdown = str(markdown or "")
    sections: Dict[str, str] = {}
    matches = list(_HEADING.finditer(markdown))
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(markdown)
        body = _CITATION_GROUP.sub(" ", markdown[match.end():end])
        sections[match.group(1).strip()] = " ".join(body.split()).lower()
    return sections


def _sources(records: List[dict]) -> List[str]:
    return [url for url in dict.fromkeys(_url(record) for record in records) if url]


def compare_reports(old: dict, new: dict) -> dict:
    """What changed between two saved reports (as ResearchStore.get_report returns them)."""
    old = old or {}
    new = new or {}
    old_records, new_records = _records(old), _records(new)
    pairs = _match(old_records, new_records)

    changed, unchanged = [], 0
    for i, j, similarity in sorted(pairs, key=lambda pair: pair[1]):
        old_record, new_record = old_records[i], new_records[j]
        if normalize_text(old_record.get("claim")) == normalize_text(new_record.get("claim")):
            unchanged += 1
            continue
        changed.append({
            "old_id": f"E{i + 1}",
            "new_id": f"E{j + 1}",
            "old_claim": str(old_record.get("claim") or ""),
            "new_claim": str(new_record.get("claim") or ""),
            "old_url": _url(old_record),
            "new_url": _url(new_record),
            "similarity": round(similarity, 3),
        })

    matched_old = {i for i, _, _ in pairs}
    matched_new = {j for _, j, _ in pairs}
    old_sources, new_sources = _sources(old_records), _sources(new_records)
    old_sections = _sections(old.get("report_markdown"))
    new_sections = _sections(new.get("report_markdown"))
    headings = list(old_sections) + [heading for heading in new_sections if heading not in old_sections]

    return {
        "added": [_finding(record, j) for j, record in enumerate(new_records) if j not in matched_new],
        "removed": [_finding(record, i) for i, record in enumerate(old_records) if i not in matched_old],
        "changed": changed,
        "unchanged_count": unchanged,
        "sources_added": sorted(set(new_sources) - set(old_sources)),
        "sources_removed": sorted(set(old_sources) - set(new_sources)),
        "status": {
            "old": str(old.get("status") or "unverified"),
            "new": str(new.get("status") or "unverified"),
        },
        "sections_changed": [
            heading for heading in headings if old_sections.get(heading) != new_sections.get(heading)
        ],
    }

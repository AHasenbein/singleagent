"""Exports: spreadsheet-safe CSV, a JSON bundle, and a printable HTML report.

The HTML renderer trusts nothing the model wrote: all text is escaped,
model-authored links and images are reduced to their text, and the only
links emitted are [E#] citations and the Sources list, built from the
evidence records' own http(s) URLs.
"""

import csv
import html
import io
import json
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import urlparse

SCHEMA_VERSION = "1.0"
FORMULA_PREFIXES = ("=", "+", "-", "@")
REFERENCES_HEADINGS = {"sources / references", "sources", "references"}


# ---------------- CSV ----------------
def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    return str(value)


def neutralize_formula(text: str) -> str:
    """Prefix an apostrophe to cells a spreadsheet could read as a formula."""
    if text.startswith(("\t", "\r")):
        return "'" + text
    stripped = text.lstrip("".join(chr(code) for code in range(33)) + "\x7f 　")
    if stripped.startswith(FORMULA_PREFIXES + ("＝", "＋", "－", "＠")):
        return "'" + text
    return text


def safe_csv(rows: List[dict]) -> str:
    """CSV of the rows (columns = keys in first-seen order), formula injection neutralized."""
    rows = [row for row in rows or [] if isinstance(row, dict)]
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([neutralize_formula(_cell(column)) for column in columns])
    for row in rows:
        writer.writerow([neutralize_formula(_cell(row.get(column))) for column in columns])
    return buffer.getvalue()


# ---------------- Shared helpers ----------------
def _markdown(result: dict) -> str:
    return str(result.get("final_report_markdown") or result.get("report_markdown") or "")


def _verification(result: dict) -> dict:
    verification = result.get("verification")
    return verification if isinstance(verification, dict) else {}


def _status(result: dict) -> str:
    return str(result.get("status") or _verification(result).get("overall_status") or "unverified")


def _evidence(result: dict) -> List[dict]:
    records = result.get("evidence_records") or []
    return [record for record in records if isinstance(record, dict)]


def _safe_url(url: object) -> Optional[str]:
    """The URL if it is a plain http(s) URL, else None."""
    text = str(url or "").strip()
    if not text or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return None
    try:
        parsed = urlparse(text)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return text


# ---------------- JSON bundle ----------------
def report_bundle(result: dict, metrics: Optional[dict] = None, followups: Optional[List[dict]] = None) -> str:
    """Pretty JSON of everything needed to audit a report later."""
    result = result or {}
    evidence = []
    for index, record in enumerate(_evidence(result), start=1):
        item = {key: value for key, value in record.items() if key != "id"}
        if "id" in record:
            item["record_id"] = record["id"]  # e.g. the ledger row id; never overrides E#
        evidence.append({"id": f"E{index}", **item})
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": result.get("question") or "",
        "status": _status(result),
        "report_markdown": _markdown(result),
        "verification": _verification(result),
        "evidence": evidence,
        "coverage": result.get("coverage") or [],
        "metrics": metrics or {},
        "followups": followups or [],
    }
    return json.dumps(bundle, indent=2, default=str, ensure_ascii=False)


# ---------------- HTML ----------------
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_CITED_LINK = re.compile(r"\[(\s*E\d+(?:\s*[,;]\s*E\d+)*\s*)\]\([^)]*\)", re.IGNORECASE)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_AUTOLINK = re.compile(r"&lt;((?:https?|mailto|ftp|javascript|data):[^\s&]*)&gt;", re.IGNORECASE)
_CITATION_GROUP = re.compile(r"\[(\s*E\d+(?:\s*[,;]\s*E\d+)*\s*)\]", re.IGNORECASE)
_EVIDENCE_ID = re.compile(r"E(\d+)", re.IGNORECASE)
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
_ITALIC = re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?!\*)|(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)")
_CODE = re.compile(r"`([^`]+)`")
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_REF_DEFINITION = re.compile(r"^\s{0,3}\[(?!\s*E\d+\s*\])[^\]]+\]:\s*\S+", re.IGNORECASE)
_PLACEHOLDER = re.compile("\x00(\\d+)\x00")


def _inline(text: str, urls: Dict[str, Optional[str]]) -> str:
    """Escape, then render the safe inline subset. Citations become evidence links."""
    escaped = html.escape(text.replace("\x00", ""), quote=True)
    pieces: List[str] = []

    def stash(fragment: str) -> str:
        pieces.append(fragment)
        return f"\x00{len(pieces) - 1}\x00"

    def citation(match) -> str:
        links = []
        for number in _EVIDENCE_ID.findall(match.group(1)):
            label = f"E{int(number)}"
            url = urls.get(label)
            if url:
                links.append(
                    f'<a class="cite" href="{html.escape(url, quote=True)}" '
                    f'rel="noopener noreferrer nofollow">{label}</a>'
                )
            else:
                links.append(f'<span class="cite missing">{label}</span>')
        return stash("[" + ", ".join(links) + "]")

    escaped = _IMAGE.sub(lambda match: match.group(1), escaped)
    escaped = _CODE.sub(lambda match: stash(f"<code>{match.group(1)}</code>"), escaped)
    # [E1](evil) keeps only the citation; then citations are stashed before
    # link reduction so adjacent [E1][E2] is not mistaken for a reference link.
    escaped = _CITED_LINK.sub(lambda match: f"[{match.group(1)}]", escaped)
    escaped = _CITATION_GROUP.sub(citation, escaped)
    escaped = _LINK.sub(lambda match: match.group(1), escaped)
    escaped = _REF_LINK.sub(lambda match: match.group(1), escaped)
    escaped = _AUTOLINK.sub(lambda match: match.group(1), escaped)
    escaped = _BOLD.sub(lambda match: f"<strong>{match.group(1) or match.group(2)}</strong>", escaped)
    escaped = _ITALIC.sub(lambda match: f"<em>{match.group(1) or match.group(2)}</em>", escaped)
    return _PLACEHOLDER.sub(lambda match: pieces[int(match.group(1))], escaped)


def _without_references(markdown: str) -> str:
    """Drop the report's own Sources / References section; the HTML builds its own."""
    kept, skipping = [], False
    for line in markdown.splitlines():
        heading = _HEADING_LINE.match(line)
        if heading:
            skipping = heading.group(2).strip().lower() in REFERENCES_HEADINGS
        if not skipping:
            kept.append(line)
    return "\n".join(kept)


def markdown_to_html(markdown: str, urls: Dict[str, Optional[str]]) -> str:
    """Headings, paragraphs, bullet/numbered lists, bold, italics, inline code."""
    blocks: List[str] = []
    paragraph: List[str] = []
    list_items: List[str] = []
    list_tag = ""

    def flush_paragraph():
        if paragraph:
            blocks.append("<p>" + " ".join(_inline(line, urls) for line in paragraph) + "</p>")
            paragraph.clear()

    def flush_list():
        nonlocal list_tag
        if list_items:
            items = "".join(f"<li>{_inline(item, urls)}</li>" for item in list_items)
            blocks.append(f"<{list_tag}>{items}</{list_tag}>")
            list_items.clear()
        list_tag = ""

    for raw in str(markdown or "").splitlines():
        line = raw.rstrip()
        if not line.strip() or _REF_DEFINITION.match(line):
            flush_paragraph()
            flush_list()
            continue
        heading = _HEADING_LINE.match(line)
        bullet = _BULLET.match(line)
        numbered = _NUMBERED.match(line)
        if heading:
            flush_paragraph()
            flush_list()
            level = max(2, len(heading.group(1)))  # the page title is the only <h1>
            blocks.append(f"<h{level}>{_inline(heading.group(2), urls)}</h{level}>")
        elif bullet or numbered:
            flush_paragraph()
            tag = "ul" if bullet else "ol"
            if list_tag and list_tag != tag:
                flush_list()
            list_tag = tag
            list_items.append((bullet or numbered).group(1))
        elif list_items and raw[:1].isspace():
            list_items[-1] += " " + line.strip()  # continuation of a list item
        else:
            flush_list()
            paragraph.append(line.strip())
    flush_paragraph()
    flush_list()
    return "\n".join(blocks)


_CSS = """
:root { color-scheme: light; }
body { font: 15px/1.6 Georgia, "Times New Roman", serif; color: #1a1a1a; background: #fff;
       max-width: 46rem; margin: 2rem auto; padding: 0 1.25rem; }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 0 0 .4rem; }
h2 { font-size: 1.2rem; margin: 1.8rem 0 .5rem; border-bottom: 1px solid #ddd; padding-bottom: .2rem; }
h3, h4, h5, h6 { font-size: 1rem; margin: 1.2rem 0 .4rem; }
.meta { color: #555; font: 13px/1.4 system-ui, sans-serif; margin-bottom: 1.5rem; }
.status { display: inline-block; padding: 0 .5rem; border: 1px solid currentColor; border-radius: 3px; }
.status.pass { color: #17633a; } .status.fail { color: #a11d1d; } .status.other { color: #555; }
a { color: #1d4f91; }
a.cite, span.cite { font: 12px system-ui, sans-serif; text-decoration: none; }
span.cite.missing { color: #a11d1d; }
code { font: 13px ui-monospace, Menlo, monospace; background: #f3f3f3; padding: 0 .2rem; }
ol.sources { font-size: 13px; padding-left: 1.8rem; }
ol.sources li { margin-bottom: .35rem; word-break: break-word; }
.src-meta { color: #555; }
@media print {
  body { margin: 0; max-width: none; font-size: 11pt; }
  h2 { page-break-after: avoid; }
  li, p { page-break-inside: avoid; }
  a { color: inherit; }
  ol.sources a::after { content: ""; }
}
""".strip()


def report_html(result: dict) -> str:
    """Self-contained printable HTML: inline CSS, no scripts, no remote resources."""
    result = result or {}
    records = _evidence(result)
    urls = {f"E{index}": _safe_url(record.get("url")) for index, record in enumerate(records, start=1)}
    question = str(result.get("question") or "Research report")
    status = _status(result)
    status_class = {"PASS": "pass", "FAIL": "fail"}.get(status.upper(), "other")
    body = markdown_to_html(_without_references(_markdown(result)), urls)

    sources = []
    for index, record in enumerate(records, start=1):
        label = f"E{index}"
        name = html.escape(str(record.get("source") or "Unknown source"))
        date = html.escape(str(record.get("publication_date") or "date unavailable"))
        url = urls[label]
        if url:
            link = (f'<a href="{html.escape(url, quote=True)}" rel="noopener noreferrer nofollow">'
                    f"{html.escape(url)}</a>")
        else:
            link = html.escape(str(record.get("url") or "no URL"))
        sources.append(f'<li id="src-{label}"><strong>[{label}]</strong> {name} '
                       f'<span class="src-meta">— {date} —</span> {link}</li>')
    sources_html = (f'<ol class="sources">{"".join(sources)}</ol>' if sources
                    else "<p>No source records were available.</p>")

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'; img-src 'none'\">\n"
        '<meta name="referrer" content="no-referrer">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(question)}</title>\n<style>\n{_CSS}\n</style>\n</head>\n<body>\n"
        f"<h1>{html.escape(question)}</h1>\n"
        f'<div class="meta">Verification: <span class="status {status_class}">{html.escape(status)}</span>'
        f" · {len(records)} evidence record(s)</div>\n"
        f"{body}\n<h2>Sources</h2>\n{sources_html}\n</body>\n</html>\n"
    )

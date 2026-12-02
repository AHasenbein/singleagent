"""Publication dates for evidence, from sources we can trust (never guessed).

Order of preference when a record is built:
1. the tool's own date (search result ``published_date``, SEC ``filing_date``,
   market snapshot ``retrieved_date``);
2. a date in the URL path (``/2026/09/07/``, ``/2026-09-07-``);
3. a date the model read from the page, accepted only if that same date is
   written in the source text.
All dates are normalized to ISO ``YYYY-MM-DD`` (or ``YYYY-MM`` when the
source only gives a month).
"""

import re
from datetime import date, datetime
from typing import Optional

_MONTHS = {
    name: index
    for index, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december")],
        start=1,
    )
    for name in names
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))

# 2026-09-07, 2026/09/07, 2026.09.07
_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
# September 7, 2026 / Sep 7 2026
_MONTH_DAY_YEAR = re.compile(rf"\b({_MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
# 7 September 2026
_DAY_MONTH_YEAR = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.I)
# September 2026
_MONTH_YEAR = re.compile(rf"\b({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.I)
# URL paths: /2026/09/07/ or /2026/09/ or -2026-09-07-
_URL_DATE = re.compile(r"(?<!\d)(20\d{2}|19\d{2})[/-](\d{1,2})(?:[/-](\d{1,2}))?(?=[/\-_.]|$)")

_MIN_YEAR = 1990


def _valid(year: int, month: int, day: Optional[int] = None) -> Optional[str]:
    if not (_MIN_YEAR <= year <= date.today().year + 1 and 1 <= month <= 12):
        return None
    if day is None:
        return f"{year:04d}-{month:02d}"
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_date(value: object) -> Optional[str]:
    """Parse common written date forms into ISO; None if there is no clear date."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:  # full ISO timestamps, e.g. 2026-09-07T12:00:00Z
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        pass
    match = _ISO.search(text)
    if match:
        return _valid(int(match[1]), int(match[2]), int(match[3]))
    match = _MONTH_DAY_YEAR.search(text)
    if match:
        return _valid(int(match[3]), _MONTHS[match[1].lower()], int(match[2]))
    match = _DAY_MONTH_YEAR.search(text)
    if match:
        return _valid(int(match[3]), _MONTHS[match[2].lower()], int(match[1]))
    match = _MONTH_YEAR.search(text)
    if match:
        return _valid(int(match[2]), _MONTHS[match[1].lower()])
    return None


def date_from_url(url: object) -> Optional[str]:
    """A publication date embedded in a URL path, e.g. /2026/09/07/slug."""
    if not isinstance(url, str):
        return None
    path = url.split("?", 1)[0].split("#", 1)[0]
    path = path.split("://", 1)[-1]
    path = path[path.find("/"):] if "/" in path else ""
    for match in _URL_DATE.finditer(path):
        found = _valid(int(match[1]), int(match[2]), int(match[3]) if match[3] else None)
        if found:
            return found
    return None


def dates_in_text(text: object) -> set:
    """Every ISO date (and year-month) written in the text, in any common form."""
    if not isinstance(text, str):
        return set()
    found = set()
    for pattern in (_ISO, _MONTH_DAY_YEAR, _DAY_MONTH_YEAR):
        for match in pattern.finditer(text):
            iso = normalize_date(match.group(0))
            if iso:
                found.add(iso)
                found.add(iso[:7])
    for match in _MONTH_YEAR.finditer(text):
        iso = normalize_date(match.group(0))
        if iso:
            found.add(iso)
    return found


def grounded_model_date(model_date: object, content: object) -> Optional[str]:
    """The model's publication date, only if the same date is written in the source."""
    iso = normalize_date(model_date)
    if not iso:
        return None
    return iso if iso in dates_in_text(content) else None


def resolve_publication_date(result: dict, model_date: object = None) -> Optional[str]:
    """Best trustworthy publication date for evidence from one tool result."""
    for key in ("published_date", "filing_date", "retrieved_date"):
        iso = normalize_date(result.get(key))
        if iso:
            return iso
    return date_from_url(result.get("url")) or grounded_model_date(model_date, result.get("content"))

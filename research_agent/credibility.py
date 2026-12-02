"""Source credibility, corroboration and disagreement heuristics for evidence.

Everything here is deterministic and offline: tiers come from the URL and the
tool that produced a record, freshness from its publication date, and
corroboration / disagreement from comparing normalized claim text. These are
reading aids for the analyst, not part of the verification gate.
"""

import re
import unicodedata
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

# ---------------- Tiers ----------------
PRIMARY_SOURCE_TYPES = {"filings", "financials"}
PRIMARY_DOMAINS = {"sec.gov"}
# Company investor-relations sites: investor.nvidia.com, ir.tesla.com, ...
INVESTOR_SUBDOMAINS = {"investor", "investors", "ir"}
INVESTOR_PATH_MARKERS = ("/investor", "/ir/")

REPUTABLE_DOMAINS = {
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "ft.com",
    "cnbc.com",
    "apnews.com",
    "nytimes.com",
    "economist.com",
    "theverge.com",
    "techcrunch.com",
    "washingtonpost.com",
    "bbc.com",
    "bbc.co.uk",
    "theguardian.com",
    "forbes.com",
    "fortune.com",
    "businessinsider.com",
    "marketwatch.com",
    "barrons.com",
    "axios.com",
    "wired.com",
    "arstechnica.com",
    "nikkei.com",
    "asia.nikkei.com",
}

TIER_BASE_SCORES = {"primary": 85, "reputable": 70, "secondary": 45, "unknown": 20}
CONFIDENCE_ADJUSTMENT = {"high": 10, "medium": 0, "low": -15}
MISSING_CONFIDENCE_ADJUSTMENT = -5
# (max age in days, adjustment); first matching bracket wins.
FRESHNESS_BRACKETS = [(30, 5), (180, 0), (365, -5), (730, -15)]
STALE_ADJUSTMENT = -25
UNDATED_ADJUSTMENT = -5

# ---------------- Similarity ----------------
CORROBORATION_SIMILARITY = 0.35
# Measured on topic words only (numbers and units removed). Records tagged with
# different related companies are never compared.
DISAGREEMENT_SIMILARITY = 0.3
NEGATION_SIMILARITY = 0.6
# Values within this relative difference count as the same number (rounding).
NUMBER_TOLERANCE = 0.02

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "its", "it",
    "this", "that", "these", "those", "from", "has", "have", "had", "will",
    "would", "than", "which", "who", "whose", "their", "his", "her", "our",
    "about", "into", "over", "per", "also", "said", "says", "reported",
    "do", "does", "did",
}
UNIT_WORDS = {
    "percent", "pct", "thousand", "million", "billion", "trillion", "mn", "bn", "tn",
    "dollar", "dollars", "usd", "eur", "euro", "euros",
}
NEGATIONS = {"not", "no", "never", "none", "neither", "nor", "without", "denied", "denies", "deny"}

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_MONTHS = {
    name: index
    for index, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
         ("dec", "december")],
        start=1,
    )
    for name in names
}


def domain(url: str) -> str:
    """Lowercase host without "www." or a port; "" when there is none."""
    text = str(url or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = "//" + text
    try:
        host = urlparse(text).hostname or ""
    except ValueError:
        return ""
    host = host.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _matches_domain(host: str, candidates: Set[str]) -> bool:
    return any(host == item or host.endswith("." + item) for item in candidates)


def _is_http(url: str) -> bool:
    try:
        parsed = urlparse(str(url or "").strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _tier(record: dict) -> Tuple[str, str]:
    url = str(record.get("url") or "").strip()
    source_type = str(record.get("source_type") or "").strip().lower()
    if source_type in PRIMARY_SOURCE_TYPES:
        return "primary", f"Official {source_type} data from a research tool"
    if not _is_http(url):
        return "unknown", "No web address to check the source against"
    host = domain(url)
    if _matches_domain(host, PRIMARY_DOMAINS):
        return "primary", f"Official filing ({host})"
    path = (urlparse(url).path or "").lower()
    labels = host.split(".")
    if (len(labels) >= 3 and labels[0] in INVESTOR_SUBDOMAINS) or any(marker in path for marker in INVESTOR_PATH_MARKERS):
        return "primary", f"Company investor-relations page ({host})"
    if _matches_domain(host, REPUTABLE_DOMAINS):
        return "reputable", f"Major news outlet ({host})"
    return "secondary", f"Other web source ({host})"


# ---------------- Dates ----------------
def parse_date(value: object) -> Optional[date]:
    """Lenient date parsing: ISO dates/datetimes, YYYY-MM, YYYY, "May 1, 2024",
    "1 May 2024", "2024/05/01" and RFC 2822. None when nothing parses."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        return datetime.fromisoformat(iso).date()
    except ValueError:
        pass
    match = re.match(r"^(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3) or 1))
        except ValueError:
            return None
    lowered = text.lower().replace(",", " ")
    words = lowered.split()
    month = next((_MONTHS[word.rstrip(".")] for word in words if word.rstrip(".") in _MONTHS), None)
    numbers = [int(word) for word in words if word.isdigit()]
    years = [number for number in numbers if 1900 <= number <= 2100]
    if month and years:
        days = [number for number in numbers if 1 <= number <= 31]
        try:
            return date(years[0], month, days[0] if days else 1)
        except ValueError:
            return None
    try:
        return parsedate_to_datetime(text).date()
    except (TypeError, ValueError, IndexError):
        pass
    if re.fullmatch(r"\d{4}", text) and 1900 <= int(text) <= 2100:
        return date(int(text), 1, 1)
    return None


def score_source(record: dict, today: Optional[date] = None) -> dict:
    """Credibility of one evidence record's source.

    Returns {"tier", "score" (0-100), "freshness_days" (None if undated), "reasons"}.
    """
    record = record if isinstance(record, dict) else {}
    today = today or date.today()
    tier, tier_reason = _tier(record)
    score = TIER_BASE_SCORES[tier]
    reasons = [tier_reason]

    published = parse_date(record.get("publication_date"))
    freshness_days = None
    if published is None:
        score += UNDATED_ADJUSTMENT
        reasons.append("Publication date unknown")
    else:
        freshness_days = max(0, (today - published).days)
        adjustment = next(
            (value for limit, value in FRESHNESS_BRACKETS if freshness_days <= limit), STALE_ADJUSTMENT
        )
        score += adjustment
        reasons.append(f"Published {freshness_days} day(s) ago")

    confidence = str(record.get("confidence") or "").strip().lower()
    if confidence in CONFIDENCE_ADJUSTMENT:
        score += CONFIDENCE_ADJUSTMENT[confidence]
        reasons.append(f"Extraction confidence: {confidence}")
    else:
        score += MISSING_CONFIDENCE_ADJUSTMENT
        reasons.append("Extraction confidence not given")

    return {
        "tier": tier,
        "score": max(0, min(100, int(score))),
        "freshness_days": freshness_days,
        "reasons": reasons,
    }


# ---------------- Claim similarity ----------------
def normalize_text(text: object) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return " ".join(_TOKEN.findall(text))


def _stem(token: str) -> str:
    """Crude suffix stripping so "received" and "receive" compare equal."""
    if len(token) <= 4 or token[0].isdigit() or token in NEGATIONS:
        return token
    for suffix in ("ing", "ed", "es", "s", "e"):
        if token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def claim_tokens(text: object, keep_negations: bool = True) -> Set[str]:
    """Content tokens of a claim: lowercase stemmed words and numbers, stopwords removed."""
    tokens = set(normalize_text(text).split()) - STOPWORDS
    tokens = {_stem(token) for token in tokens if token not in ("n", "t")}
    if "n't" in str(text or "").lower() or "n’t" in str(text or "").lower():
        tokens.add("not")
    return tokens if keep_negations else tokens - NEGATIONS


def jaccard(left: Set[str], right: Set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def claim_similarity(left: object, right: object) -> float:
    return jaccard(claim_tokens(left), claim_tokens(right))


def annotate(records: List[dict]) -> List[dict]:
    """Credibility plus corroboration for each record, in order (E1, E2, ...).

    corroboration = number of OTHER distinct domains with a similar claim.
    """
    records = [record if isinstance(record, dict) else {} for record in records or []]
    tokens = [claim_tokens(record.get("claim")) for record in records]
    domains = [domain(record.get("url")) for record in records]
    annotated = []
    for index, record in enumerate(records):
        others = {
            domains[other]
            for other in range(len(records))
            if other != index
            and domains[other]
            and domains[other] != domains[index]
            and jaccard(tokens[index], tokens[other]) >= CORROBORATION_SIMILARITY
        }
        annotated.append({"id": f"E{index + 1}", **score_source(record), "corroboration": len(others)})
    return annotated


# ---------------- Disagreements ----------------
_SCALES = {
    "thousand": 1e3, "k": 1e3,
    "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "tn": 1e12, "t": 1e12,
}
_QUANTITY = re.compile(
    r"(?P<sign>(?<![\w.])[-−])?(?P<currency>[$€£])?\s*(?P<sign2>[-−])?"
    r"(?P<number>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent\b|per cent\b|pct\b|thousand\b|million\b|billion\b|trillion\b|"
    r"mn\b|bn\b|tn\b|mm\b|k\b|m\b|b\b|t\b)?",
    re.IGNORECASE,
)


def quantities(text: object) -> Dict[str, List[float]]:
    """Numbers with a unit, grouped by kind: "%" or "amount" (scaled to units).

    Bare numbers without a unit or currency (years, counts) are ignored, so
    "2024" vs "2025" is never a conflict.
    """
    found: Dict[str, List[float]] = {}
    for match in _QUANTITY.finditer(str(text or "")):
        unit = (match.group("unit") or "").lower().replace(" ", "")
        currency = match.group("currency")
        try:
            value = float(match.group("number").replace(",", ""))
        except ValueError:
            continue
        if match.group("sign") or match.group("sign2"):
            value = -value
        if unit in ("%", "percent", "percent", "pct"):
            kind = "%"
        elif unit in _SCALES:
            kind, value = "amount", value * _SCALES[unit]
        elif currency:
            kind = "amount"
        else:
            continue
        found.setdefault(kind, []).append(value)
    return found


def _same_number(left: float, right: float) -> bool:
    if left == right:
        return True
    return abs(left - right) <= NUMBER_TOLERANCE * max(abs(left), abs(right))


def _format_values(values: List[float], kind: str) -> str:
    def one(value: float) -> str:
        if kind == "%":
            return f"{value:g}%"
        for name, scale in (("trillion", 1e12), ("billion", 1e9), ("million", 1e6), ("thousand", 1e3)):
            if abs(value) >= scale:
                return f"{value / scale:g} {name}"
        return f"{value:g}"
    return ", ".join(one(value) for value in values)


def _numeric_conflict(left: Dict[str, List[float]], right: Dict[str, List[float]]) -> Optional[Tuple[str, str, str]]:
    for kind in sorted(set(left) & set(right)):
        if not any(_same_number(a, b) for a in left[kind] for b in right[kind]):
            return kind, _format_values(left[kind], kind), _format_values(right[kind], kind)
    return None


def _topic_words(tokens: Set[str]) -> Set[str]:
    return {token for token in tokens if not token[0].isdigit() and token not in UNIT_WORDS} - NEGATIONS


def _company(record: dict) -> str:
    return str(record.get("related_company") or "").strip().lower()


def _topic(record_a: dict, tokens_a: Set[str], tokens_b: Set[str]) -> str:
    shared = tokens_a & tokens_b - NEGATIONS
    words = [word for word in normalize_text(record_a.get("claim")).split()
             if _stem(word) in shared and not any(ch.isdigit() for ch in word)
             and word not in UNIT_WORDS]
    ordered = list(dict.fromkeys(words))[:6]
    company = str(record_a.get("related_company") or "").strip()
    label = " ".join(ordered) or "related claims"
    return f"{company}: {label}" if company else label


def find_disagreements(records: List[dict]) -> List[dict]:
    """Pairs of similar claims that conflict: different numbers for the same kind
    of quantity, or one asserting what the other negates. Precision over recall.

    Returns [{"ids": ["E1", "E3"], "topic": str, "explanation": str}], ordered by ids.
    """
    records = [record if isinstance(record, dict) else {} for record in records or []]
    tokens = [claim_tokens(record.get("claim")) for record in records]
    topical = [claim_tokens(record.get("claim"), keep_negations=False) for record in records]
    numbers = [quantities(record.get("claim")) for record in records]
    found = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            companies = {_company(records[i]), _company(records[j])} - {""}
            if len(companies) > 1:
                continue
            if jaccard(_topic_words(tokens[i]), _topic_words(tokens[j])) < DISAGREEMENT_SIMILARITY:
                continue
            ids = [f"E{i + 1}", f"E{j + 1}"]
            conflict = _numeric_conflict(numbers[i], numbers[j])
            if conflict:
                kind, left, right = conflict
                label = "percentages" if kind == "%" else "amounts"
                found.append({
                    "ids": ids,
                    "topic": _topic(records[i], tokens[i], tokens[j]),
                    "explanation": f"{ids[0]} reports {left} while {ids[1]} reports {right} "
                                   f"({label} differ for a similar claim).",
                })
                continue
            negated_i = bool(tokens[i] & NEGATIONS)
            negated_j = bool(tokens[j] & NEGATIONS)
            if negated_i != negated_j and jaccard(topical[i], topical[j]) >= NEGATION_SIMILARITY:
                asserting, negating = (ids[1], ids[0]) if negated_i else (ids[0], ids[1])
                found.append({
                    "ids": ids,
                    "topic": _topic(records[i], tokens[i], tokens[j]),
                    "explanation": f"{asserting} asserts the claim while {negating} negates it.",
                })
    return found

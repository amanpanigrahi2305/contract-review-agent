"""Value normalizers: governing law -> jurisdiction name, dates -> ISO, terms -> ISO 8601
durations. Deterministic and model-free; used on model output and on CUAD gold answers."""

from __future__ import annotations

import re
from datetime import date

US_STATES = (
    *("Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut"),
    *("Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa"),
    *("Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan"),
    *("Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "Ohio"),
    *("Oklahoma", "Oregon", "Pennsylvania", "Tennessee", "Texas", "Utah", "Vermont"),
    *("Virginia", "Washington", "Wisconsin", "Wyoming"),
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "West Virginia",
)

# canonical name -> aliases (lowercase, matched as whole words)
JURISDICTIONS: dict[str, list[str]] = {s: [s.lower()] for s in US_STATES}
JURISDICTIONS["Washington"] = ["washington state", "state of washington", "washington"]
JURISDICTIONS.update(
    {
        "District of Columbia": ["district of columbia", "washington, d.c.", "washington d.c."],
        "Puerto Rico": ["puerto rico"],
        "England": ["england and wales", "england", "english law"],
        "Scotland": ["scotland"],
        "United Kingdom": ["united kingdom", "u.k."],
        "Ireland": ["ireland", "irish law"],
        "Germany": ["germany", "federal republic of germany", "german law"],
        "France": ["france", "french law"],
        "Switzerland": ["switzerland", "swiss law"],
        "Netherlands": ["the netherlands", "netherlands", "dutch law"],
        "Sweden": ["sweden", "swedish law"],
        "Norway": ["norway"],
        "Denmark": ["denmark"],
        "Finland": ["finland"],
        "Spain": ["spain"],
        "Italy": ["italy"],
        "Belgium": ["belgium"],
        "Luxembourg": ["luxembourg"],
        "Austria": ["austria"],
        "Israel": ["israel", "state of israel"],
        "India": ["india", "republic of india"],
        "Japan": ["japan", "japanese law"],
        "Singapore": ["singapore"],
        "Hong Kong": ["hong kong special administrative region", "hong kong sar", "hong kong"],
        "People's Republic of China": [
            "people's republic of china",
            "peoples republic of china",
            "p.r.c.",
            "prc",
            "p.r. china",
            "mainland china",
            "china",
        ],
        "Taiwan": ["taiwan"],
        "South Korea": ["republic of korea", "south korea", "korea"],
        "Australia": ["australia"],
        "New Zealand": ["new zealand"],
        "Colombia": ["colombia"],
        "Mexico": ["mexico", "united mexican states"],
        "Brazil": ["brazil"],
        "Argentina": ["argentina"],
        "Chile": ["chile"],
        "Cayman Islands": ["cayman islands"],
        "Bermuda": ["bermuda"],
        "British Virgin Islands": ["british virgin islands"],
        "Ontario, Canada": ["province of ontario", "ontario"],
        "British Columbia, Canada": ["province of british columbia", "british columbia"],
        "Quebec, Canada": ["province of quebec", "quebec"],
        "Alberta, Canada": ["province of alberta", "alberta"],
        "Manitoba, Canada": ["manitoba"],
        "Nova Scotia, Canada": ["nova scotia"],
        "Canada": ["canada"],
        "United States": ["united states of america", "united states", "u.s.a."],
    }
)
# New Mexico must not be read as Mexico, West Virginia as Virginia, etc.: longest alias wins.
_ALIASES: list[tuple[str, str]] = sorted(
    ((alias, canon) for canon, aliases in JURISDICTIONS.items() for alias in aliases),
    key=lambda x: -len(x[0]),
)
_ALIAS_RE = re.compile(r"(?<![a-z])(" + "|".join(re.escape(a) for a, _ in _ALIASES) + r")(?![a-z])")
_ALIAS_TO_CANON = dict(_ALIASES)
_LAW_CUE = re.compile(r"\blaws?\b|\bgoverned\b|\bgoverning\b", re.IGNORECASE)
# a country/province name should beat its parent when both appear ("Ontario, Canada")
_PARENTS = {"Canada", "United States"}


def jurisdictions_in(text: str) -> list[tuple[int, str]]:
    """(position, canonical name) of every jurisdiction mentioned, in order."""
    low = text.lower().replace("&", "and")
    return [(m.start(), _ALIAS_TO_CANON[m.group(1)]) for m in _ALIAS_RE.finditer(low)]


def normalize_jurisdiction(text: str | None) -> str | None:
    """The governing-law jurisdiction in a value or a clause, as a canonical name.

    Picks the first jurisdiction after a "law"/"governed" cue (so the forum in "courts of
    New York" does not win over "laws of Delaware"), else the first one mentioned.
    """
    if not text:
        return None
    found = jurisdictions_in(text)
    if not found:
        return None
    cue = _LAW_CUE.search(text)
    after = [f for f in found if cue and f[0] >= cue.start()]
    pool = after or found
    specific = [f for f in pool if f[1] not in _PARENTS]
    return (specific or pool)[0][1]


def gold_jurisdictions(answer: str) -> set[str]:
    """CUAD 'Governing Law-Answer' -> set of canonical names ('Illinois; New York' -> 2)."""
    out: set[str] = set()
    for part in re.split(r";", answer):
        j = normalize_jurisdiction(part)
        if j:
            out.add(j)
    return out


# ----------------------------------------------------------------------------- dates
_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for m in names
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(rf"\b({_MONTH_RE})\.?\s+{_DAY},?\s+(\d{{4}})\b", re.I), "mdy_name"),
    (re.compile(rf"\b{_DAY}\s+(?:day\s+of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b", re.I), "dmy_name"),
    (re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b"), "mdy_num"),
]
PERPETUAL = "perpetual"
_PERPETUAL_RE = re.compile(
    r"\bperpetu|\bindefinite|until terminated|no (fixed )?(expiration|end)|in perpetuity", re.I
)
_EXPIRY_CUE = re.compile(
    r"until|through|expir|end(s|ing)? on|terminat\w* on|continu\w* (in effect )?(to|until)", re.I
)


def _year(y: str) -> int:
    n = int(y)
    if len(y) == 2:
        n += 1900 if n >= 50 else 2000
    return n


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def dates_in(text: str) -> list[tuple[int, date]]:
    out: list[tuple[int, date]] = []
    for pat, kind in _DATE_PATTERNS:
        for m in pat.finditer(text):
            g = m.groups()
            if kind == "ymd":
                d = _mk(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "mdy_name":
                d = _mk(int(g[2]), _MONTHS[g[0].lower()], int(g[1]))
            elif kind == "dmy_name":
                d = _mk(int(g[2]), _MONTHS[g[1].lower()], int(g[0]))
            else:
                d = _mk(_year(g[2]), int(g[0]), int(g[1]))
            if d is not None and all(abs(p - m.start()) > 2 for p, _ in out):
                out.append((m.start(), d))
    return sorted(out)


def normalize_date(text: str | None) -> str | None:
    """First date in the text as YYYY-MM-DD."""
    if not text:
        return None
    found = dates_in(text)
    return found[0][1].isoformat() if found else None


def normalize_expiration(value: str | None, quote: str | None = None) -> str | None:
    """Expiration of the initial term: an ISO date, "perpetual", or None.

    Uses the model's value first. From the quote, prefers a date right after an expiry
    cue ("until December 31, 2022"), because quotes often also hold the start date.
    """
    for text in (value, quote):
        if not text:
            continue
        if _PERPETUAL_RE.search(text) and not dates_in(text):
            return PERPETUAL
        found = dates_in(text)
        if not found:
            continue
        if text is value or len(found) == 1:
            return found[0][1].isoformat()
        cued = [d for p, d in found if _EXPIRY_CUE.search(text[max(0, p - 40) : p])]
        if cued:
            return cued[0].isoformat()
    return None


def gold_expiration(answer: str) -> str | None:
    """CUAD 'Expiration Date-Answer' ('12/31/20', 'perpetual', '[]/[]/2016') -> comparable
    value, or None when the lawyers' answer is blank or only partial."""
    a = answer.strip()
    if not a:
        return None
    if a.lower().startswith(PERPETUAL):
        return PERPETUAL
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", a)
    if not m:
        return None
    d = _mk(_year(m.group(3)), int(m.group(1)), int(m.group(2)))
    return d.isoformat() if d else None


# ------------------------------------------------------------------------- durations
_NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "eighteen": 18,
    "twenty": 20,
    "twenty-four": 24,
    "thirty": 30,
    "thirty-six": 36,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
    "an": 1,
    "a": 1,
}
_NUM = r"(\d+|" + "|".join(sorted((re.escape(w) for w in _NUM_WORDS), key=len, reverse=True)) + ")"
_DUR_RE = re.compile(
    rf"\b{_NUM}\s*(?:\((\d+)\))?\s*-?\s*(calendar\s+)?(year|month|week|day)s?\b", re.IGNORECASE
)
_RENEW_CUE = re.compile(r"renew|extend|extension|successive|additional|further", re.I)
_ANNUAL_RE = re.compile(r"\b(annual(ly)?|yearly|year[- ]to[- ]year)\b", re.I)


def _iso_duration(n: int, unit: str) -> str:
    unit = unit.lower()
    if unit == "month" and n % 12 == 0:
        return f"P{n // 12}Y"
    if unit == "week":
        return f"P{n * 7}D"
    return f"P{n}{unit[0].upper()}"


def durations_in(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for m in _DUR_RE.finditer(text):
        word, digits, _, unit = m.groups()
        n = int(digits) if digits else (int(word) if word.isdigit() else _NUM_WORDS[word.lower()])
        if n > 0:
            out.append((m.start(), _iso_duration(n, unit)))
    return out


def normalize_duration(value: str | None, quote: str | None = None) -> str | None:
    """Renewal period as an ISO 8601 duration ("P1Y", "P6M", "P30D")."""
    for text in (value, quote):
        if not text:
            continue
        if re.fullmatch(r"P\d+[YMD]", text.strip()):
            return text.strip()
        found = durations_in(text)
        if found:
            cue = _RENEW_CUE.search(text)
            after = [d for p, d in found if cue and p >= cue.start()]
            return (after or [d for _, d in found])[0]
        if _ANNUAL_RE.search(text):
            return "P1Y"
    return None


def normalize_value(kind: str, value: str | None, quote: str | None) -> str | None:
    if kind == "jurisdiction":
        return normalize_jurisdiction(value) or normalize_jurisdiction(quote)
    if kind == "date":
        return normalize_expiration(value, quote)
    if kind == "duration":
        return normalize_duration(value, quote)
    return None

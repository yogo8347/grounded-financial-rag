"""Question parsing: recognise the structured question shapes, otherwise route to the free-form planner.

Patterns describe *shapes* of analyst questions (what is being asked), never particular companies or answers.
"""
import re
from dataclasses import dataclass, field

Y = r"((?:19|20)\d\d)"
Q = r"\"(.+?)\""


@dataclass
class Intent:
    kind: str                              # latest | original | delta | report_item | growth_gap | peer_gap | cagr | free
    companies: list = field(default_factory=list)
    items: list = field(default_factory=list)
    years: list = field(default_factory=list)       # value years, earliest first for growth/CAGR
    reports: list = field(default_factory=list)     # fiscal years of the filings named in the question
    question: str = ""


def _clean(text):
    return " ".join(text.replace("’", "'").split())


_PATTERNS = [
    ("delta", re.compile(
        rf"^By how much did (?P<c>.+?)'s? (?:later )?amendment/restatement change {Q} for fiscal(?: year)? {Y} "
        rf"compared with the amount originally reported in its fiscal(?: year)? {Y} annual report", re.I),
     lambda m: dict(companies=[m[1]], items=[m[2]], years=[int(m[3])], reports=[int(m[4])])),
    ("original", re.compile(
        rf"^In its original annual report \(Form 10-K\) for fiscal year {Y}, before any (?:subsequent )?amendment, "
        rf"what amount did (.+?) report for {Q} for fiscal(?: year)? {Y}", re.I),
     lambda m: dict(reports=[int(m[1])], companies=[m[2]], items=[m[3]], years=[int(m[4])])),
    ("growth_gap", re.compile(
        rf"^According to (.+?)'s? annual report \(Form 10-K\) for fiscal year {Y}, what is the difference, in "
        rf"percentage points, between the year-over-year growth rate of {Q} and that of {Q} from {Y} to {Y}\?", re.I),
     lambda m: dict(companies=[m[1]], reports=[int(m[2])], items=[m[3], m[4]], years=[int(m[5]), int(m[6])])),
    ("peer_gap", re.compile(
        rf"^Based on each company's annual report for fiscal year {Y}, by how many percentage points did the {Y}-to-{Y} "
        rf"growth rate of {Q} at (.+?) differ from the growth rate of {Q} at (.+?)\?", re.I),
     lambda m: dict(reports=[int(m[1])], years=[int(m[2]), int(m[3])], items=[m[4], m[6]], companies=[m[5], m[7]])),
    ("cagr", re.compile(
        rf"^Taking {Q} for {Y} from (.+?)'s? annual report \(Form 10-K\) for fiscal year {Y} and for {Y} from its annual "
        rf"report for fiscal year {Y}, what was the compound annual growth rate", re.I),
     lambda m: dict(items=[m[1]], years=[int(m[2]), int(m[5])], companies=[m[3]], reports=[int(m[4]), int(m[6])])),
    ("cagr", re.compile(
        rf"^What was the compound annual growth rate of (.+?)'s? {Q} between fiscal(?: year)? {Y} and fiscal(?: year)? "
        rf"{Y}", re.I),
     lambda m: dict(companies=[m[1]], items=[m[2]], years=[int(m[3]), int(m[4])], reports=[int(m[3]), int(m[4])])),
    ("report_item", re.compile(
        rf"^What did (.+?) report as {Q} in its annual report for fiscal year {Y}\?", re.I),
     lambda m: dict(companies=[m[1]], items=[m[2]], years=[int(m[3])], reports=[int(m[3])])),
    ("latest", re.compile(
        rf"^(?:What was|What is the (?:most )?(?:current|latest) (?:figure|value|amount) for|Report) "
        rf"(.+?)'s? {Q} (?:for|in) fiscal(?: year)? {Y}\s*[?.]?$", re.I),
     lambda m: dict(companies=[m[1]], items=[m[2]], years=[int(m[3])])),
]

_PREFIX_RE = re.compile(rf"^(.+?), annual report \(Form 10-K\) for fiscal year {Y}:\s*(.*)$", re.I | re.S)


def parse_question(question):
    text = _clean(question)
    for kind, pattern, build in _PATTERNS:
        m = pattern.search(text)
        if m:
            return Intent(kind=kind, question=text, **build(m))
    m = _PREFIX_RE.match(text)
    if m:
        return Intent(kind="free", companies=[m[1]], reports=[int(m[2])], question=m[3],
                      years=sorted({int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", m[3])}))
    years = sorted({int(y) for y in re.findall(r"(?<!\d)(?<!\d,)((?:19|20)\d\d)(?!\d|,\d)", text)})
    return Intent(kind="free", question=text, years=years)

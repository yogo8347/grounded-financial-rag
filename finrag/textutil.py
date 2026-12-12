"""Number parsing and text normalisation shared by every module."""
import re
import unicodedata
from functools import lru_cache

ABSTAIN = "INSUFFICIENT_EVIDENCE"

# a single printed number: 1,250  (75)  $12,000  -3.2  13.5%  $(2,400)  .5
NUMBER_RE = re.compile(
    r"^(?P<open>\()?(?P<sign1>[-−–])?\$?(?P<open2>\()?(?P<sign2>[-−–])?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<close>\))?(?P<pct>%)?(?P<close2>\))?[*†]?[,;:.]?$"
)
YEAR_RE = re.compile(r"^(?:FY)?((?:19[89]\d|20[0-4]\d))(?:\([a-z0-9]\))?[,.:;*]?$")

STOPWORDS = frozenset(
    """a an and are as at be been between by did do does for from had has have how in into is it its of on or per
    than that the their then there these this those to was were what when which who will with within would year years
    fiscal company companys during total much many report reported annual form""".split()
)


def parse_number(token):
    """Return (value, is_percent) for a printed number token, or None."""
    m = NUMBER_RE.match(token.strip())
    if not m:
        return None
    value = float(m.group("digits").replace(",", ""))
    opened = m.group("open") or m.group("open2")
    closed = m.group("close") or m.group("close2")
    negative = bool(m.group("sign1") or m.group("sign2") or (opened and closed))
    return (-value if negative else value), bool(m.group("pct"))


def normalise(text):
    """Lower-case, strip footnote markers, dot leaders and punctuation. Used for line-item matching."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("&amp;", "&").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\((?:\d{1,2}|[a-h])\)", " ", text)      # footnote markers (1) (a)
    text = re.sub(r"[^a-z0-9&%]+", " ", text)
    return " ".join(text.split())


@lru_cache(maxsize=200_000)
def stem(word):
    """Very light suffix stripping so 'expenses' matches 'expense' and 'increased' matches 'increase'."""
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + repl
    return word


def tokens(text, keep_stop=False):
    out = []
    for w in normalise(text).split():
        if keep_stop or w not in STOPWORDS:
            out.append(stem(w))
    return out


def format_number(value):
    """Deterministic answer string: up to 4 decimals, no trailing zeros, no '-0'."""
    s = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s

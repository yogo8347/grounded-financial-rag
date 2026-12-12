"""Resolve company mentions in a question to corpus issuers (using corpus metadata only)."""
import re

_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:inc\.?|incorporated|corporation|corp\.?|company|co\.|plc|ltd\.?|limited|group|holdings|"
    r"technologies|technology co\.)|\s+\((?:the|class [a-z])\)|\s+companies)$", re.I)


def _fold(text):
    text = text.lower().replace("’", "'").replace("é", "e")
    return " ".join(text.split())


def aliases(name):
    out = {_fold(name)}
    m = re.match(r"^(.*?)\s*\((?!the|class)([^)]+)\)\s*(.*)$", name, re.I)
    if m:                                                    # "Hopper (Grace)" -> "Grace Hopper"
        out.add(_fold(f"{m.group(2)} {m.group(1)} {m.group(3)}"))
    for alias in list(out):
        if alias.startswith("the "):
            out.add(alias[4:])
    frontier = list(out)
    while frontier:
        alias = frontier.pop()
        shorter = _SUFFIX_RE.sub("", alias).strip(" ,")
        if shorter != alias and len(shorter) >= 3:
            if shorter not in out:
                out.add(shorter)
                frontier.append(shorter)
    return out


class CompanyResolver:
    def __init__(self, docs):
        self.alias_to_issuers = {}
        for d in docs:
            issuer = d["doc_id"].rsplit("_FY", 1)[0]
            for alias in aliases(d["company"]):
                self.alias_to_issuers.setdefault(alias, set()).add(issuer)
        names = sorted(self.alias_to_issuers, key=len, reverse=True)
        self._re = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, names)) + r")(?![a-z0-9])")

    def find(self, question):
        """Mentions in order of first appearance: [(start, end, alias, sorted issuer ids)]."""
        folded = _fold(question)
        return [(m.start(), m.end(), m.group(1), sorted(self.alias_to_issuers[m.group(1)]))
                for m in self._re.finditer(folded)]

    def issuers(self, name):
        found = self.find(name)
        if not found:
            return []
        best = max(found, key=lambda f: f[1] - f[0])
        # the mention must cover the whole name, otherwise "Acme Energy" would match "Acme"
        rest = (_fold(name)[:best[0]] + _fold(name)[best[1]:]).strip(" ,.'s")
        return best[3] if len(rest) <= 2 else []

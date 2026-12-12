"""Deterministic solvers for structured question shapes. Missing any operand means abstention."""
from dataclasses import dataclass, field

from .textutil import format_number


@dataclass
class Result:
    answer: str = None                 # None means abstain
    operands: list = field(default_factory=list)
    route: str = ""
    note: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    api_latency_s: float = 0.0
    model: str = ""

    @property
    def abstained(self):
        return self.answer is None


def abstain(route, note):
    return Result(answer=None, route=route, note=note)


def done(route, value, operands, digits=4, note=""):
    unique = []
    for op in operands:
        if all((op.doc_id, op.page, op.bbox) != (u.doc_id, u.page, u.bbox) for u in unique):
            unique.append(op)
    return Result(answer=format_number(round(value, digits)), operands=unique, route=route, note=note)


def _growth(new, old):
    return (new - old) / old * 100.0      # signed base: a loss growing from (10) to (30) is +200%


class SymbolicSolver:
    def __init__(self, corpus, lookup):
        self.corpus, self.lookup = corpus, lookup

    # ------------------------------------------------------------------ helpers
    def _issuers(self, name):
        return self.corpus.resolver.issuers(name)

    def _from_report(self, issuers, fiscal_year, item, year, current=True):
        for doc in self.corpus.annual_reports(issuers, fiscal_year):
            op = (self.lookup.current if current else self.lookup.find_in_filing)(doc["doc_id"], item, year)
            if op:
                return op
        return None

    # ------------------------------------------------------------------ intents
    def solve(self, intent):
        return getattr(self, f"_solve_{intent.kind}")(intent)

    def _solve_latest(self, it):
        issuers = self._issuers(it.companies[0])
        item, year = it.items[0], it.years[0]
        if self.lookup.resolve_amendments:
            for issuer in issuers:
                revised = self.lookup.restatement(issuer, item, year)
                if revised:
                    return done("latest/restated", revised.value, [revised])
        reports = [d for d in self.corpus.annual_reports(issuers) if year <= d["fiscal_year"] <= year + 5]
        for doc in sorted(reports, key=lambda d: (d["fiscal_year"] != year, d["fiscal_year"])):
            op = self.lookup.find_in_filing(doc["doc_id"], item, year)
            if op:
                return done("latest/as_filed", op.value, [op])
        return abstain("latest", f"no filing reports '{item}' for fiscal {year}")

    def _solve_original(self, it):
        op = self._from_report(self._issuers(it.companies[0]), it.reports[0], it.items[0], it.years[0], current=False)
        if op:
            return done("original", op.value, [op])
        return abstain("original", "line item not found in the named original report")

    def _solve_report_item(self, it):
        op = self._from_report(self._issuers(it.companies[0]), it.reports[0], it.items[0], it.years[0])
        if op:
            return done("report_item", op.value, [op])
        return abstain("report_item", "company, report or line item not in corpus")

    def _solve_delta(self, it):
        item, year = it.items[0], it.years[0]
        issuers = self._issuers(it.companies[0])
        for doc in self.corpus.annual_reports(issuers, it.reports[0]):
            issuer = doc["doc_id"].rsplit("_FY", 1)[0]
            revised = self.lookup.restatement(issuer, item, year, supersedes=doc["doc_id"])
            original = self.lookup.find_in_filing(doc["doc_id"], item, year)
            if revised and original:
                return done("delta", revised.value - original.value, [revised, original])
        return abstain("delta", "no amendment of that line item, or original amount not found")

    def _growth_pair(self, issuers, report, item, y0, y1):
        new = self._from_report(issuers, report, item, y1)
        old = self._from_report(issuers, report, item, y0)
        if new is None or old is None or old.value == 0:
            return None
        return _growth(new.value, old.value), [new, old]

    def _solve_growth_gap(self, it):
        issuers = self._issuers(it.companies[0])
        y0, y1 = it.years
        pairs = [self._growth_pair(issuers, it.reports[0], item, y0, y1) for item in it.items]
        if None in pairs:
            return abstain("growth_gap", "at least one operand is not disclosed")
        return done("growth_gap", pairs[0][0] - pairs[1][0], pairs[0][1] + pairs[1][1], digits=2)

    def _solve_peer_gap(self, it):
        y0, y1 = it.years
        pairs = [self._growth_pair(self._issuers(c), it.reports[0], item, y0, y1)
                 for c, item in zip(it.companies, it.items)]
        if None in pairs:
            return abstain("peer_gap", "at least one company does not disclose the item")
        return done("peer_gap", pairs[0][0] - pairs[1][0], pairs[0][1] + pairs[1][1], digits=2)

    def _solve_cagr(self, it):
        issuers = self._issuers(it.companies[0])
        (y0, y1), (r0, r1) = it.years, it.reports
        start = self._from_report(issuers, r0, it.items[0], y0)
        end = self._from_report(issuers, r1, it.items[0], y1)
        if start is None or end is None or y1 <= y0 or start.value == 0 or end.value / start.value <= 0:
            return abstain("cagr", "CAGR operands missing or undefined")
        value = ((end.value / start.value) ** (1.0 / (y1 - y0)) - 1.0) * 100.0
        return done("cagr", value, [start, end], digits=2)

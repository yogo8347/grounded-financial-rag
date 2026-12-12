"""Rule-based planner for free-form questions. Needs no model: used without an API key and for ablation."""
import re

from .retrieval import query_terms
from .symbolic import abstain, done
from .tables import row_labels
from .textutil import tokens

_CHANGE_PCT = re.compile(r"percent(?:age|ual)? (?:of )?(?:the )?(?:change|increase|decrease|growth|decline|reduction)|"
                         r"growth rate|\bgrowth (?:in|of)\b|percent(?:age)?\b.*\b(?:change|changed|increase|increased|"
                         r"decrease|decreased|grow|grew|decline|declined)\b|"
                         r"percent (?:did|has)\b|rate of (?:change|increase|growth|decrease)", re.I)
_SHARE = re.compile(r"percent(?:age)? of|as a (?:percent|percentage|portion|part)|what (?:portion|percent|percentage|"
                    r"share|fraction)|percent .* (?:to|compared|relative)", re.I)
_RATIO = re.compile(r"\bratio\b|how many times", re.I)
_AVERAGE = re.compile(r"\baverage\b(?! price| common| loan| balance)", re.I)
_DELTA = re.compile(r"\b(?:change|difference|increase|decrease|decline|grow|growth|how much more|spread|net change)\b", re.I)
_TOTAL = re.compile(r"\b(?:total|sum|combined)\b", re.I)
MIN_ROW_SCORE = 0.34


class HeuristicPlanner:
    def __init__(self, corpus, lookup, ranker):
        self.corpus, self.lookup, self.ranker = corpus, lookup, ranker

    def _rows(self, scope, terms):
        """Table rows ranked by how well their label (and page) match the question."""
        wanted = set(terms)
        out = []
        for doc_id in scope.doc_ids:
            ranked = self.ranker.rank(doc_id, terms)[:5]
            top = ranked[0][0] if ranked and ranked[0][0] > 0 else 1.0
            for score, number in ranked:
                page = self.corpus.page(doc_id, number)
                for i, row in enumerate(page.rows):
                    cells = [c for c in row.cells if not (1900 <= c.value <= 2099 and c.value == int(c.value))]
                    if not cells:
                        continue
                    best = 0.0
                    for label in row_labels(page, i, cells):
                        words = set(tokens(label))
                        if words:
                            overlap = len(words & wanted)
                            if overlap:
                                p, r = overlap / len(words), overlap / max(1, len(wanted))
                                best = max(best, 2 * p * r / (p + r) + 0.15 * p)
                    if best:
                        out.append((best + 0.15 * score / top, doc_id, page, i, cells))
        out.sort(key=lambda x: (-x[0], x[1], x[2].page, x[3]))
        return out

    def _operand(self, doc_id, page, cell):
        from .lookup import Operand
        op = Operand(cell.value, doc_id, page.page, cell.bbox, cell.text, cell.label)
        return self.lookup.authoritative(op, cell.label, cell.year) if cell.year else op

    @staticmethod
    def _by_year(cells, year, default):
        for c in cells:
            if c.year == year:
                return c
        return cells[default] if -len(cells) <= default < len(cells) else None

    def solve(self, intent, scope):
        question = intent.question
        terms = query_terms(question, scope.companies)
        rows = self._rows(scope, terms)
        if not rows or rows[0][0] < MIN_ROW_SCORE:
            return abstain("heuristic", "no table row matches the requested metric")
        years = sorted(intent.years or scope.years or [])
        two_periods = bool(_CHANGE_PCT.search(question) or _DELTA.search(question) or _AVERAGE.search(question))
        best = rows[0]
        if two_periods:                               # prefer a well-matched row that actually spans two periods
            for candidate in rows[:8]:
                dated = {c.year for c in candidate[4] if c.year}
                if candidate[0] >= 0.75 * rows[0][0] and len(candidate[4]) > 1 \
                        and (not years or not dated or set(years) & dated):
                    best = candidate
                    break
        _, doc_id, page, _, cells = best
        late = years[-1] if years else self.corpus.docs[doc_id]["fiscal_year"]
        early = years[0] if len(years) > 1 else late - 1
        digits = 4
        if _SHARE.search(question) and not _CHANGE_PCT.search(question) or _RATIO.search(question):
            part = self._by_year(cells, late, 0)
            whole = next((r for r in rows[1:12] if r[2].page == page.page and
                          any("total" in label for label in row_labels(r[2], r[3], r[4]))), None)
            other = whole or (rows[1] if len(rows) > 1 else None)
            if part is None or other is None:
                return abstain("heuristic", "second operand missing")
            total = self._by_year(other[4], late, 0)
            if total is None or total.value == 0:
                return abstain("heuristic", "second operand missing")
            scale = 1.0 if _RATIO.search(question) else 100.0
            return done("heuristic/share", part.value / total.value * scale,
                        [self._operand(doc_id, page, part), self._operand(other[1], other[2], total)], digits)
        new = self._by_year(cells, late, 0)
        old = self._by_year(cells, early, 1)
        if _CHANGE_PCT.search(question) or _DELTA.search(question) or _AVERAGE.search(question):
            if new is None or old is None or new is old:
                return abstain("heuristic", "two periods are required")
            ops = [self._operand(doc_id, page, new), self._operand(doc_id, page, old)]
            if _CHANGE_PCT.search(question):
                if ops[1].value == 0:
                    return abstain("heuristic", "zero base")
                return done("heuristic/pct_change", (ops[0].value - ops[1].value) / ops[1].value * 100, ops, digits)
            if _AVERAGE.search(question):
                return done("heuristic/average", (ops[0].value + ops[1].value) / 2, ops, digits)
            return done("heuristic/delta", ops[0].value - ops[1].value, ops, digits)
        if _TOTAL.search(question) and len(years) > 1:
            picked = [c for c in cells if c.year in years]
            if len(picked) > 1:
                ops = [self._operand(doc_id, page, c) for c in picked]
                return done("heuristic/sum", sum(o.value for o in ops), ops, digits)
        if new is None:
            return abstain("heuristic", "year column not found")
        op = self._operand(doc_id, page, new)
        return done("heuristic/lookup", op.value, [op], digits)

"""Exact line-item lookup and temporal authority resolution (latest amendment wins)."""
from dataclasses import dataclass

from .tables import row_labels
from .textutil import normalise


_GLYPH_WIDTH = {"(": 0.67, ")": 0.67, ",": 0.5, ".": 0.5, "-": 0.67, "%": 1.67, "*": 1.0, ";": 0.5, ":": 0.5}


def digits_box(bbox, text):
    """Tighten a word box to the printed digits, trimming "$", brackets and signs by their glyph widths."""
    first = next((i for i, ch in enumerate(text) if ch.isdigit() or ch == "."), None)
    if first is None:
        return bbox
    last = max(i for i, ch in enumerate(text) if ch.isdigit())
    widths = [_GLYPH_WIDTH.get(ch, 1.0) for ch in text]
    unit = (bbox[2] - bbox[0]) / sum(widths)
    return (bbox[0] + unit * sum(widths[:first]), bbox[1], bbox[2] - unit * sum(widths[last + 1:]), bbox[3])


@dataclass(frozen=True)
class Operand:
    value: float
    doc_id: str
    page: int
    bbox: tuple
    text: str
    label: str = ""

    def evidence(self):
        return {"doc_id": self.doc_id, "page": self.page,
                "bbox": [round(float(x), 2) for x in digits_box(self.bbox, self.text)]}


def _match_score(candidates, key):
    squashed = key.replace(" ", "")
    for depth, label in enumerate(candidates):
        if label == key:
            return 100 - depth
        if label.replace(" ", "") == squashed:
            return 90 - depth
    for depth, label in enumerate(candidates):
        # the label wraps above, or carries a short trailing unit such as "(in millions)"
        if label.startswith(key + " in "):
            return 70 - depth
    return 0


class Lookup:
    def __init__(self, corpus, resolve_amendments=True):
        self.corpus = corpus
        self.resolve_amendments = resolve_amendments

    def find_in_filing(self, doc_id, item, year):
        """Best cell for (line item, column year) in one filing, as originally printed there."""
        key = normalise(item)
        if not key:
            return None
        best, best_rank = None, None
        report_year = self.corpus.docs[doc_id]["fiscal_year"]
        words = key.split()
        for number, record in enumerate(self.corpus.search(doc_id), 1):
            if not all(w in record["squash"] for w in words):
                continue
            page = self.corpus.page(doc_id, number)
            for r_i, row in enumerate(page.rows):
                if not row.cells:
                    continue
                runs = {}
                for cell in row.cells:
                    runs.setdefault(cell.label, []).append(cell)
                for label, cells in runs.items():
                    candidates = row_labels(page, r_i, cells)
                    score = _match_score(candidates, key)
                    if not score:
                        continue
                    dated = [c for c in cells if c.year == year]
                    dated_exact = [c for c in dated if not c.is_pct] or dated
                    if dated_exact:
                        cell, quality = dated_exact[0], 2
                    elif all(c.year is None for c in cells) and 0 <= report_year - year < len(cells):
                        # no header found: annual-report convention, newest column first
                        cell, quality = cells[report_year - year], 1
                    else:
                        continue
                    rank = (score, quality, -page.page, -r_i)
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best = Operand(cell.value, doc_id, page.page, cell.bbox, cell.text, label)
        return best

    def restatement(self, issuer, item, year, after_date=None, supersedes=None):
        """Latest restated amount for a line item and year, optionally only from filings newer than a date."""
        key = normalise(item)
        squashed = key.replace(" ", "")
        for rec in reversed(self.corpus.restatements.get(issuer, [])):
            meta = self.corpus.docs[rec["doc_id"]]
            if rec["year"] != year or rec["key"].replace(" ", "") != squashed:
                continue
            if supersedes and meta.get("supersedes_doc_id") != supersedes:
                continue
            if after_date and meta["filing_date"] <= after_date:
                continue
            return Operand(rec["value"], rec["doc_id"], rec["page"], tuple(rec["bbox"]), rec["text"], rec["label"])
        return None

    def authoritative(self, operand, item, year):
        """Swap an originally printed figure for the revised one when a later filing restates it."""
        if operand is None or not self.resolve_amendments:
            return operand
        issuer = operand.doc_id.rsplit("_FY", 1)[0]
        filed = self.corpus.docs[operand.doc_id]["filing_date"]
        revised = self.restatement(issuer, item, year, after_date=filed)
        if revised is None:
            return operand
        superseded = self.corpus.docs[revised.doc_id].get("supersedes_doc_id")
        if superseded == operand.doc_id:
            return revised
        # a different year's report repeating the figure: revise only if it repeats the superseded amount
        original = self.find_in_filing(superseded, item, year) if superseded in self.corpus.docs else None
        return revised if original and abs(original.value - operand.value) < 1e-9 else operand

    def current(self, doc_id, item, year):
        return self.authoritative(self.find_in_filing(doc_id, item, year), item, year)

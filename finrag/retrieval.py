"""Scope a free-form question to filings, then rank their pages with BM25 (table-aware, no chunking)."""
import math
import re
from dataclasses import dataclass, field

from .textutil import normalise, tokens

K1, B = 1.4, 0.6


@dataclass
class Scope:
    doc_ids: list = field(default_factory=list)
    companies: list = field(default_factory=list)      # matched mentions
    years: list = field(default_factory=list)
    reason: str = ""                                   # set when the corpus cannot cover the question


def scope_question(corpus, intent):
    """Which filings may answer the question. Every named company must be covered, otherwise abstain."""
    if intent.companies:                               # "Company, annual report (Form 10-K) for fiscal year Y:"
        issuers = corpus.resolver.issuers(intent.companies[0])
        docs = corpus.annual_reports(issuers, intent.reports[0])
        if not docs:
            return Scope(reason="no annual report for that company and fiscal year")
        return Scope([d["doc_id"] for d in docs], list(intent.companies), intent.years or intent.reports)
    mentions = corpus.resolver.find(intent.question)
    if not mentions:
        return Scope(reason="no corpus company is named in the question")
    doc_ids, names = [], []
    years = intent.years
    for _, _, alias, issuers in mentions:
        if alias in names:
            continue
        names.append(alias)
        reports = corpus.annual_reports(issuers)
        if years:
            chosen = [d for d in reports if d["fiscal_year"] in years]
            for y in years:
                if not any(d["fiscal_year"] == y for d in chosen):
                    later = [d for d in reports if y < d["fiscal_year"] <= y + 2]
                    chosen += [d for d in later[:1] if d not in chosen]
        else:
            chosen = reports[-2:]
        if not chosen:
            return Scope(companies=names, years=years, reason=f"no filing of {alias} covers the requested year")
        doc_ids += [d["doc_id"] for d in chosen if d["doc_id"] not in doc_ids]
    return Scope(doc_ids, names, years)


def query_terms(question, companies=()):
    text = question
    for name in companies:
        text = re.sub(re.escape(name), " ", text, flags=re.I)
    return [t for t in tokens(text) if not re.fullmatch(r"(19|20)\d\d|\d", t) and len(t) > 1]


def query_phrases(question, companies=(), sizes=(2, 3, 4)):
    """Contiguous word sequences of the question (normalised), used for exact phrase matching."""
    text = question
    for name in companies:
        text = re.sub(re.escape(name) + r"(?:'s)?", " | ", text, flags=re.I)
    out = []
    for chunk in re.split(r"[|,.?;:()\"]|\b(?:and|between|from|to|in|by|did|was|were|what|the|of)\b", text, flags=re.I):
        words = [w for w in normalise(chunk).split() if not w.isdigit()]
        out += [tuple(words[i:i + n]) for n in sizes for i in range(len(words) - n + 1)]
    return out


class PageRanker:
    def __init__(self, corpus):
        self.corpus = corpus

    def rank(self, doc_id, terms, phrases=(), proximity=0.0, phrase_weight=0.0):
        """[(score, page_number)] for one filing, best first. The generated cover page is skipped.

        BM25 plus two table-aware signals: idf-weighted term coverage inside a few adjacent rows (a metric and
        its row label sit together) and exact phrases from the question found on the page.
        """
        records = self.corpus.search(doc_id)
        n = len(records)
        lengths = [sum(r["tf"].values()) for r in records]
        avg = sum(lengths) / max(1, n)
        unique = sorted(set(terms))
        df = {t: sum(1 for r in records if t in r["tf"]) for t in unique}
        scored = []
        for number, (record, length) in enumerate(zip(records, lengths), 1):
            if number == 1 and n > 1 and length < 60:
                continue
            score = 0.0
            for t in unique:
                f = record["tf"].get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * length / max(1.0, avg)))
            idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in unique if t in record["tf"]}
            if proximity and idf:
                present = set(idf)
                rows = [present.intersection(r.split()) for r in record["rows"]]
                score += proximity * max(sum(idf[t] for t in set().union(*rows[i:i + 4])) for i in range(len(rows)))
            if phrase_weight:
                score += phrase_weight * sum(len(words) for words in phrases if "".join(words) in record["squash"])
            scored.append((score, number))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored

    def best_window_coverage(self, doc_ids, terms, window=6):
        """Largest share of query terms found within a few consecutive rows: is the metric discussed at all?"""
        unique = set(terms)
        if not unique:
            return 1.0
        best = 0.0
        for doc_id in doc_ids:
            for record in self.corpus.search(doc_id):
                if len(unique.intersection(record["tf"])) / len(unique) <= best:
                    continue                       # this page cannot beat the best window seen so far
                row_terms = [unique.intersection(r.split()) for r in record["rows"]]
                for i in range(len(row_terms)):
                    best = max(best, len(set().union(*row_terms[i:i + window])) / len(unique))
        return best

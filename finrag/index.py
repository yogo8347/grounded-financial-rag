"""Offline index: one compressed word file per filing, plus parsed restatements and metadata."""
import gzip
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .companies import CompanyResolver
from .extract import extract_document
from .tables import build_page, group_rows
from .textutil import normalise, parse_number, tokens

INDEX_VERSION = 4
_PERIOD_RE = re.compile(r"^(?:fiscal|fy)\s*((?:19|20)\d\d)$", re.I)


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_restatements(words):
    """Rows of a 10-K/A or 8-K 4.02 table: line item | Fiscal YYYY | restated value."""
    records, label_parts, started = [], [], False
    for row in group_rows(words):
        texts = [w[4] for w in row.words]
        joined = " ".join(texts)
        if not started:
            started = "restated" in joined.lower() and texts[-1].lower() == "restated"
            continue
        if joined.lower().startswith("notes to restated"):
            break
        hit = next((i for i, t in enumerate(texts[:-1]) if t.lower() in ("fiscal", "fy")
                    and re.fullmatch(r"(?:19|20)\d\d", texts[i + 1])), None)
        if hit is None:
            label_parts.append(joined)
            continue
        label = " ".join(label_parts + texts[:hit]).strip()
        for w in row.words[hit + 2:]:
            parsed = parse_number(w[4])
            if parsed and label:
                records.append({"label": label, "key": normalise(label), "year": int(texts[hit + 1]),
                                "value": parsed[0], "text": w[4], "bbox": w[:4]})
                label_parts = []
                break
        else:
            label_parts = texts[:hit]
    return records


def search_record(words):
    """Precomputed per-page search data, so queries only build table models for pages they actually need."""
    rows = [tokens(" ".join(w[4] for w in row.words)) for row in group_rows(words)]
    tf = Counter(t for row in rows for t in row)
    return {"squash": normalise(" ".join(w[4] for w in words)).replace(" ", ""),
            "tf": tf, "rows": [" ".join(sorted(set(r))) for r in rows]}


def _index_one(args):
    meta, data_dir, out_dir, filter_injection = args
    pages, removed = extract_document(Path(data_dir) / meta["file"], filter_injection)
    for suffix, data in (("words", pages), ("search", [search_record(w) for w in pages])):
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        (Path(out_dir) / "docs" / f"{meta['doc_id']}.{suffix}.json.gz").write_bytes(gzip.compress(payload, 5, mtime=0))
    restated = []
    if meta["doc_type"] != "10-K":
        for page_no, words in enumerate(pages, 1):
            for rec in parse_restatements(words):
                rec.update(doc_id=meta["doc_id"], page=page_no)
                restated.append(rec)
    return meta["doc_id"], removed, restated


def build_index(data_dir, index_dir, workers=None, filter_injection=True):
    start = time.time()
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    (index_dir / "docs").mkdir(parents=True, exist_ok=True)
    docs = read_jsonl(data_dir / "corpus_index.jsonl")
    jobs = [(d, str(data_dir), str(index_dir), filter_injection) for d in docs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_index_one, jobs, chunksize=4))
    manifest = {
        "version": INDEX_VERSION,
        "filter_injection": filter_injection,
        "docs": docs,
        "restatements": [r for _, _, recs in results for r in recs],
        "injected_lines_removed": sum(n for _, n, _ in results),
        "build_time_s": round(time.time() - start, 2),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def index_is_current(data_dir, index_dir, filter_injection=True):
    path = Path(index_dir) / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return (manifest.get("version") == INDEX_VERSION and manifest.get("filter_injection") == filter_injection
            and manifest.get("docs") == read_jsonl(Path(data_dir) / "corpus_index.jsonl"))


class Corpus:
    """Read-only view over the index. Page models are built lazily and cached; safe for concurrent use."""

    def __init__(self, index_dir):
        self.index_dir = Path(index_dir)
        self.manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.docs = {d["doc_id"]: d for d in self.manifest["docs"]}
        self.resolver = CompanyResolver(self.manifest["docs"])
        self.by_issuer = {}
        for d in self.manifest["docs"]:
            self.by_issuer.setdefault(d["doc_id"].rsplit("_FY", 1)[0], []).append(d)
        for group in self.by_issuer.values():
            group.sort(key=lambda d: (d["fiscal_year"], d["filing_date"], d["doc_id"]))
        self.restatements = {}
        for rec in self.manifest["restatements"]:
            issuer = rec["doc_id"].rsplit("_FY", 1)[0]
            self.restatements.setdefault(issuer, []).append(rec)
        for group in self.restatements.values():
            group.sort(key=lambda r: (self.docs[r["doc_id"]]["filing_date"], r["doc_id"]))
        self._words, self._search, self._pages = {}, {}, {}
        self._lock = threading.RLock()

    def _load(self, cache, doc_id, suffix):
        data = cache.get(doc_id)
        if data is None:
            with self._lock:
                data = cache.get(doc_id)
                if data is None:
                    path = self.index_dir / "docs" / f"{doc_id}.{suffix}.json.gz"
                    data = cache[doc_id] = json.loads(gzip.decompress(path.read_bytes()))
        return data

    def search(self, doc_id):
        """Per-page search records: squashed text, term counts and per-row term strings."""
        return self._load(self._search, doc_id, "search")

    def page(self, doc_id, number):
        """Table model of one page (1-based), built on first use and cached."""
        model = self._pages.get((doc_id, number))
        if model is None:
            words = self._load(self._words, doc_id, "words")[number - 1]
            with self._lock:
                model = self._pages.get((doc_id, number))
                if model is None:
                    model = self._pages[(doc_id, number)] = build_page(doc_id, number, words)
        return model

    def annual_reports(self, issuers, fiscal_year=None):
        out = [d for i in issuers for d in self.by_issuer.get(i, []) if d["doc_type"] == "10-K"]
        if fiscal_year is not None:
            out = [d for d in out if d["fiscal_year"] == fiscal_year]
        return out

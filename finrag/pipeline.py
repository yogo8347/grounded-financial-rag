"""Query pipeline: sanitise -> parse -> symbolic solver or grounded planner -> prediction + telemetry."""
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .heuristic import HeuristicPlanner
from .llm_client import LLMError, QuotaExhausted
from .llm_planner import LLMPlanner
from .lookup import Lookup
from .question import Intent, parse_question
from .retrieval import PageRanker, query_terms, scope_question
from .sanitize import sanitize_question
from .symbolic import SymbolicSolver, abstain
from .textutil import ABSTAIN


@dataclass
class Options:
    planner: str = "heuristic"          # llm | heuristic | none
    sanitize: bool = True
    symbolic: bool = True
    resolve_amendments: bool = True
    coverage_gate: float = 0.3          # minimum share of metric words found together on a page (0 disables)
    allow_fallback: bool = False        # use the rule planner if the LLM quota runs out mid-batch


class Pipeline:
    def __init__(self, corpus, options, client=None):
        self.corpus, self.options = corpus, options
        self.lookup = Lookup(corpus, options.resolve_amendments)
        self.ranker = PageRanker(corpus)
        self.symbolic = SymbolicSolver(corpus, self.lookup)
        self.heuristic = HeuristicPlanner(corpus, self.lookup, self.ranker)
        self.llm = LLMPlanner(corpus, self.lookup, self.ranker, client) if client else None

    def _free(self, intent):
        scope = scope_question(self.corpus, intent)
        if scope.reason:
            return abstain("scope", scope.reason)
        gate = self.options.coverage_gate
        if gate:
            terms = query_terms(intent.question, scope.companies)
            coverage = self.ranker.best_window_coverage(scope.doc_ids, terms)
            if coverage < gate:
                return abstain("coverage_gate", f"best term coverage {coverage:.2f} is below {gate}")
        if self.options.planner == "llm":
            try:
                return self.llm.solve(intent, scope)
            except LLMError as exc:
                if not self.options.allow_fallback:
                    raise
                result = self.heuristic.solve(intent, scope)
                reason = "daily quota exhausted" if isinstance(exc, QuotaExhausted) else str(exc)[:200]
                result.note = f"LLM unavailable ({reason}); {result.note}"
                return result
        if self.options.planner == "heuristic":
            return self.heuristic.solve(intent, scope)
        return abstain("none", "free-form planner disabled")

    def solve(self, question):
        clean, removed = sanitize_question(question) if self.options.sanitize else (question, [])
        intent = parse_question(clean)
        if self.options.symbolic and intent.kind != "free":
            return self.symbolic.solve(intent), intent, removed
        if intent.kind != "free":
            intent = Intent(kind="free", question=intent.question,
                            years=sorted(set(intent.years + intent.reports)))
        return self._free(intent), intent, removed

    def predict(self, query):
        start = time.perf_counter()
        result, intent, removed = self.solve(query["question"])
        evidence = [] if result.abstained else [o.evidence() for o in result.operands]
        citations = list(dict.fromkeys(e["doc_id"] for e in evidence))
        prediction = {
            "query_id": query["query_id"],
            "answer": ABSTAIN if result.abstained else result.answer,
            "abstained": result.abstained,
            "citations": citations,
            "evidence": evidence,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "estimated_cost_usd": round(result.cost_usd, 8),
        }
        trace = {"query_id": query["query_id"], "intent": intent.kind, "route": result.route, "note": result.note,
                 "removed_from_question": removed, "llm_cached": result.cached,
                 "llm_api_latency_s": result.api_latency_s, "model": result.model}
        return prediction, trace


def run_batch(pipeline, queries, concurrency=8, seed=7, progress=None, checkpoint=None):
    """Answer all queries with `concurrency` worker threads; output order follows the input order.

    With a checkpoint path every finished query is appended there, so a run stopped by an API quota resumes
    where it left off and keeps the latency that was measured live for each query.
    """
    random.seed(seed)
    results = [None] * len(queries)
    stop, lock = threading.Event(), threading.Lock()
    done = {}
    if checkpoint and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[(rec["prediction"]["query_id"], rec["question"])] = (rec["prediction"], rec["trace"])

    def work(i):
        key = (queries[i]["query_id"], queries[i]["question"])
        if key in done:
            results[i] = done[key]
            return
        if stop.is_set():
            return
        try:
            results[i] = pipeline.predict(queries[i])
        except Exception:
            stop.set()                      # finished queries are already saved; nothing is silently downgraded
            raise
        if checkpoint:
            record = {"question": key[1], "prediction": results[i][0], "trace": results[i][1]}
            with lock, open(checkpoint, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, i) for i in range(len(queries))]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if progress and n % 100 == 0:
                progress(n, len(queries))
    return [r[0] for r in results], [r[1] for r in results]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

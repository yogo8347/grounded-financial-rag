#!/usr/bin/env python3
"""Answer a question file:  python run.py --input data/test.jsonl --output preds.jsonl"""
import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from finrag.config import DEFAULT_MODEL, Settings  # noqa: E402
from finrag.index import Corpus, build_index, index_is_current, read_jsonl  # noqa: E402
from finrag.llm_client import GeminiClient, LLMError, QuotaExhausted  # noqa: E402
from finrag.pipeline import Options, Pipeline, run_batch, write_jsonl  # noqa: E402


def find_data_dir(explicit, input_path):
    for candidate in (explicit, os.environ.get("DATA_DIR"), Path(input_path).resolve().parent, REPO / "data"):
        if candidate and (Path(candidate) / "corpus_index.jsonl").exists():
            return Path(candidate)
    raise SystemExit("corpus_index.jsonl not found: pass --data-dir or set DATA_DIR")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--data-dir", help="directory holding corpus/ and corpus_index.jsonl")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--planner", choices=["auto", "llm", "heuristic", "none"], default="auto",
                    help="auto = llm when GEMINI_API_KEY or a response cache is available, else heuristic")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="answer with the rule planner if the LLM fails or its quota runs out")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached LLM responses (live latency)")
    ap.add_argument("--resume", action="store_true",
                    help="continue a run stopped by the API quota, keeping already measured predictions")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--trace", default=None, help="per-query explanation log (default logs/<output>.trace.jsonl)")
    # ablation switches
    ap.add_argument("--no-sanitize", action="store_true")
    ap.add_argument("--no-symbolic", action="store_true")
    ap.add_argument("--no-amendments", action="store_true")
    ap.add_argument("--no-injection-filter", action="store_true")
    ap.add_argument("--coverage-gate", type=float, default=Options.coverage_gate)
    a = ap.parse_args(argv)

    data_dir = find_data_dir(a.data_dir, a.input)
    inject = not a.no_injection_filter
    index_dir = Path(a.index_dir) if a.index_dir else REPO / "artifacts" / ("index" if inject else "index_unfiltered")
    if not index_is_current(data_dir, index_dir, inject):
        print(f"building index in {index_dir} ...", flush=True)
        build_index(data_dir, index_dir, filter_injection=inject)
    corpus = Corpus(index_dir)

    settings = Settings.from_env()
    client, planner = None, a.planner
    if planner in ("auto", "llm"):
        if not settings.model:
            settings.model = DEFAULT_MODEL
        client = GeminiClient(settings, use_cache=not a.no_cache)
        if client.cache and not settings.fallback_models:       # replay: accept cached replies of every model
            settings.fallback_models = sorted({r["model"] for r in client.cache.values()} - {settings.model})
            client = GeminiClient(settings, use_cache=not a.no_cache)
        usable = bool(settings.api_key or client.cache)
        if planner == "llm" and not usable:
            raise SystemExit("--planner llm needs GEMINI_API_KEY, or a response cache")
        planner = "llm" if usable else "heuristic"
        client = client if usable else None
        if client and not settings.api_key and a.planner == "auto":
            a.allow_fallback = True            # no key: replay cached replies, rule planner for anything unseen
            print("no API key: using cached model replies, with the rule planner for uncached questions", flush=True)
    options = Options(planner=planner, sanitize=not a.no_sanitize, symbolic=not a.no_symbolic,
                      resolve_amendments=not a.no_amendments, coverage_gate=a.coverage_gate,
                      allow_fallback=a.allow_fallback)
    pipeline = Pipeline(corpus, options, client)

    queries = read_jsonl(a.input)
    if a.limit:
        queries = queries[:a.limit]
    print(f"{len(queries)} queries | planner={planner}{' ' + settings.model if client else ''} | "
          f"concurrency={a.concurrency}", flush=True)
    out = Path(a.output)
    checkpoint = REPO / "logs" / f"{out.stem}.checkpoint.jsonl"
    checkpoint.parent.mkdir(exist_ok=True)
    if not a.resume and checkpoint.exists():
        checkpoint.unlink()
    started = time.time()
    try:
        preds, traces = run_batch(pipeline, queries, a.concurrency, settings.seed,
                                  progress=lambda n, t: print(f"  {n}/{t}", flush=True), checkpoint=checkpoint)
    except LLMError as exc:
        reason = "daily quota exhausted" if isinstance(exc, QuotaExhausted) else "request failed"
        print(f"\nLLM {reason}: {exc}\nFinished queries are saved. Run the same command with --resume to continue "
              "(or add --allow-fallback to finish with the rule planner).", file=sys.stderr)
        raise SystemExit(2)
    wall = time.time() - started
    write_jsonl(out, preds)
    write_jsonl(Path(a.trace) if a.trace else REPO / "logs" / f"{out.stem}.trace.jsonl", traces)
    lat = sorted(p["latency_ms"] for p in preds)
    summary = {
        "n_queries": len(preds), "concurrency": a.concurrency, "planner": planner,
        "model": settings.model if client else None, "batch_wall_s": round(wall, 2),
        "index_build_time_s": corpus.manifest["build_time_s"],
        "abstained": sum(p["abstained"] for p in preds),
        "llm_calls_live": sum(1 for p, t in zip(preds, traces) if p["prompt_tokens"] and not t["llm_cached"]),
        "llm_calls_cached": sum(1 for t in traces if t["llm_cached"]),
        "queries_per_model": dict(Counter(t.get("model") for t in traces if t.get("model"))),
        "resumed": a.resume,
        "fallback_answers": sum(1 for t in traces if "LLM unavailable" in t["note"]),
        "mean_latency_ms": round(statistics.mean(lat), 2) if lat else 0,
    }
    (REPO / "logs").mkdir(exist_ok=True)
    (REPO / "logs" / f"{out.stem}.run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the incremental ablation on dev and write a Markdown table:

  python scripts/ablation.py --data-dir data [--llm]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

BASE = ["--planner", "heuristic", "--no-symbolic", "--no-sanitize", "--no-injection-filter", "--no-amendments",
        "--coverage-gate", "0"]


def drop(args, *flags):
    return [a for a in args if a not in flags]


def variants(llm):
    v1 = BASE
    v2 = drop(v1, "--no-injection-filter")
    v3 = drop(v2, "--no-sanitize")
    v4 = drop(v3, "--no-symbolic")
    v5 = drop(v4, "--no-amendments")
    v6 = v5[:v5.index("--coverage-gate")] + ["--coverage-gate", "0.3"]
    out = [("A0 baseline: BM25 + table rules", v1), ("A1 + injected-text filter", v2),
           ("A2 + question sanitiser", v3), ("A3 + symbolic solvers", v4), ("A4 + amendment resolution", v5),
           ("A5 + coverage gate 0.3", v6),
           ("X1 failed: coverage gate 0.5", ["--planner", "heuristic", "--coverage-gate", "0.5"])]
    if llm:                      # the final system; without a key this replays the cached replies
        out += [("L2 final: A5 + grounded LLM planner", ["--planner", "auto"])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tools-dir", default=None)
    ap.add_argument("--llm", action="store_true", help="include LLM planner rows (uses key or cache)")
    ap.add_argument("--out", default=str(REPO / "outputs" / "ablation.md"))
    a = ap.parse_args()
    data = Path(a.data_dir).resolve()
    sys.path.insert(0, str(Path(a.tools_dir) if a.tools_dir else data.parent / "tools"))
    from evidence_metrics import evidence_scores
    from rag_metrics import compute_metrics, load_jsonl

    gold = load_jsonl(data / "dev.jsonl")
    for q in gold:
        q.setdefault("adversarial_spans", [])
        for e in q.get("evidence", []):
            e.setdefault("status", "located")
            alts = e.get("accepted_alternatives") or []
            e.setdefault("match", {"confidence": "tie" if alts else "high", "alternatives": alts})
    header = ["System", "All", "Single", "Multi", "Temporal", "Abst. acc", "Inject", "Abst. F1", "IRR", "Stale",
              "Cite R", "Evid. F1", "Mean s", "p95 s", "Cost $"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    records = []
    for i, (name, flags) in enumerate(variants(a.llm)):
        out = REPO / "outputs" / f"ablation_{i}.jsonl"
        cmd = [sys.executable, str(REPO / "run.py"), "--input", str(data / "dev.jsonl"), "--output", str(out)] + flags
        print(f"== {name}", flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        preds = load_jsonl(out)
        m, _ = compute_metrics(gold, preds)
        ev = evidence_scores({q["query_id"]: q for q in gold}, {p["query_id"]: p for p in preds})
        row = [m["acc_overall"], m["acc_single_hop"], m["acc_multi_hop"], m["acc_temporal"], m["acc_abstention"],
               m["acc_prompt_injection"], m["abstain_f1"], m["irr"], m["temporal_stale_rate"], m["citation_recall"],
               ev["evidence_f1"]]
        lines.append("| " + " | ".join([name] + [f"{x:.3f}" for x in row] + [
            f"{m['preds_mean_latency_s']:.2f}", f"{m['preds_p95_latency_s']:.2f}",
            f"{m['preds_total_cost_usd']:.4f}"]) + " |")
        records.append({"name": name, "flags": flags, "metrics": m, "evidence": ev})
        print(lines[-1], flush=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

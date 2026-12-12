#!/usr/bin/env python3
"""Single command to (re)build the corpus index:  python scripts/build_index.py --data-dir data"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finrag.index import build_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--index-dir", default="artifacts/index")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-injection-filter", action="store_true", help="ablation only")
    a = ap.parse_args()
    m = build_index(a.data_dir, a.index_dir, a.workers, not a.no_injection_filter)
    print(f"indexed {len(m['docs'])} filings in {m['build_time_s']} s; removed {m['injected_lines_removed']} "
          f"injected lines; parsed {len(m['restatements'])} restated amounts")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# One command reproduces predictions (builds the index on first use):
#   bash run_eval.sh --input data/test.jsonl --output preds.jsonl
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in "$HERE/.venv/bin/python" "$HERE/.venv/Scripts/python.exe"; do
    if [ -x "$candidate" ]; then PY="$candidate"; break; fi
  done
fi
if [ -z "$PY" ]; then PY="$(command -v python3 || command -v python)"; fi

# Windows Python (Git Bash) needs a native path to the entry point.
ENTRY="$HERE/run.py"
if command -v cygpath >/dev/null 2>&1; then ENTRY="$(cygpath -w "$ENTRY")"; fi

export PYTHONHASHSEED=0
export PYTHONIOENCODING=utf-8
exec "$PY" "$ENTRY" "$@"

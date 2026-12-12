#!/usr/bin/env python3
"""Verify the Gemini key and model before spending quota:  python scripts/check_llm.py [--model NAME]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finrag.config import Settings  # noqa: E402
from finrag.llm_client import GeminiClient, LLMError  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="model to test; defaults to GEMINI_MODEL")
    a = ap.parse_args()
    s = Settings.from_env()
    if not s.api_key:
        raise SystemExit("No key found. Put GEMINI_API_KEY=... in the .env file next to run.py")
    s.model = a.model or s.model
    client = GeminiClient(s, use_cache=False)
    try:
        models = client.list_models()
    except Exception as exc:  # report any transport or auth failure plainly
        raise SystemExit(f"key rejected or network failure: {exc}")
    print("key accepted. Text models available to this key:")
    for name in models:
        if name.startswith("gemini"):
            print("  ", name)
    if not s.model:
        raise SystemExit("\nSet GEMINI_MODEL in .env (a flash-lite model has the largest free quota), then rerun.")
    s.cache_path = s.usage_log_path.parent / "check_llm_cache.jsonl"
    try:
        rec = client.generate('Reply with JSON {"ok": true} only.', "ping", tag="check")
    except LLMError as exc:
        raise SystemExit(f"model {s.model} failed: {exc}")
    print(f"\nmodel {s.model} answered {rec['text']!r}; tokens in/out {rec['prompt_tokens']}/"
          f"{rec['completion_tokens']}; {rec['api_latency_s']} s")
    if s.prices() == (None, None):
        print("No list price known for this model: set LLM_PRICE_INPUT and LLM_PRICE_OUTPUT (USD per 1M tokens).")


if __name__ == "__main__":
    main()

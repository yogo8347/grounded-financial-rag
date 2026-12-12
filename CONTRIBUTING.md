# Contributing

Thanks for taking a look. This project answers questions about financial filings without letting the model type a number, so changes are judged on whether they keep that promise.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
python -m unittest discover -s tests
```

All tests must pass on CPU with no API key. Anything that needs a Gemini key stays behind an environment variable and is never committed.

## Ground rules

- Numbers in an answer must come from the symbolic engine, never from model text.
- If evidence is missing, the system abstains. Do not add fallbacks that guess.
- Add or update a test with every behaviour change.
- Keep `.env` and any API key out of commits.
- Do not add assignment data or answer keys to the repo.

## Pull requests

1. Branch from `main`, one change per branch.
2. Keep the diff small and explain the why in the description.
3. Wait for CI to go green before merging.

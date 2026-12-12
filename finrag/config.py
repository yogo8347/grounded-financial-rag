"""Runtime settings, read from the environment (optionally from a local, untracked .env file)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Used when GEMINI_MODEL is not set.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# USD per million tokens (input, output) at list price; override with LLM_PRICE_INPUT / LLM_PRICE_OUTPUT.
LIST_PRICES = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash": (1.50, 9.00),            # third-party listing; not on the official page read
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-robotics-er-2-preview": (1.00, 5.00),  # list price through 31 Dec 2026
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.7-flash": (0.75, 3.75),            # not listed: priced like the neighbouring 3.6 and 3.8 Flash
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),     # list price through 31 Dec 2026
}


def load_dotenv(path=REPO_ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass
class Settings:
    api_key: str = ""
    model: str = ""
    fallback_models: list = field(default_factory=list)   # used, in order, once a model's daily quota is spent
    rpm: float = 15.0
    price_input: float = None
    price_output: float = None
    api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    cache_path: Path = REPO_ROOT / "artifacts" / "llm_cache.jsonl"
    usage_log_path: Path = REPO_ROOT / "logs" / "llm_usage.jsonl"
    seed: int = 7
    thinking: str = "low"             # Gemini 3.x thinking level: minimal | low | medium | high; "" = model default

    @classmethod
    def from_env(cls):
        load_dotenv()
        env = os.environ.get
        s = cls(api_key=env("GEMINI_API_KEY", "") or env("GOOGLE_API_KEY", ""), model=env("GEMINI_MODEL", ""))
        s.rpm = float(env("LLM_RPM") or s.rpm)
        s.thinking = env("GEMINI_THINKING", s.thinking)
        if env("LLM_PRICE_INPUT"):
            s.price_input = float(env("LLM_PRICE_INPUT"))
        if env("LLM_PRICE_OUTPUT"):
            s.price_output = float(env("LLM_PRICE_OUTPUT"))
        s.fallback_models = [m.strip() for m in env("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
        if env("LLM_CACHE"):
            s.cache_path = Path(env("LLM_CACHE"))
        return s

    def models(self):
        return [self.model] + [m for m in self.fallback_models if m != self.model]

    def prices(self, model=None):
        """List price of `model`; the environment overrides apply to the primary model only."""
        model = model or self.model
        base = LIST_PRICES.get(model, (None, None))
        if model != self.model:
            return base
        return (self.price_input if self.price_input is not None else base[0],
                self.price_output if self.price_output is not None else base[1])

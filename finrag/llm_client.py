"""Minimal Gemini REST client: rate limiting, retries, deterministic response cache and raw usage log."""
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request


MAX_FAILURES = 6            # server or network errors before giving up
MAX_THROTTLED = 40          # per-minute limit replies before giving up (low-quota models are throttled often)


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The daily request quota is used up. Cached answers stay valid; rerun later to resume."""


class RateLimiter:
    def __init__(self, rpm):
        self.interval = 60.0 / max(rpm, 0.1)
        self._next = 0.0
        self._lock = threading.Lock()

    def acquire(self):
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        wait = slot - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        return max(0.0, wait)


class GeminiClient:
    def __init__(self, settings, use_cache=True):
        self.settings = settings
        self.use_cache = use_cache
        self.limiters = {m: RateLimiter(settings.rpm) for m in settings.models()}   # limits are per model
        self._lock = threading.Lock()
        self.cache = {}
        self.exhausted = set()                   # models whose daily quota is spent
        if use_cache and settings.cache_path.exists():
            for line in settings.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec

    # ------------------------------------------------------------------ transport
    def _request(self, url, body=None, timeout=90):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={
            "Content-Type": "application/json", "x-goog-api-key": self.settings.api_key})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), dict(resp.headers)

    def list_models(self):
        out, token = [], ""
        while True:
            url = f"{self.settings.api_base}/models?pageSize=200" + (f"&pageToken={token}" if token else "")
            payload, _ = self._request(url)
            out += [m["name"].split("/", 1)[1] for m in payload.get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = payload.get("nextPageToken", "")
            if not token:
                return out

    def _key(self, model, system, prompt):
        blob = json.dumps([model, self.settings.seed, self.settings.thinking, system, prompt],
                          ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ generation
    def generate(self, system, prompt, tag=""):
        """Returns a record: text, model, prompt_tokens, completion_tokens, cached, ...

        A cached reply from any configured model is reused first. Otherwise the primary model is called, moving to
        the next configured model only when the daily quota of the current one is spent.
        """
        models = self.settings.models()
        if self.use_cache:
            for model in models:
                key = self._key(model, system, prompt)
                if key in self.cache:
                    return dict(self.cache[key], cached=True)
        if not self.settings.api_key:
            raise LLMError("no API key and no cached response for this prompt")
        last = None
        for model in models:
            if model in self.exhausted:
                continue
            try:
                return self._call(model, system, prompt, tag)
            except QuotaExhausted as exc:
                self.exhausted.add(model)
                last = last or exc
            except LLMError as exc:              # busy or failing model: try the next one for this prompt
                last = exc
        raise last or QuotaExhausted("daily quota exhausted for every configured model")

    def _call(self, model, system, prompt, tag):
        key = self._key(model, system, prompt)
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "seed": self.settings.seed, "maxOutputTokens": 8192,
                                 "responseMimeType": "application/json"},
        }
        if self.settings.thinking and model.startswith("gemini-3"):      # 2.5 models reject thinkingLevel
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.settings.thinking}
        url = f"{self.settings.api_base}/models/{model}:generateContent"
        waited, last, failures, throttled = 0.0, "", 0, 0
        while failures < MAX_FAILURES and throttled < MAX_THROTTLED:
            if model in self.exhausted:          # another thread found the quota spent while this one waited
                raise QuotaExhausted(f"daily quota exhausted for {model}")
            waited += self.limiters[model].acquire()
            start = time.monotonic()
            try:
                payload, headers = self._request(url, body)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                last = f"HTTP {exc.code}: {detail[:300]}"
                if exc.code == 429:
                    if re.search(r"PerDay", detail):
                        self.exhausted.add(model)
                        raise QuotaExhausted(last) from exc
                    throttled += 1                   # a per-minute limit: wait and try again
                    delay = re.search(r'"retryDelay":\s*"(\d+)', detail)
                    time.sleep(int(delay.group(1)) + 1 if delay else min(60, 10 * throttled))
                    continue
                if exc.code >= 500:
                    failures += 1
                    time.sleep(2 ** failures)
                    continue
                raise LLMError(last) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = str(exc)
                failures += 1
                time.sleep(2 ** failures)
                continue
            usage = payload.get("usageMetadata", {})
            candidate = (payload.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", [])
                           if not p.get("thought"))
            record = {
                "key": key, "tag": tag, "model": model, "text": text,
                "request_id": payload.get("responseId") or headers.get("x-request-id", ""),
                "prompt_tokens": usage.get("promptTokenCount", 0),
                "completion_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
                "finish_reason": candidate.get("finishReason", ""),
                "api_latency_s": round(time.monotonic() - start, 3), "queue_wait_s": round(waited, 3),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._store(record)
            return dict(record, cached=False)
        raise LLMError(f"request failed after retries: {last}")

    def _store(self, record):
        with self._lock:
            self.cache[record["key"]] = record
            for path, rec in ((self.settings.cache_path, record),
                              (self.settings.usage_log_path, {k: v for k, v in record.items() if k != "text"})):
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

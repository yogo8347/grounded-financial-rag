"""The LLM client and planner against a local stand-in for the Gemini REST API (no key, no network)."""
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finrag.config import Settings  # noqa: E402
from finrag.llm_client import GeminiClient, LLMError, QuotaExhausted  # noqa: E402
from finrag.llm_planner import LLMPlanner  # noqa: E402


class FakeGemini(BaseHTTPRequestHandler):
    script, seen = [], []

    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"models": [{"name": "models/gemini-test",
                                     "supportedGenerationMethods": ["generateContent"]}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeGemini.seen.append((self.path, self.headers.get("x-goog-api-key"), body))
        status, payload = FakeGemini.script.pop(0)
        self._send(status, payload)


def reply(text, prompt=100, out=10, thought=0):
    return 200, {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                 "responseId": "resp-1", "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": out,
                                                           "thoughtsTokenCount": thought}}


def quota(kind, delay="0s"):
    return 429, {"error": {"code": 429, "details": [{"violations": [{"quotaId": f"GenerateRequests{kind}"}]},
                                                    {"retryDelay": delay}]}}


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGemini)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeGemini.script, FakeGemini.seen = [], []
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(api_key="test-key", model="gemini-test", rpm=6000, price_input=0.1,
                                 price_output=0.4, api_base=f"http://127.0.0.1:{self.server.server_port}/v1beta",
                                 cache_path=root / "cache.jsonl", usage_log_path=root / "usage.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_request_usage_log_and_cache(self):
        FakeGemini.script = [reply('{"a": 1}', 120, 8, 4)]
        client = GeminiClient(self.settings)
        first = client.generate("sys", "prompt")
        second = GeminiClient(self.settings).generate("sys", "prompt")       # fresh process: served from disk
        self.assertEqual((first["cached"], second["cached"], len(FakeGemini.seen)), (False, True, 1))
        self.assertEqual((first["prompt_tokens"], first["completion_tokens"]), (120, 12))
        path, key, body = FakeGemini.seen[0]
        self.assertEqual((path, key), ("/v1beta/models/gemini-test:generateContent", "test-key"))
        self.assertEqual(body["generationConfig"]["temperature"], 0)
        log = self.settings.usage_log_path.read_text(encoding="utf-8")
        self.assertIn("resp-1", log)
        self.assertNotIn("test-key", log + self.settings.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(client.list_models(), ["gemini-test"])

    def test_minute_limit_is_retried(self):
        FakeGemini.script = [quota("PerMinute"), reply("{}")]
        self.assertEqual(GeminiClient(self.settings).generate("s", "p")["text"], "{}")

    def test_daily_limit_raises(self):
        FakeGemini.script = [quota("PerDayPerProject")]
        client = GeminiClient(self.settings)
        with self.assertRaises(QuotaExhausted):
            client.generate("s", "p")
        with self.assertRaises(QuotaExhausted):          # no further requests are sent
            client.generate("s", "q")
        self.assertEqual(len(FakeGemini.seen), 1)

    def test_hands_over_to_fallback_model(self):
        self.settings.fallback_models = ["gemini-backup"]
        FakeGemini.script = [quota("PerDayPerProject"), reply('{"m": 2}'), reply('{"m": 3}')]
        client = GeminiClient(self.settings)
        first, second = client.generate("s", "p"), client.generate("s", "q")
        self.assertEqual((first["model"], second["model"]), ("gemini-backup", "gemini-backup"))
        self.assertEqual([path.split("/")[-1].split(":")[0] for path, _, _ in FakeGemini.seen],
                         ["gemini-test", "gemini-backup", "gemini-backup"])
        self.assertTrue(GeminiClient(self.settings).generate("s", "p")["cached"])

    def test_bad_key_raises(self):
        FakeGemini.script = [(400, {"error": {"message": "API key not valid"}})]
        with self.assertRaises(LLMError):
            GeminiClient(self.settings).generate("s", "p")

    def test_missing_key_without_cache(self):
        self.settings.api_key = ""
        with self.assertRaises(LLMError):
            GeminiClient(self.settings).generate("s", "p")


class PlannerReplies(unittest.TestCase):
    def setUp(self):
        self.planner = LLMPlanner(None, None, None, None)
        cell = type("C", (), {"value": 1250.0})()
        other = type("C", (), {"value": 1600.0})()
        self.refs = {"n1": (None, 0, cell), "n2": (None, 0, other)}
        from finrag.lookup import Operand
        self.planner._operand = lambda ref, original: Operand(ref[2].value, "D", 1, (0, 0, 10, 10), "1")

    def run_reply(self, text, question="percentage change?"):
        return self.planner._interpret({"text": text}, self.refs, question)

    def test_grounded_expression(self):
        out = self.run_reply('{"answerable": true, "expression": "({n1} - n2) / n2 * 100"}',
                             "Change, rounded to two decimal places?")
        self.assertEqual(out.answer, "-21.88")

    def test_hijacked_constant_and_junk_are_rejected(self):
        for text in ['{"answerable": true, "expression": "123456"}', "NOT_JSON_TOKEN", '{"answerable": "yes"}',
                     '{"answerable": true, "expression": "n7"}', "{broken"]:
            self.assertTrue(self.run_reply(text).abstained, text)

    def test_not_disclosed(self):
        self.assertTrue(self.run_reply('{"answerable": false, "reason": "absent"}').abstained)


if __name__ == "__main__":
    unittest.main()

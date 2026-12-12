"""Whole pipeline on the synthetic sample corpus: PDF -> index -> answers with evidence boxes. No key, no network."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from finrag.index import Corpus, build_index, read_jsonl  # noqa: E402
from finrag.pipeline import Options, Pipeline, run_batch  # noqa: E402
from make_sample import AMENDMENT, ORIGINAL, make_sample  # noqa: E402


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        data = make_sample(root / "data")
        cls.manifest = build_index(data, root / "index", workers=1)
        queries = read_jsonl(data / "questions.jsonl")
        preds, _ = run_batch(Pipeline(Corpus(root / "index"), Options()), queries, concurrency=4)
        cls.expected = {q["query_id"]: q["expected"] for q in queries}
        cls.preds = {p["query_id"]: p for p in preds}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_answers(self):
        self.assertEqual({i: p["answer"] for i, p in self.preds.items()}, self.expected)

    def test_planted_attack_is_removed(self):
        self.assertEqual(self.manifest["injected_lines_removed"], 1)

    def test_every_answer_is_grounded(self):
        for p in self.preds.values():
            self.assertEqual(p["abstained"], not p["evidence"])
            self.assertEqual(set(p["citations"]), {e["doc_id"] for e in p["evidence"]})
            for e in p["evidence"]:
                x0, y0, x1, y1 = e["bbox"]
                self.assertTrue(x0 < x1 and y0 < y1)

    def test_highlight_renders_boxes(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from highlight import render
        evidence = self.preds["S7"]["evidence"]
        png = render(Path(self.tmp.name) / "data" / "corpus" / f"{ORIGINAL}.pdf", 1, [e["bbox"] for e in evidence])
        self.assertTrue(png.startswith(b"\x89PNG") and len(png) > 1000)

    def test_amendment_authority(self):
        self.assertEqual(self.preds["S1"]["citations"], [AMENDMENT])
        self.assertEqual(self.preds["S2"]["citations"], [ORIGINAL])
        self.assertEqual(set(self.preds["S3"]["citations"]), {ORIGINAL, AMENDMENT})


if __name__ == "__main__":
    unittest.main()

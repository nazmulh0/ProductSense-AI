"""Synthetic unit-test fixture only. It must never be presented as research data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from productsense.data import (normalize, read_records, group_split, assert_no_leakage,
                               sample_products)
from productsense.translate import join_bilingual, translation_status
from productsense.classify import train_classical
from productsense.calibrate import select_cutoff
from productsense.retrieval import BM25, rrf, AnswerRetriever, fit_tfidf, evaluate, retrieval_rows, recommended_method

def fixture():
    rows = []
    for i in range(18):
        for j, (q, a, y) in enumerate([
            ("Does it have HDMI?", "It has two HDMI ports.", True),
            ("What is the refresh rate?", "Refresh rate is 60 Hz.", False),
            ("Does it include a stand?", "A desktop stand is included.", True),
            ("What is the panel size?", "Panel size is 24 inches.", False),
        ]):
            rows.extend(normalize({"asin_id": f"TEST{i:04d}", "question_id": f"test-{i}-{j}",
                                   "item_name": f"Test Product {i}",
                                   "question_text": q, "answer_text": a,
                                   "is_yes-no_question": y}, "monitors"))
    return group_split(pd.DataFrame(rows))

class TestData(unittest.TestCase):
    def test_normalization_and_missing(self):
        self.assertEqual(normalize({"question_text": "hi"}, "monitors"), [])
        raw = {"asin_id": "abc", "question_text": "  Does it work? ", "answer_text": ["Yes.", "No."],
               "is_yes-no_question": True}
        out = normalize(raw, "monitors")
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["asin"], "ABC")
        self.assertEqual(out[0]["question_type"], "yes_no")
        self.assertEqual(out[0]["qid"], out[1]["qid"])
        self.assertNotEqual(out[0]["pair_id"], out[1]["pair_id"])

    def test_official_amazon_schema(self):
        # Constructed fixture with field names and labels verified in downloaded JSONL.
        row = {"asin": "TESTASIN", "question_id": "test-id", "question_text": "Does it work?",
               "question_type": "yes-no", "answer_aggregated": "neutral",
               "answers": [{"answer_text": "Yes, it works."}, {"answer_text": "Not for me."}]}
        out = normalize(row, "monitors")
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["source_question_id"], "test-id")
        self.assertEqual(out[0]["question_type"], "yes_no")
        self.assertEqual(out[0]["answer_polarity"], "neutral")
        row.update(question_type="WH", answer_aggregated="N/A")
        self.assertEqual(normalize(row, "monitors")[0]["question_type"], "open_ended")

    def test_jsonl_and_array(self):
        rows = [{"question_text": "x", "asin_id": "A"}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "array.json"
            p.write_text(json.dumps(rows))
            self.assertEqual(list(read_records(p)), rows)
            p.write_text("\n".join(json.dumps(r) for r in rows))
            self.assertEqual(list(read_records(p)), rows)

    def test_sample_has_multiple_questions(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "monitors.json"
            raws = [{"asin_id": row.asin, "question_text": row.question,
                     "answer_text": row.answer, "is_yes-no_question": row.question_type == "yes_no"}
                    for row in fixture().itertuples()]
            path.write_text(json.dumps(raws))
            sampled, manifest = sample_products({"monitors": path}, target_per_category=12)
            self.assertGreaterEqual(len(sampled), 12)
            self.assertTrue((sampled.groupby("asin")["qid"].nunique() >= 3).all())
            self.assertEqual(manifest["monitors"]["source_records_read"], len(raws))

    def test_product_split_and_leakage(self):
        frame = fixture()
        assert_no_leakage(frame)
        self.assertEqual(set(frame["split"]), {"train", "validation", "test"})
        corrupt = frame.copy()
        idx = corrupt.index[0]
        corrupt.loc[idx, "split"] = "test" if corrupt.loc[idx, "split"] != "test" else "train"
        with self.assertRaises(ValueError):
            assert_no_leakage(corrupt)

    def test_translations_keep_identity(self):
        frame = fixture()
        translation = {t: "বাংলা পরীক্ষা " + t for t in [*frame.question, *frame.answer]}
        both = join_bilingual(frame, translation)
        self.assertEqual(len(both), 2*len(frame))
        assert_no_leakage(both)
        self.assertEqual(set(both["lang"]), {"en", "bn"})
        self.assertEqual(translation_status("24 inches", "২৫ ইঞ্চি"), "needs_review")

class TestModels(unittest.TestCase):
    def test_classical_training(self):
        with tempfile.TemporaryDirectory() as d:
            report = train_classical(fixture(), Path(d))
            self.assertEqual(set(report["models"]), {"naive_bayes", "logistic_regression", "linear_svm"})
            self.assertTrue((Path(d) / "classical_metrics.json").exists())
            self.assertTrue(all(result["test"]["overall"]["n"] > 0 for result in report["models"].values()))

    def test_bm25_and_rrf(self):
        bm = BM25(["HDMI cable", "রিফ্রেশ রেট"])
        self.assertGreater(bm.score("রেট")[1], bm.score("রেট")[0])
        self.assertGreater(rrf([np.array([3., 1.]), np.array([.9, .1])])[0], 0)

    def test_product_scope_and_abstention(self):
        frame = fixture()
        engine = AnswerRetriever(frame, fit_tfidf(frame))
        result = engine.search("TEST0000", "en", "HDMI ports", "tfidf")
        self.assertEqual(result["status"], "possible_answer")
        self.assertTrue(all(r["asin"] == "TEST0000" for r in result["results"]))
        self.assertTrue(all("pair_id" in r for r in result["results"]))
        self.assertEqual(engine.search("UNKNOWN", "en", "HDMI", "tfidf")["status"], "no_candidates")
        self.assertEqual(engine.search("TEST0000", "en", "qzxwvy", "tfidf")["status"], "insufficient_evidence")

    def test_recommended_method_uses_language_validation(self):
        val = {"tfidf": {"by_language": {"en": {"mrr": .4}, "bn": {"mrr": .6}}},
               "e5": {"by_language": {"en": {"mrr": .7}, "bn": {"mrr": .5}}}}
        self.assertEqual(recommended_method(["tfidf", "e5"], val, "en"), "e5")
        self.assertEqual(recommended_method(["tfidf", "e5"], val, "bn"), "tfidf")
        self.assertEqual(recommended_method(["tfidf"], {}, "bn"), "tfidf")

    def test_selective_evidence_threshold(self):
        report = select_cutoff([(.12, False, True), (.23, False, True), (.32, True, True), (.45, True, True)], target=.70)
        self.assertEqual(report["selected"]["threshold"], .25)
        self.assertEqual(report["selected"]["coverage"], .5)

    def test_rank_eval_and_dense_path(self):
        class FixtureEncoder:
            def encode(self, texts, **kwargs):
                matrix = []
                for t in texts:
                    x = np.array([float(w in t.lower()) for w in ["hdmi", "refresh", "stand", "panel"]] + [.01])
                    matrix.append(x / np.linalg.norm(x))
                return np.asarray(matrix)
        frame = retrieval_rows(fixture())
        engine = AnswerRetriever(frame, fit_tfidf(frame), FixtureEncoder())
        report, rows = evaluate(engine, "test", max_queries=100)
        self.assertEqual(set(report), {"tfidf", "bm25", "e5", "hybrid"})
        self.assertTrue((rows["n_candidates"] >= 3).all())
        self.assertTrue((rows["reciprocal_rank"] <= 1).all())

if __name__ == "__main__":
    unittest.main()

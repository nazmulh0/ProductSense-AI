"""Verify the CPU-only public demo and its separation from private research."""
import unittest

from demo.catalog import build_demo


class TestPublicDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.engine, cls.classifier = build_demo()

    def test_original_bilingual_catalog(self):
        self.assertEqual(len(self.frame), 96)
        self.assertEqual(self.frame.asin.nunique(), 8)
        self.assertEqual(set(self.frame.lang), {"en", "bn"})
        self.assertTrue(self.frame.asin.str.startswith("DEMO-").all())
        self.assertTrue(self.frame.groupby("pair_id").lang.nunique().eq(2).all())

    def test_bilingual_answers_and_isolation(self):
        for lang, query in [("en", "Does this monitor have HDMI ports?"),
                            ("bn", "এই মনিটরে কি HDMI পোর্ট আছে?")]:
            for method in ("tfidf", "bm25"):
                result = self.engine.search("DEMO-M24", lang, query, method, lexical_threshold=.25)
                self.assertEqual(result["status"], "possible_answer")
                self.assertEqual(result["results"][0]["pair_id"], "DEMO-M24-ports")
                self.assertTrue(all(hit["asin"] == "DEMO-M24" and hit["lang"] == lang for hit in result["results"]))
            self.assertEqual(self.classifier.predict([query])[0], "yes_no")

    def test_abstention(self):
        self.assertEqual(self.engine.search("DEMO-W40", "en", "qxzv qqqz", "tfidf", lexical_threshold=.25)["status"], "insufficient_evidence")
        self.assertEqual(self.engine.search("NOT-A-DEMO", "bn", "GPS আছে?", "tfidf")["status"], "no_candidates")

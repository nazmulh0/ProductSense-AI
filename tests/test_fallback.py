"""Test query rewrite, language alignment, abstention, price and data privacy."""
import unittest
from unittest.mock import Mock, patch

from demo.educational import CATALOG, MODEL, load_transformer, read_catalog
from demo.fallback import normalize_remote, resolve_question

@unittest.skipUnless(CATALOG.is_file() and MODEL.is_file(), "Public artifacts not embedded in Colab notebook")
class TestFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=read_catalog(CATALOG)
        cls.model=load_transformer()

    def test_exact_local_no_external(self):
        remote=Mock(side_effect=AssertionError("Exact match must not call API"))
        out=resolve_question(self.frame,self.model,"B081HR5YX3","en","Do you need a sim card?", "test",remote)
        self.assertEqual(out["status"],"answer")
        self.assertFalse(out["assisted"])
        remote.assert_not_called()

    def test_banglish_rewrite_and_aligned_answer(self):
        remote=Mock(return_value={"en":["Do you need a sim card?"],"bn":[]})
        out=resolve_question(self.frame,self.model,"B081HR5YX3","bn","ei watch use korte sim card lagbe?","test",remote)
        self.assertEqual(out["status"],"answer")
        self.assertTrue(out["assisted"])
        self.assertEqual(out["answer"]["asin"],"B081HR5YX3")
        self.assertEqual(out["answer"]["lang"],"bn")
        self.assertIn("সিম কার্ড",out["answer"]["answer"])
        remote.assert_called_once()

    def test_supported_client_response(self):
        with patch("demo.fallback._make_client") as create:
            client=create.return_value
            client.chat.completions.create.return_value.choices[0].message.content='{"en":["Do you need a sim card?"],"bn":["সিম কার্ড লাগবে?"]}'
            result=normalize_remote("sim card lagbe?","test")
            self.assertEqual(result["en"],["Do you need a sim card?"])
            self.assertEqual(client.chat.completions.create.call_args.kwargs["messages"][1]["content"],"sim card lagbe?")
            client.close.assert_called_once()

    def test_public_semantic_choice_is_scoped(self):
        def select(query,key,*,public_questions):
            self.assertTrue(all("sim card" in q.lower() or q in self.frame.question.values for q in public_questions))
            i=next(i for i,q in enumerate(public_questions) if q=="Do you need a sim card?")
            return {"match_index":i}
        out=resolve_question(self.frame,self.model,"B081HR5YX3","bn","sim card chara cholbe?","test",select,public_options=True)
        self.assertEqual(out["answer"]["asin"],"B081HR5YX3")
        self.assertEqual(out["answer"]["lang"],"bn")
        self.assertTrue(out["semantic_selection"])

    def test_offline_banglish(self):
        out=resolve_question(self.frame,self.model,"B081HR5YX3","bn","ei watch use korte sim card lagbe?",None)
        self.assertEqual(out["status"],"answer")
        self.assertTrue(out["normalized_locally"])
        self.assertFalse(out["assisted"])
        self.assertEqual(out["answer"]["lang"],"bn")

    def test_unrelated_and_price(self):
        remote=Mock(return_value={})
        for q,lang in [("What's the price?","en"),("dam koto?","bn"),("দাম কত?","bn")]:
            out=resolve_question(self.frame,self.model,"B0099XBO5E",lang,q,"test",remote)
            self.assertEqual(out["status"],"price_unavailable")
        remote.assert_not_called()
        out=resolve_question(self.frame,self.model,"B0099XBO5E","en","Does this monitor make coffee?",None,remote)
        self.assertEqual(out["status"],"no_answer")
        with patch("demo.fallback._make_client") as client:
            self.assertEqual(normalize_remote("my email is person@example.com","test"),{})
            client.assert_not_called()

"""Research-first UI and real-data classroom Q&A tests."""
import unittest
from unittest.mock import patch
from pathlib import Path

from streamlit.testing.v1 import AppTest
from demo.educational import CATALOG, MODEL, answer_question, load_transformer, read_catalog

ROOT = Path(__file__).resolve().parents[1]

@unittest.skipUnless(CATALOG.is_file() and MODEL.is_file(), "Public excerpt/model not embedded in source-only Colab notebook")
class TestDemoStreamlit(unittest.TestCase):
    @patch.dict("os.environ", {"PRODUCTSENSE_DISABLE_GROQ": "1"})
    def test_research_tabs_real_products_and_qa(self):
        app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([t.label for t in app.tabs], ["Research overview","Dataset analysis","Try Q&A","Methodology"])
        self.assertTrue(any(m.value == "20,018" for m in app.metric))
        product = next(x for x in app.selectbox if x.label == "Product")
        self.assertEqual(product.value, "B0099XBO5E")
        self.assertEqual(len(product.options), 12)
        self.assertFalse(any("DEMO-" in x for x in product.options))
        for lang, answer in [("English","Matte"),("বাংলা","ম্যাট")]:
            next(x for x in app.selectbox if x.label == "Language").select(lang).run()
            next(x for x in app.button if x.label == "Find answer").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(answer in str(x.value) for x in app.markdown if 'class="ps-answer"' in str(x.value)))
        app.text_area[0].set_value("qxzv qqqz")
        next(x for x in app.button if x.label == "Find answer").click().run()
        self.assertTrue(any("প্রাসঙ্গিক উত্তর" in str(x.value) for x in app.warning))

    def test_educational_excerpt_and_model(self):
        frame=read_catalog(CATALOG)
        self.assertEqual(len(frame),68)
        self.assertEqual(frame.asin.nunique(),12)
        self.assertTrue(frame.groupby("pair_id").lang.nunique().eq(2).all())
        model=load_transformer()
        row=frame[(frame.asin=="B0099XBO5E") & (frame.lang=="en")].iloc[0]
        hit=answer_question(frame,model,row.asin,row.lang,row.question)
        self.assertEqual(hit["pair_id"],row.pair_id)
        self.assertIsNone(answer_question(frame,model,row.asin,"en","qxzv qqqz"))
        self.assertIsNone(answer_question(frame,model,"NO_PRODUCT","en",row.question))

"""Headless Streamlit UI test for the public demo using original sample data."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class TestDemoStreamlit(unittest.TestCase):
    def test_public_qa_and_research(self):
        path = Path(__file__).resolve().parents[1] / "demo/app.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([t.label for t in app.tabs], ["Ask a question", "Research results", "Methodology"])
        self.assertEqual(len(app.dataframe), 2)
        for lang, answer in [("English", "Yes, this monitor has 2 HDMI port(s)."),
                             ("বাংলা", "হ্যাঁ, এই মনিটরে 2টি HDMI পোর্ট আছে।")]:
            next(x for x in app.selectbox if x.label == "Answer language").select(lang).run()
            next(x for x in app.button if x.label == "Find answer").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(answer in str(x.value) for x in app.markdown))
        app.text_area[0].set_value("qxzv qqqz")
        next(x for x in app.button if x.label == "Find answer").click().run()
        self.assertTrue(any("প্রাসঙ্গিক তথ্য নেই" in str(x.value) for x in app.warning))

    def test_example_and_clear(self):
        path = Path(__file__).resolve().parents[1] / "demo/app.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        next(x for x in app.button if x.label == "Clear").click().run()
        self.assertEqual(app.text_area[0].value, "")
        examples = next(x for x in app.selectbox if x.label == "Example questions")
        examples.select("What is the refresh rate?").run()
        self.assertEqual(app.text_area[0].value, "What is the refresh rate?")
        next(x for x in app.button if x.label == "Find answer").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("The refresh rate is 75 Hz." in str(x.value) for x in app.markdown))

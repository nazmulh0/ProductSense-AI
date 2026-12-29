"""Smoke-test the real downloaded Streamlit app (not a model-accuracy benchmark)."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest
from productsense.retrieval import retrieval_rows


def main():
    frame = retrieval_rows(pd.read_csv("data/processed/bilingual.csv", keep_default_na=False))
    monitors = frame[(frame.category == "monitors") & frame.answer.str.contains("HDMI", case=False, regex=False)]
    counts = monitors.groupby(["asin", "lang"]).size().unstack(fill_value=0)
    asin = counts[counts.min(axis=1) > 0].sum(axis=1).idxmax()
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()

    def select(label, value):
        next(x for x in app.selectbox if x.label == label).select(value).run()

    if Path("artifacts/bert/best_model/config.json").exists():
        select("Question classifier", "Classical ML")
    for name, query in [("English", "Does this monitor have an HDMI port?"),
                        ("বাংলা", "এই মনিটরে কি HDMI পোর্ট আছে?")]:
        select("Answer language", name)
        select("Product", asin)
        select("Retrieval model", "tfidf")
        app.text_area[0].set_value(query)
        next(x for x in app.button if x.label == "Find answer").click().run()
        assert not app.exception
        assert any("Possible answer" in str(x.value) for x in app.markdown)
        assert all(asin in str(x.value) for x in app.caption if "ASIN:" in str(x.value))
        if name == "বাংলা":
            assert any(x.label == "English evidence from the same question" for x in app.expander)
        print(f"PASS: {name} answer and product-scoped evidence")
    app.text_area[0].set_value("qzxwvy zzzzz")
    next(x for x in app.button if x.label == "Find answer").click().run()
    assert any("No sufficiently relevant evidence" in str(x.value) for x in app.warning)
    assert not app.exception
    print("PASS: irrelevant query abstained")


if __name__ == "__main__":
    main()

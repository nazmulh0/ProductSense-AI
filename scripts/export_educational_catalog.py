"""Export an explicitly selected bilingual educational excerpt, never the full CSV."""
from pathlib import Path
import hashlib
import json
import re

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Reviewed for public classroom demonstration: real product Q&A, short technical excerpts.
PAIR_IDS = """
1ca2269b5976241833929c50 54676a36030db679b8c6fece c47311a154e8a83a98fb95bc
2c1576971ba93bc476929ea8 45f4ed2f35a38d5894769e3c 91e5e91c02360bb5ce8f8c27
6542c0f03f0918e06a592d7d 0e20e47f9de6d512bf5d4561
05316a58a9d4c2331e8e6dc8 235a1f541954fa79285ea0fd 7d9bf9fb224c7b1416d300e5 f41c31be4c56d3b4176b9fcb
851b25d6067bfffd10901ee1 86325c7e60272a4c524da011 22409b156ff3ffb5d0f08cbf
b9814f5b85089db7d7d897eb 90543314868d958f438b5dea 4688e153ad982df47fdce8a7
6be310e3d1c1d669866be11d 56298ac36a008c25c32b8d12
5dbe714ded4ab08cad711cbf 3bf3f5f6f788f1d4316cd270
769cbba34ee8292eefa40614 7e2ded8cd3548596127fc3da 982f44fbb0bb32e1cc11c221
034975cd6d269143fddf6762 0bb0eb4abadfb8d31206beef 05720f78ba5a440fb9bd0460
243ab3cce360123d52f83c39
0d51792057175bb266e273c4 a241488b4dd11c3009de44a2 48f9004b16dd2bcdae9cb682 1c2789781face3b0f20cb293 6a345cd53a8a45f1b4fb8030
""".split()
CONTACT = re.compile(r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://|www\.|(?<!\d)(?:\+?\d[\s().-]*){9,15}(?!\d)")


def main():
    source = ROOT / "data/processed/bilingual.csv"
    data = pd.read_csv(source, keep_default_na=False)
    audit = pd.read_csv(ROOT / "data/processed/translation_audit.csv", keep_default_na=False)
    excerpt = data[data.pair_id.isin(PAIR_IDS)].copy()
    assert set(excerpt.pair_id) == set(PAIR_IDS)
    assert excerpt.groupby("pair_id").lang.nunique().eq(2).all()
    assert not set(excerpt.pair_id) & set(audit.pair_id)
    assert not any(CONTACT.search(str(value)) for col in ("question", "answer") for value in excerpt[col])
    excerpt["publication_note"] = "Selected excerpt of modified Amazon-PQA (Rozen et al., 2021); Bengali machine translation; educational non-commercial use. See demo/DATA_NOTICE.md."
    excerpt.to_csv(ROOT / "demo/educational_catalog.csv", index=False)
    # Publish only the trained character-ngram TF-IDF transformer (not the raw corpus,
    # SVM word vocabulary, dense embeddings, or fine-tuned neural checkpoint).
    original = ROOT / "artifacts/retrieval/tfidf.joblib"
    transformer = joblib.load(original)
    assert transformer.analyzer == "char_wb" and max(map(len, transformer.vocabulary_)) <= 5
    dest = ROOT / "demo/research_tfidf.joblib"
    joblib.dump(transformer, dest, compress=3)
    provenance = {
        "source": "data/processed/bilingual.csv",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "public_rows": len(excerpt), "public_products": excerpt.asin.nunique(),
        "source_rows": len(data), "source_products": data.asin.nunique(),
        "tfidf_source": "artifacts/retrieval/tfidf.joblib",
        "model_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "public_qa_method": "trained character TF-IDF, cosine similarity of source questions (not the research answer-only retrieval benchmark)",
        "split_distribution": data.groupby(["split","lang"]).size().unstack().to_dict(),
        "category_distribution": data.groupby(["category","lang"]).size().unstack().to_dict(),
        "question_type_distribution": data.groupby(["question_type","lang"]).size().unstack().to_dict(),
    }
    (ROOT / "demo/educational_manifest.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(f"Exported {len(excerpt)} bilingual rows across {excerpt.asin.nunique()} actual products")


if __name__ == "__main__":
    main()

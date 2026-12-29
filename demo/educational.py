"""A small, question-similarity classroom demo using genuine Amazon-PQA excerpts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
CATALOG = DEMO / "educational_catalog.csv"
MANIFEST = DEMO / "educational_manifest.json"
MODEL = DEMO / "research_tfidf.joblib"
REQUIRED = {"asin", "category", "item_name", "lang", "question", "answer", "pair_id", "translation_status"}


def read_catalog(source):
    frame = pd.read_csv(source, keep_default_na=False, dtype=str)
    if not REQUIRED <= set(frame):
        raise ValueError("Please provide the prepared bilingual.csv with its original columns.")
    if len(frame) > 100_000:
        raise ValueError("This educational interface supports up to 100,000 rows.")
    frame = frame[frame.lang.isin(["en", "bn"]) & frame.translation_status.ne("needs_review")].copy()
    frame = frame[frame.question.str.strip().ne("") & frame.answer.str.strip().ne("") & frame.asin.str.strip().ne("")]
    if frame.empty:
        raise ValueError("No usable bilingual product Q&A rows found.")
    return frame.drop_duplicates(["asin", "pair_id", "lang"]).reset_index(drop=True)


def default_catalog():
    # Opt-in for full local dataset. The public app always uses the vetted excerpt.
    return Path(os.environ.get("PRODUCTSENSE_DATA_PATH", str(CATALOG)))


def load_transformer():
    # Only load our own shipped, checksum-verified artifact (not uploaded pickle files).
    if MODEL.is_file():
        expected = json.loads(MANIFEST.read_text())["model_sha256"]
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != expected:
            raise ValueError("TF-IDF model checksum does not match the published manifest.")
        return joblib.load(MODEL)
    # The source-only Colab notebook can use the model trained within that runtime.
    return joblib.load(ROOT / "artifacts/retrieval/tfidf.joblib")


def answer_question(frame, model, asin, lang, query, threshold=.35):
    """Match source questions and retrieve their associated answers, product-scoped."""
    query = str(query).strip()
    candidates = frame.loc[(frame.asin == asin) & (frame.lang == lang)]
    if not query or candidates.empty:
        return None
    exact = candidates.question.str.strip().str.casefold().eq(query.casefold())
    if exact.any():
        return candidates.loc[exact].iloc[0].to_dict() | {"score": 1.0}
    scores = (model.transform(candidates.question) @ model.transform([query]).T).toarray().ravel()
    index = int(np.argmax(scores))
    if scores[index] < threshold:
        return None
    return candidates.iloc[index].to_dict() | {"score": float(scores[index])}

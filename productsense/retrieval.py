"""Product-scoped answer retrieval: lexical, multilingual dense and hybrid RRF."""
from __future__ import annotations
import argparse
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .data import assert_no_leakage, stable_id

DENSE_MODEL = "intfloat/multilingual-e5-base"
METHODS = ("tfidf", "bm25", "e5", "hybrid")

def tokenize(text):
    # Keep Unicode letters, marks (including Bengali vowel signs) and numbers.
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()

class BM25:
    """Small pure-Python reference implementation for per-product candidate sets."""
    def __init__(self, docs, k1=1.5, b=.75):
        tokens = [tokenize(doc) for doc in docs]
        self.freqs = [Counter(t) for t in tokens]
        self.lengths = np.asarray([len(t) for t in tokens], dtype=float)
        self.avgdl = max(float(self.lengths.mean()) if len(tokens) else 0, 1.0)
        self.k1, self.b = k1, b
        df = Counter(term for freq in self.freqs for term in freq)
        n = len(tokens)
        self.idf = {term: math.log(1 + (n - count + .5) / (count + .5)) for term, count in df.items()}

    def score(self, query):
        scores = np.zeros(len(self.freqs), dtype=float)
        for term in set(tokenize(query)):
            freq = np.asarray([d.get(term, 0) for d in self.freqs], dtype=float)
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)
            scores += self.idf.get(term, 0.0) * numerator / np.maximum(denominator, 1e-9)
        return scores

def rrf(scores, k=60):
    """RRF with tied scores sharing rank. Ignore lists with no discriminating signal."""
    out = np.zeros(len(scores[0]), dtype=float)
    for arr in scores:
        arr = np.asarray(arr, dtype=float)
        if len(arr) > 1 and np.ptp(arr) < 1e-12:
            continue
        unique = np.unique(arr)[::-1]
        ranks = {v: i+1 for i, v in enumerate(unique)}
        out += np.asarray([1/(k + ranks[v]) for v in arr])
    return out

def retrieval_rows(frame):
    assert_no_leakage(frame)
    frame = frame[frame["translation_status"] != "needs_review"].copy()
    frame = frame[frame["answer"].astype(str).str.strip().ne("")]
    return frame.drop_duplicates(["pair_id", "lang"]).reset_index(drop=True)

def fit_tfidf(frame):
    train = frame[frame["split"] == "train"]
    if train.empty:
        raise ValueError("No training documents")
    model = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=120_000, sublinear_tf=True)
    model.fit([*train["question"].astype(str), *train["answer"].astype(str)])
    return model

def load_encoder(local_path=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(local_path) if local_path else DENSE_MODEL)

def recommended_method(methods, validation, lang):
    """Select by validation MRR for the requested language, never test scores."""
    scores = {m: validation[m]["by_language"][lang]["mrr"] for m in methods
              if m in validation and lang in validation[m]["by_language"]}
    return max(scores, key=scores.get) if scores else methods[0]

def encode(encoder, texts, passage=False, batch_size=32):
    prefix = "passage: " if passage else "query: "
    return np.asarray(encoder.encode([prefix + str(t) for t in texts],
                                     batch_size=batch_size, normalize_embeddings=True,
                                     show_progress_bar=len(texts) > 100), dtype=np.float32)

class AnswerRetriever:
    """Never return a candidate belonging to a different ASIN or language."""
    def __init__(self, frame, tfidf, encoder=None, answer_embeddings=None):
        self.frame = retrieval_rows(frame)
        self.tfidf = tfidf
        self.encoder = encoder
        self.groups = self.frame.groupby(["asin", "lang"], sort=False).indices
        self.sparse = tfidf.transform(self.frame["answer"])
        self.bm25 = {}
        self.embeddings = answer_embeddings
        if self.embeddings is None and encoder is not None:
            self.embeddings = encode(encoder, self.frame["answer"].tolist(), passage=True)
        if self.embeddings is not None and len(self.embeddings) != len(self.frame):
            raise ValueError("Dense vectors do not align with candidate rows")

    def methods(self):
        return METHODS if self.embeddings is not None and self.encoder is not None else METHODS[:2]

    def scores(self, asin, lang, query, dense_query=None):
        group = (asin, lang)
        idx = self.groups.get(group)
        if idx is None or not str(query).strip():
            return np.array([], dtype=int), {}
        if group not in self.bm25:
            self.bm25[group] = BM25(self.frame.iloc[idx]["answer"])
        lexical = (self.sparse[idx] @ self.tfidf.transform([query]).T).toarray().ravel()
        bm25 = self.bm25[group].score(query)
        scores = {"tfidf": lexical, "bm25": bm25}
        if self.embeddings is not None and self.encoder is not None:
            if dense_query is None:
                dense_query = encode(self.encoder, [query])[0]
            dense = self.embeddings[idx] @ dense_query
            scores.update({"e5": dense, "hybrid": rrf([bm25, dense])})
        return idx, scores

    def search(self, asin, lang, query, method="hybrid", top_k=3,
               lexical_threshold=.08, semantic_threshold=.78):
        idx, scores = self.scores(asin, lang, query)
        if not scores:
            return {"status": "no_candidates", "results": []}
        if method not in scores:
            raise ValueError(f"Method unavailable: {method}")
        ranked = np.argsort(-scores[method], kind="stable")
        # Uncalibrated operating heuristic, not a probability or validation guarantee.
        def qualified(position):
            if method == "bm25":
                return scores["bm25"][position] > 0 and scores["tfidf"][position] >= lexical_threshold
            if method in {"e5", "hybrid"}:
                return scores["e5"][position] >= semantic_threshold
            return scores["tfidf"][position] >= lexical_threshold
        if not qualified(int(ranked[0])):
            return {"status": "insufficient_evidence", "results": []}
        hits = []
        for position in ranked[:top_k]:
            if not qualified(int(position)):
                continue
            r = self.frame.iloc[idx[position]]
            row = r[["asin", "qid", "pair_id", "source_question_id", "item_name", "answer", "lang",
                     "translation_origin", "translation_status"]].to_dict()
            row["ranking_score"] = float(scores[method][position])
            hits.append(row)
        return {"status": "possible_answer", "results": hits}

def evaluate(retriever, split="test", max_queries=1500, seed=42):
    queries = retriever.frame[retriever.frame["split"] == split].drop_duplicates(["qid", "lang"])
    # A product with one question has a meaningless perfect rank.
    eligible = {group for group, idx in retriever.groups.items()
                if retriever.frame.iloc[idx]["qid"].nunique() >= 3 and
                   retriever.frame.iloc[idx]["answer"].nunique() >= 3}
    queries = queries[[(a, l) in eligible for a, l in zip(queries["asin"], queries["lang"])]]
    if queries.empty:
        raise ValueError(f"No nontrivial queries for split {split}")
    sampled = []
    for _, group in queries.groupby("lang"):
        sampled.append(group.sample(n=min(max_queries, len(group)), random_state=seed))
    queries = pd.concat(sampled, ignore_index=True)
    dense_queries = encode(retriever.encoder, queries["question"].tolist()) if retriever.encoder is not None else None
    records = []
    for i, row in queries.iterrows():
        idx, scores = retriever.scores(row["asin"], row["lang"], row["question"],
                                      None if dense_queries is None else dense_queries[i])
        candidates = retriever.frame.iloc[idx]
        gold_ids = candidates["qid"] == row["qid"]
        gold_answers = set(candidates.loc[gold_ids, "answer"].str.casefold())
        relevant = np.asarray(gold_ids | candidates["answer"].str.casefold().isin(gold_answers))
        for method, values in scores.items():
            ranked = np.argsort(-values, kind="stable")
            hit_positions = np.flatnonzero(relevant[ranked]) + 1
            records.append({
                "qid": row["qid"], "asin": row["asin"], "lang": row["lang"], "method": method,
                "n_candidates": int(len(idx)), "n_relevant": int(relevant.sum()),
                "hit_at_1": float(1 in hit_positions),
                "recall_at_5": float(np.sum(hit_positions <= 5) / relevant.sum()),
                "reciprocal_rank": float(1.0 / hit_positions[0]) if len(hit_positions) else 0.,
            })
    details = pd.DataFrame(records)
    result = {}
    for method, group in details.groupby("method"):
        def summary(g):
            return {"queries": int(len(g)), "hit_at_1": float(g["hit_at_1"].mean()),
                    "recall_at_5": float(g["recall_at_5"].mean()),
                    "mrr": float(g["reciprocal_rank"].mean()),
                    "mean_candidates": float(g["n_candidates"].mean())}
        result[method] = {"overall": summary(group),
                          "by_language": {lang: summary(g) for lang, g in group.groupby("lang")}}
    return result, details

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--output", type=Path, default=Path("artifacts/retrieval"))
    p.add_argument("--max-queries-per-language", type=int, default=1500)
    p.add_argument("--skip-dense", action="store_true", help="Lexical baseline only; not full evaluation.")
    args = p.parse_args()
    frame = retrieval_rows(pd.read_csv(args.data, keep_default_na=False))
    tfidf = fit_tfidf(frame)
    encoder = None if args.skip_dense else load_encoder()
    retriever = AnswerRetriever(frame, tfidf, encoder)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, args.output / "tfidf.joblib")
    if retriever.embeddings is not None:
        keys = [stable_id(r.pair_id, r.lang, r.answer) for r in frame.itertuples()]
        np.savez_compressed(args.output / "answer_embeddings.npz",
                            embeddings=retriever.embeddings, keys=np.asarray(keys))
    reports = {}
    for split in ("validation", "test"):
        report, details = evaluate(retriever, split, args.max_queries_per_language)
        reports[split] = report
        details.to_csv(args.output / f"{split}_rankings.csv", index=False)
    result = {"protocol": "held-out ASIN; same-product answer-only retrieval; original QID as gold",
              "dense_model": DENSE_MODEL if encoder else None,
              "max_queries_per_language": args.max_queries_per_language, **reports}
    (args.output / "retrieval_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()

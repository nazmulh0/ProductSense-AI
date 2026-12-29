"""Select conservative lexical evidence cutoffs using validation queries only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .retrieval import AnswerRetriever, retrieval_rows

GRID = (.08, .15, .20, .25, .30, .35, .40, .45, .50)


def select_cutoff(rows, target=.60, min_coverage=.10):
    """Choose maximum coverage meeting a weak-label precision target."""
    sweep = []
    for cutoff in GRID:
        accepted = [hit for score, hit, signal in rows if signal and score >= cutoff]
        sweep.append({"threshold": cutoff, "accepted": len(accepted),
                      "coverage": len(accepted) / len(rows),
                      "accepted_hit_at_1": float(np.mean(accepted)) if accepted else None})
    candidates = [r for r in sweep if r["coverage"] >= min_coverage and
                  r["accepted_hit_at_1"] is not None and r["accepted_hit_at_1"] >= target]
    return {"selected": candidates[0] if candidates else None, "sweep": sweep}


def run(frame, tfidf, max_queries=1000):
    engine = AnswerRetriever(frame, tfidf)
    data = engine.frame
    queries = data[data.split == "validation"].drop_duplicates(["qid", "lang"])
    results = {}
    for lang, group in queries.groupby("lang"):
        eligible = []
        for row in group.itertuples():
            candidates = data.iloc[engine.groups[(row.asin, lang)]]
            if candidates.qid.nunique() >= 3 and candidates.answer.nunique() >= 3:
                eligible.append(row)
        if not eligible:
            continue
        sampled = pd.DataFrame(eligible).sample(n=min(max_queries, len(eligible)), random_state=42)
        records = {"tfidf": [], "bm25": []}
        for row in sampled.itertuples():
            idx, scores = engine.scores(row.asin, lang, row.question)
            candidates = data.iloc[idx]
            gold = candidates.qid == row.qid
            gold_answers = set(candidates.loc[gold, "answer"].str.casefold())
            relevant = np.asarray(gold | candidates.answer.str.casefold().isin(gold_answers))
            for method in records:
                top = int(np.argmax(scores[method]))
                records[method].append((float(scores["tfidf"][top]), bool(relevant[top]),
                                        method == "tfidf" or scores["bm25"][top] > 0))
        results[lang] = {method: select_cutoff(rows) for method, rows in records.items()}
    return {"split": "validation", "target_accepted_hit_at_1": .60, "min_coverage": .10,
            "warning": "Weak relevance labels, not calibrated probabilities or human-verified accuracy.",
            "languages": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/retrieval"))
    args = p.parse_args()
    result = run(retrieval_rows(pd.read_csv(args.data, keep_default_na=False)),
                 joblib.load(args.artifacts / "tfidf.joblib"))
    (args.artifacts / "lexical_thresholds.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({lang: {method: entry["selected"] for method, entry in models.items()}
                      for lang, models in result["languages"].items()}, indent=2))

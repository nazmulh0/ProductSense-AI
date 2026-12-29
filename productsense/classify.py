"""Question type classification: three classical ML models, real held-out evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from .data import assert_no_leakage

LABELS = ["open_ended", "yes_no"]

def training_rows(frame):
    """Missing labels and translations flagged by automatic checks are excluded."""
    assert_no_leakage(frame)
    keep = frame[frame["question_type"].isin(LABELS)].copy()
    keep = keep[keep["translation_status"] != "needs_review"]
    # Multiple answers of the same question are not independent classification examples.
    keep = keep.drop_duplicates(["qid", "lang"])
    for split in ("train", "validation", "test"):
        if set(keep.loc[keep["split"] == split, "question_type"]) != set(LABELS):
            raise ValueError(f"Split {split} is missing a question-type class")
    return keep

def vectorizer():
    return FeatureUnion([
        ("word", TfidfVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1, 2),
                                  sublinear_tf=True, max_features=50_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 sublinear_tf=True, max_features=80_000))
    ])

def metrics(y_true, y_pred):
    return {
        "n": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "report": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "labels": LABELS,
    }

def report_by_language(frame, pred):
    evaluated = frame.copy()
    evaluated["prediction"] = pred
    return {
        "overall": metrics(evaluated["question_type"], evaluated["prediction"]),
        "by_language": {lang: metrics(g["question_type"], g["prediction"])
                        for lang, g in evaluated.groupby("lang")},
    }

def train_classical(frame, output):
    frame = training_rows(frame)
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    output.mkdir(parents=True, exist_ok=True)
    # Fit text features once on training questions only, then tune using validation only.
    features = vectorizer()
    x_train = features.fit_transform(train["question"])
    x_val = features.transform(val["question"])
    x_test = features.transform(test["question"])
    specs = [
        ("naive_bayes", MultinomialNB, {"alpha": [.1, .5, 1.0]}),
        ("logistic_regression", LogisticRegression, {"C": [.25, 1.0, 4.0], "max_iter": [1000],
                                                       "class_weight": ["balanced"]}),
        ("linear_svm", LinearSVC, {"C": [.25, 1.0, 4.0], "class_weight": ["balanced"],
                                    "random_state": [42]}),
    ]
    results = {}
    for name, cls, grid in specs:
        best = None
        for params in ParameterGrid(grid):
            clf = cls(**params)
            clf.fit(x_train, train["question_type"])
            score = f1_score(val["question_type"], clf.predict(x_val), average="macro", zero_division=0)
            if best is None or score > best[0]:
                best = (float(score), params, clf)
        score, params, clf = best
        results[name] = {"validation_macro_f1": score, "parameters": params,
                         "test": report_by_language(test, clf.predict(x_test))}
        # Pipeline contains the same already trained vectorizer and estimator.
        joblib.dump(Pipeline([("features", features), ("classifier", clf)]), output / f"{name}.joblib")
        print(f"{name}: val macro-F1={score:.4f}; test macro-F1={results[name]['test']['overall']['macro_f1']:.4f}")
    winner = max(results, key=lambda n: results[n]["validation_macro_f1"])
    report = {"task": "question_type (source-derived weak labels)", "selected_on_validation": winner,
              "models": results}
    (output / "classical_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--output", type=Path, default=Path("artifacts/classification"))
    args = p.parse_args()
    train_classical(pd.read_csv(args.data, keep_default_na=False), args.output)

if __name__ == "__main__":
    main()

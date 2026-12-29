"""Render EDA and actual measured evaluation figures (no placeholder scores)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .data import assert_no_leakage

def generate(data, artifacts):
    frame = pd.read_csv(data, keep_default_na=False)
    assert_no_leakage(frame)
    output = artifacts / "reports"
    output.mkdir(parents=True, exist_ok=True)
    summary = frame.groupby(["split", "lang", "category"]).size().rename("rows").reset_index()
    summary.to_csv(output / "dataset_distribution.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pd.crosstab(frame["category"], frame["lang"]).plot.bar(ax=axes[0], rot=0)
    axes[0].set_title("Question-answer rows by product category")
    axes[0].set_ylabel("Rows")
    observations = frame.drop_duplicates(["qid", "lang"])
    for lang, group in observations.groupby("lang"):
        axes[1].hist(group["question"].str.len(), bins=30, alpha=.5, label=lang)
    axes[1].set_xlabel("Question length (characters)")
    axes[1].set_ylabel("Questions")
    axes[1].set_title("Question length by language")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "eda.png", dpi=150)
    plt.close(fig)

    models = []
    classical_path = artifacts / "classification/classical_metrics.json"
    bert_path = artifacts / "bert/bert_metrics.json"
    if classical_path.is_file():
        for name, result in json.loads(classical_path.read_text())["models"].items():
            models.append({"model": name, "macro_f1": result["test"]["overall"]["macro_f1"],
                           "accuracy": result["test"]["overall"]["accuracy"]})
    if bert_path.is_file():
        result = json.loads(bert_path.read_text())
        models.append({"model": "mBERT", "macro_f1": result["test"]["overall"]["macro_f1"],
                       "accuracy": result["test"]["overall"]["accuracy"]})
    if models:
        table = pd.DataFrame(models).set_index("model")
        table.to_csv(output / "classification_comparison.csv")
        ax = table.plot.bar(figsize=(8, 4), ylim=(0, 1), rot=15)
        ax.set_title("Question-type classification on held-out products")
        ax.figure.tight_layout()
        ax.figure.savefig(output / "classification_comparison.png", dpi=150)
        plt.close(ax.figure)
    retrieval_path = artifacts / "retrieval/retrieval_metrics.json"
    if retrieval_path.is_file():
        result = json.loads(retrieval_path.read_text())["test"]
        table = pd.DataFrame([{"method": method, **values["overall"]} for method, values in result.items()])
        table.to_csv(output / "retrieval_comparison.csv", index=False)
        ax = table.set_index("method")[["hit_at_1", "recall_at_5", "mrr"]].plot.bar(
            figsize=(8, 4), ylim=(0, 1), rot=0)
        ax.set_title("Answer-only retrieval on held-out products")
        ax.figure.tight_layout()
        ax.figure.savefig(output / "retrieval_comparison.png", dpi=150)
        plt.close(ax.figure)
    return output

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    print(generate(args.data, args.artifacts))

"""Fine-tune actual multilingual BERT using native PyTorch training loops."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd
from .classify import LABELS, report_by_language, training_rows

MODEL_NAME = "bert-base-multilingual-cased"

def run(frame, output, epochs=3, batch_size=16, max_length=128, seed=42):
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    frame = training_rows(frame)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)}).to(device)

    class Questions(Dataset):
        def __init__(self, subset):
            self.rows = subset.reset_index(drop=True)
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, idx):
            row = self.rows.iloc[idx]
            return str(row["question"]), LABELS.index(row["question_type"])

    def collate(batch):
        texts, ids = zip(*batch)
        data = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        data["labels"] = torch.tensor(ids, dtype=torch.long)
        return data

    subsets = {name: frame[frame["split"] == name].copy() for name in ("train", "validation", "test")}
    loaders = {name: DataLoader(Questions(subset), batch_size=batch_size, shuffle=name == "train",
                               collate_fn=collate) for name, subset in subsets.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    n_steps = epochs * len(loaders["train"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * n_steps), n_steps)

    def predict(loader):
        model.eval()
        pred, labels, losses = [], [], []
        with torch.no_grad():
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                result = model(**batch)
                pred.extend(result.logits.argmax(dim=1).cpu().tolist())
                labels.extend(batch["labels"].cpu().tolist())
                losses.append(float(result.loss.item()))
        return pred, labels, float(np.mean(losses))

    history, best_f1 = [], -1.0
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in loaders["train"]:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            result = model(**batch)
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(result.loss.item()))
        predictions, labels, loss = predict(loaders["validation"])
        score = float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0))
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "validation_loss": loss,
               "validation_macro_f1": score}
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best_f1:
            best_f1 = score
            model.save_pretrained(output / "best_model")
            tokenizer.save_pretrained(output / "best_model")

    # Reload validation-selected model before touching test data.
    model = AutoModelForSequenceClassification.from_pretrained(output / "best_model").to(device)
    predictions, _, loss = predict(loaders["test"])
    report = {"task": "question_type", "model": MODEL_NAME, "device": str(device),
              "validation_macro_f1": best_f1, "history": history,
              "test_loss": loss,
              "test": report_by_language(subsets["test"], [LABELS[i] for i in predictions])}
    (output / "bert_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--output", type=Path, default=Path("artifacts/bert"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    run(pd.read_csv(args.data, keep_default_na=False), args.output,
        epochs=args.epochs, batch_size=args.batch_size)

if __name__ == "__main__":
    main()

"""Create aligned Bengali machine translations; resumable and source-aware."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import pandas as pd
from .data import assert_no_leakage

MODEL_NAME = "facebook/nllb-200-distilled-600M"

def numeric_tokens(text):
    table = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    return sorted(re.findall(r"\d+(?:\.\d+)?", str(text).translate(table)))

def translation_status(original, translated):
    if not translated.strip() or not re.search(r"[\u0980-\u09FF]", translated):
        return "needs_review"
    if numeric_tokens(original) != numeric_tokens(translated):
        return "needs_review"
    # This is only a basic heuristic, not human approval.
    return "machine_unreviewed"

def join_bilingual(frame, translations):
    bn = []
    for row in frame.to_dict("records"):
        q, a = translations.get(str(row["question"])), translations.get(str(row["answer"]))
        if not q or not a:
            continue
        status = "needs_review" if any(
            translation_status(orig, tran) == "needs_review"
            for orig, tran in ((row["question"], q), (row["answer"], a))
        ) else "machine_unreviewed"
        bn.append({**row, "question": q, "answer": a, "lang": "bn",
                   "translation_origin": MODEL_NAME, "translation_status": status})
    out = pd.concat([frame, pd.DataFrame(bn)], ignore_index=True)
    assert_no_leakage(out)
    return out

def translate_batch(texts, tokenizer, model, device):
    import torch
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.inference_mode():
        generated = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("ben_Beng"),
                                   max_new_tokens=256, num_beams=2)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/processed/english.csv"))
    p.add_argument("--output", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cache", type=Path, default=Path("data/processed/translation_cache.jsonl"))
    args = p.parse_args()
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    frame = pd.read_csv(args.input, keep_default_na=False)
    assert_no_leakage(frame)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.cache.exists():
        for line in args.cache.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                if record["model"] == MODEL_NAME:
                    existing[record["source"]] = record["translated"]
            except (ValueError, KeyError):
                continue
    unique = list(dict.fromkeys([*frame["question"].astype(str), *frame["answer"].astype(str)]))
    todo = [t for t in unique if t not in existing]
    print(f"{len(existing):,} cached; translating {len(todo):,} unique strings.")
    if todo:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang="eng_Latn")
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device).eval()
        with args.cache.open("a", encoding="utf-8") as f:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i:i + args.batch_size]
                outputs = translate_batch(batch, tokenizer, model, device)
                for src, dest in zip(batch, outputs):
                    f.write(json.dumps({"source": src, "translated": dest, "model": MODEL_NAME},
                                       ensure_ascii=False) + "\n")
                    existing[src] = dest
                f.flush()
                if i % (args.batch_size * 25) == 0:
                    print(f"{min(i + len(batch), len(todo))}/{len(todo)} translated", flush=True)
    results = join_bilingual(frame, existing)
    # Retain flagged rows for review; training will exclude them, not silently claim they are valid.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    review = results[results["lang"] == "bn"].sample(n=min(300, sum(results["lang"] == "bn")), random_state=42)
    originals = frame[["pair_id", "question", "answer"]].rename(columns={"question":"english_question","answer":"english_answer"})
    review.merge(originals, on="pair_id").to_csv(args.output.parent / "translation_review.csv", index=False)
    print(results.groupby(["lang", "translation_status"]).size().to_string())

if __name__ == "__main__":
    main()

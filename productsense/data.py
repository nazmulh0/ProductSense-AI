"""Prepare product-level, bilingual-ready experiments from Amazon-PQA."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

CATEGORIES = ("monitors", "smartwatches")
SEED = 42
SPLITS = ("train", "validation", "test")


def clean(value):
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if v is not None)
    if isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip()


def stable_id(*values):
    return hashlib.sha256("\x1f".join(map(str, values)).encode("utf-8")).hexdigest()[:24]


def read_records(path):
    """Read JSONL or JSON arrays; stream large arrays if ijson is installed."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as f:
        first = f.read(4096).lstrip()
    if not first:
        return
    if first.startswith("["):
        try:
            import ijson
        except ImportError:
            with path.open(encoding="utf-8-sig") as f:
                yield from json.load(f)
        else:
            with path.open("rb") as f:
                yield from ijson.items(f, "item")
        return
    # Source files may be newline-delimited or a JSON object with a record list.
    with path.open(encoding="utf-8-sig") as f:
        first_line = f.readline()
        try:
            row = json.loads(first_line)
        except json.JSONDecodeError:
            f.seek(0)
            row = json.load(f)
            if isinstance(row, dict):
                for key in ("data", "records", "questions"):
                    if isinstance(row.get(key), list):
                        yield from row[key]
                        return
                if "question_text" in row:
                    yield row
                    return
                yield from (v for v in row.values() if isinstance(v, dict))
                return
            if isinstance(row, list):
                yield from row
                return
            raise ValueError(f"Unsupported JSON shape: {path}")
        if isinstance(row, dict) and "question_text" in row:
            yield row
            for line in f:
                if line.strip():
                    yield json.loads(line)
        elif isinstance(row, dict):
            for key in ("data", "records", "questions"):
                if isinstance(row.get(key), list):
                    yield from row[key]
                    return
            yield from (v for v in row.values() if isinstance(v, dict))
        elif isinstance(row, list):
            yield from row
        else:
            raise ValueError(f"Unsupported JSON shape: {path}")


def question_type(value):
    value = clean(value).lower()
    if value in {"1", "1.0", "yes", "true", "y", "yes/no", "yes-no", "yes_no"}:
        return "yes_no"
    if value in {"0", "0.0", "no", "false", "n", "open-ended", "open_ended", "wh"}:
        return "open_ended"
    return None


def normalize(raw, category):
    """Do not infer a missing class label, and keep real ASINs for filtering."""
    if not isinstance(raw, dict):
        return []
    asin = clean(raw.get("asin_id") or raw.get("asin")).upper()
    q = clean(raw.get("question_text") or raw.get("question"))
    a_field = raw.get("answers") or raw.get("answer_text") or raw.get("answer")
    if not asin or not q or not a_field:
        return []
    qid = clean(raw.get("question_id")) or stable_id(asin, q.casefold())
    # Canonicalize a duplicated question even when source IDs disagree.
    canonical_qid = stable_id(asin, q.casefold())
    answers = a_field if isinstance(a_field, list) else [a_field]
    output = []
    for candidate in answers:
        if isinstance(candidate, dict):
            candidate = candidate.get("answer_text") or candidate.get("answer") or candidate.get("text")
        answer = clean(candidate)
        if not answer:
            continue
        row_id = stable_id(canonical_qid, answer.casefold())
        output.append({
            "pair_id": row_id, "qid": canonical_qid, "source_question_id": qid,
            "asin": asin, "category": category,
            "item_name": clean(raw.get("item_name")) or asin,
            "brand": clean(raw.get("brand_name")),
            "question": q, "answer": answer, "lang": "en",
            "question_type": question_type(raw.get("question_type", raw.get("is_yes-no_question", raw.get("questionType")))),
            "answer_polarity": clean(raw.get("answer_aggregated", raw.get("yes-no_answer", raw.get("answerType")))),
            "translation_origin": "original", "translation_status": "original",
        })
    return output


def sample_products(paths, target_per_category=5000, max_pairs_per_product=40, seed=SEED):
    """Sample whole product groups with multiple questions, enabling nontrivial ranking."""
    result, stats = [], {}
    rng = random.Random(seed)
    for category, path in paths.items():
        groups = defaultdict(dict)
        seen, normalized = 0, 0
        for raw in read_records(path):
            seen += 1
            for r in normalize(raw, category):
                normalized += 1
                group = groups[r["asin"]]
                group.setdefault(r["pair_id"], r)
        eligible = [g for g in groups.values() if len({r["qid"] for r in g.values()}) >= 3]
        rng.shuffle(eligible)
        chosen = []
        for group in eligible:
            rows = sorted(group.values(), key=lambda row: row["pair_id"])
            rng.shuffle(rows)
            # Cap repeated answers for a single popular question.
            per_q = defaultdict(list)
            for row in rows:
                if len(per_q[row["qid"]]) < 3:
                    per_q[row["qid"]].append(row)
            first_round = [r[0] for r in per_q.values()]
            remaining = [r for rs in per_q.values() for r in rs[1:]]
            limit = max_pairs_per_product
            rows = (first_round + remaining)[:limit]
            if len(rows) > 2:
                chosen.extend(rows)
            if len(chosen) >= target_per_category:
                break
        result.extend(chosen)
        stats[category] = {"source_records_read": seen, "normalized_pairs_before_dedup": normalized,
                           "eligible_products": len(eligible), "sampled_pairs": len(chosen)}
    frame = pd.DataFrame(result)
    if frame.empty:
        raise ValueError("No eligible products. Inspect raw schema and minimum questions.")
    # An ASIN may occur in multiple source files: dedupe globally.
    return frame.drop_duplicates("pair_id").reset_index(drop=True), stats


def group_split(frame, seed=SEED):
    if frame["asin"].nunique() < 7:
        raise ValueError("Need at least 7 distinct products for train/validation/test.")
    first = GroupShuffleSplit(n_splits=1, test_size=.30, random_state=seed)
    train_ix, rest_ix = next(first.split(frame, groups=frame["asin"]))
    rest = frame.iloc[rest_ix]
    second = GroupShuffleSplit(n_splits=1, test_size=.50, random_state=seed)
    val_ix, test_ix = next(second.split(rest, groups=rest["asin"]))
    out = frame.copy()
    out["split"] = ""
    out.loc[frame.index[train_ix], "split"] = "train"
    out.loc[rest.index[val_ix], "split"] = "validation"
    out.loc[rest.index[test_ix], "split"] = "test"
    assert_no_leakage(out)
    return out


def assert_no_leakage(frame):
    if not set(frame["split"]).issubset(SPLITS) or frame["split"].isna().any():
        raise ValueError("Unexpected split")
    for column in ("asin", "qid", "pair_id"):
        if frame.groupby(column)["split"].nunique().max() > 1:
            raise ValueError(f"Leakage across splits: {column}")


def describe(frame, source_stats):
    return {
        "source": "Amazon-PQA",
        "seed": SEED,
        "source_stats": source_stats,
        "rows": int(len(frame)),
        "products": int(frame["asin"].nunique()),
        "questions": int(frame["qid"].nunique()),
        "split_rows": frame["split"].value_counts().to_dict(),
        "split_products": frame.groupby("split")["asin"].nunique().to_dict(),
        "question_types": frame["question_type"].fillna("missing").value_counts().to_dict(),
        "category_rows": frame["category"].value_counts().to_dict(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--output", type=Path, default=Path("data/processed/english.csv"))
    p.add_argument("--target-per-category", type=int, default=5000)
    args = p.parse_args()
    paths = {c: args.raw / f"amazon_pqa_{c}.json" for c in CATEGORIES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        p.error("Missing dataset files: " + ", ".join(missing))
    frame, stats = sample_products(paths, target_per_category=args.target_per_category)
    frame = group_split(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    report = describe(frame, stats)
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

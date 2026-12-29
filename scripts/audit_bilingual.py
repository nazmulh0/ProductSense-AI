"""Audit bilingual CSV alignment and translation quality indicators without changing data.

Heuristic flags request human review; they do not establish semantic correctness.
The generated review CSV contains third-party text and must remain private.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

BENGALI = re.compile(r"[\u0980-\u09ff]")
DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
FIELDS = ("question", "answer")
ALIGN_FIELDS = ("qid", "source_question_id", "asin", "category", "item_name", "brand",
                "split", "question_type", "answer_polarity")


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?", text.translate(DIGITS)))


def repeated_phrase(text):
    words = [w.strip("।.,:;!?()[]\"'") for w in text.casefold().split()]
    words = [w for w in words if w]
    return any(words[i:i+n] * 4 == words[i:i+4*n]
               for n in range(1, 5) for i in range(len(words) - 4*n + 1))


def quality_flags(source, translated):
    flags = []
    if not BENGALI.search(translated):
        flags.append("no_bengali_script")
    if numbers(source) != numbers(translated):
        flags.append("numeric_mismatch")
    if repeated_phrase(translated):
        flags.append("repeated_phrase")
    src_words, bn_words = len(source.split()), len(translated.split())
    if src_words >= 12 and bn_words < .45 * src_words:
        flags.append("severe_shortening")
    if bn_words >= 18 and bn_words > 2.5 * max(src_words, 1):
        flags.append("severe_expansion")
    return flags


def audit(rows):
    lang = Counter(r["lang"] for r in rows)
    en = {r["pair_id"]: r for r in rows if r["lang"] == "en"}
    bn = {r["pair_id"]: r for r in rows if r["lang"] == "bn"}
    duplicates = len(rows) - len({(r["lang"], r["pair_id"]) for r in rows})
    aligned = set(en) & set(bn)
    mismatches = Counter(k for i in aligned for k in ALIGN_FIELDS if en[i][k] != bn[i][k])
    splits = defaultdict(set)
    for row in rows:
        splits[row["asin"]].add(row["split"])
    field_checks = {field: Counter() for field in FIELDS}
    flagged, new_flags = [], Counter()
    additional = Counter()
    for pair_id in sorted(aligned):
        e, b = en[pair_id], bn[pair_id]
        detail = {field: quality_flags(e[field], b[field]) for field in FIELDS}
        for field in FIELDS:
            field_checks[field]["contains_bengali_script"] += bool(BENGALI.search(b[field]))
            field_checks[field]["empty"] += not bool(b[field].strip())
            field_checks[field]["unchanged"] += e[field].strip().casefold() == b[field].strip().casefold()
            field_checks[field]["numeric_mismatch"] += "numeric_mismatch" in detail[field]
        for flag in set(detail["question"] + detail["answer"]):
            if flag in {"repeated_phrase", "severe_shortening", "severe_expansion"}:
                additional[flag] += 1
        extras = any(flag in {"repeated_phrase", "severe_shortening", "severe_expansion"}
                     for flags in detail.values() for flag in flags)
        if extras:
            new_flags[b["translation_status"]] += 1
        if b["translation_status"] == "needs_review" or any(detail.values()):
            flagged.append({"pair_id": pair_id, "category": b["category"], "split": b["split"],
                            "existing_status": b["translation_status"],
                            "question_flags": ";".join(detail["question"]),
                            "answer_flags": ";".join(detail["answer"]),
                            "english_question": e["question"], "bangla_question": b["question"],
                            "english_answer": e["answer"], "bangla_answer": b["answer"]})
    report = {
        "language_counts": dict(lang), "paired_ids": len(aligned),
        "unmatched_english_ids": len(set(en)-set(bn)), "unmatched_bangla_ids": len(set(bn)-set(en)),
        "duplicate_pair_language_rows": duplicates, "metadata_mismatches": dict(mismatches),
        "products_in_multiple_splits": sum(len(s) > 1 for s in splits.values()),
        "field_checks": {k: dict(v) for k, v in field_checks.items()},
        "both_fields_contain_bengali": sum(all(BENGALI.search(r[k]) is not None for k in FIELDS) for r in bn.values()),
        "existing_status": dict(Counter(r["translation_status"] for r in bn.values())),
        "additional_review_reasons": dict(additional),
        "additional_review_rows_by_existing_status": dict(new_flags),
        "total_review_candidates": len(flagged),
        "remaining_without_these_flags": len(aligned)-len(flagged),
        "limitation": "Heuristics do not prove semantic accuracy or source language; manual bilingual review is required.",
    }
    return report, flagged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("data/processed/bilingual.csv"))
    p.add_argument("--output", type=Path, default=Path("data/processed/translation_audit.csv"))
    args = p.parse_args()
    with args.input.open(encoding="utf-8", newline="") as f:
        report, flagged = audit(list(csv.DictReader(f)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["pair_id", "category", "split", "existing_status", "question_flags", "answer_flags",
               "english_question", "bangla_question", "english_answer", "bangla_answer"]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flagged)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

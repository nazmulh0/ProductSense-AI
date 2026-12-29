# Dataset preparation manifest

Verified from the private, completed Colab dataset downloaded on 2026-12-29. These are actual data-preparation counts, not model evaluation results. No customer question/answer text or model checkpoint is included here.

## Source

- Amazon-PQA: [AWS Open Data Registry](https://registry.opendata.aws/amazon-pqa/).
- Categories: monitors and smartwatches.
- Cleaning: deduplicated Q&A, sampled product groups with at least three distinct questions, seed 42; ASIN-grouped train/validation/test split.
- Bengali text: NLLB-200 distilled 600M machine translation; not native Bengali data.

## Prepared rows

| Split | English original | Bengali unreviewed (automatic checks passed) | Bengali flagged |
|---|---:|---:|---:|
| train | 6,869 | 6,507 | 362 |
| validation | 1,526 | 1,448 | 78 |
| test | 1,614 | 1,538 | 76 |
| Total | 10,009 | 9,493 | 516 |

Total dataset: **20,018 rows**. The 516 flagged Bengali rows are retained for review, excluded from model experiments. Passing automatic checks is not human validation.

Product groups: 505 overall; no ASIN overlaps across the three splits.

Private CSV SHA-256: `bb79847c6827a58099d70ec0d255569cf2e4d61f3e28856da60910da229b4808` (fingerprint only).

## Reproduce

Run the download, preparation and translation steps in [RUNBOOK.md](RUNBOOK.md). Model versions, devices and dependencies may affect the exact translated text. See [DATA_SOURCES.md](DATA_SOURCES.md) for upstream terms and citation. The full original and translated customer file remains private because the registry and dataset README describe different conditions and some records include contact details. The public interface provides a limited, reviewed educational excerpt with [attribution and notices](demo/DATA_NOTICE.md); the full file can be loaded locally.

## Post-run bilingual quality audit

Run `python scripts/audit_bilingual.py` to check all rows and generate a private review CSV and summary JSON. On the downloaded dataset, both questions and answers contain Bengali script in 9,950 paired rows. All 10,009 English/Bengali IDs align; no mismatched alignment metadata, duplicated pair-language rows, or product split overlaps were detected.

Beyond the original 516 flagged rows, additional conservative heuristics flagged 188 previously unflagged pairs for repetition or unusually short/long translations. The union consists of 704 review candidates. The other 9,305 pairs did not trigger these checks; this does not imply human-verified translation quality. A small stratified manual sample also found omitted details and occasional non-English source text, so the `en` tag should be understood as the source-side label rather than verified language identification. The audit is non-destructive: existing training exclusions remain unchanged until a reviewed dataset version is created.

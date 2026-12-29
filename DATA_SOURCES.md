# Data sources and usage

## Main dataset: Amazon-PQA

- Registry: https://registry.opendata.aws/amazon-pqa/
- Documentation: https://amazon-pqa.s3.amazonaws.com/readme.txt
- Monitors: https://amazon-pqa.s3.amazonaws.com/amazon_pqa_monitors.json
- Smartwatches: https://amazon-pqa.s3.amazonaws.com/amazon_pqa_smartwatches.json
- Paper: Rozen et al., NAACL 2021, [Answering Product-Questions by Utilizing Questions from Other Contextually Similar Products](https://aclanthology.org/2021.naacl-main.23/).

The paper's raw extraction includes 170,529 monitor and 166,400 smartwatch questions.
These are published raw counts, not our verified cleaned counts. The registry
lists CDLA-Permissive-1.0, while the included README describes classroom-copy
conditions and third-party rights. Do not publish raw data, translated copies
or model checkpoints until the applicable terms are confirmed. Keep the citation.

## Bilingual augmentation

NLLB-200 distilled 600M (https://huggingface.co/facebook/nllb-200-distilled-600M):
CC-BY-NC-4.0, research use only. Generated Bengali is translated text, not native
customer queries. Review a representative held-out sample and preserve technical
values, product names and model IDs. Publish code without restricted data.

## Optional secondary benchmark

Amazon ePQA: https://github.com/amazon-science/contextual-product-qa (CDLA-Sharing-1.0).
Human graded candidate evidence: 0 irrelevant, 1 helpful, 2 fully answering.
Separate auxiliary benchmark; not claimed as an electronics-only dataset and
not mixed into the main product holdout.

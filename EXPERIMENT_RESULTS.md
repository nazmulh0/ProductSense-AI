# ProductSense AI — completed experiment

**Run:** Google Colab, Tesla T4 GPU, 2026-12-29. Verified from the completed notebook and downloaded private metric files. Dataset fingerprint matches [DATASET_MANIFEST.md](DATASET_MANIFEST.md). These are aggregate measurements, not customer Q&A records.

## Question-type classification

Directly fine-tuned `bert-base-multilingual-cased` for three epochs (batch size 16, AdamW, cross-entropy). The best validation macro-F1 checkpoint was epoch 3. Classification distinguishes yes/no from open-ended questions; it does **not** measure answer correctness. Test: 2,613 distinct question-language examples (1,337 source-language, 1,276 Bengali).

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Bengali macro-F1 | English-side macro-F1 |
|---|---:|---:|---:|---:|---:|
| Multinomial NB | 79.75% | 78.84% | 78.50% | 77.11% | 79.73% |
| Logistic regression | 86.20% | 86.95% | 86.87% | 84.35% | 89.25% |
| Linear SVM | 86.44% | 86.68% | 86.57% | 83.77% | 89.24% |
| mBERT | **94.29%** | **93.65%** | **93.61%** | **88.27%** | **98.65%** |

Linear SVM is the validation-selected classical baseline. mBERT improves its test macro-F1 by 7.03 percentage points. Logistic regression happened to score slightly higher than SVM on test, but this does not justify changing the validation-selected baseline.

## Answer retrieval

Held-out products; answer-only text; candidates from the selected product and language; original question ID/exact matching answer as weak relevance labels. 2,000 eligible test queries (1,000 per language), mean 31.59 candidates.

| Method | Hit@1 | Recall@5 | MRR | Bengali MRR | English-side MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 35.95% | 56.26% | 47.65% | 44.77% | 50.52% |
| TF-IDF cosine | 41.50% | 61.19% | 53.05% | 50.30% | 55.80% |
| Multilingual E5 | **44.85%** | **65.98%** | **56.40%** | 49.80% | **63.01%** |
| BM25 + E5 (RRF) | 42.35% | 63.75% | 54.37% | 49.91% | 58.83% |

E5 leads overall. Bengali validation MRR favors TF-IDF (51.29%); English-side validation MRR favors E5 (62.84%). The application chooses its default method per language by validation MRR among available models, not by test scores. Hit@1 and Recall@5 are ranking metrics, not independently assessed answer accuracy.

### Selective answer gating on validation (post-run)

A live demo exposed an irrelevant low-similarity answer. An additional validation-only sweep chooses the lowest lexical cutoff achieving at least 60% weak-label Hit@1 among accepted queries and at least 10% coverage. This deliberately trades coverage for fewer low-evidence answers; it is not a human-validated confidence score.

| Language / method | Selected cosine cutoff | Accepted validation queries | Hit@1 among accepted |
|---|---:|---:|---:|
| Bengali TF-IDF | 0.30 | 315 / 1,000 | 60.63% |
| English-side TF-IDF | 0.25 | 548 / 1,000 | 61.68% |
| Bengali BM25 | 0.25 | 334 / 1,000 | 60.18% |
| English-side BM25 | 0.25 | 433 / 1,000 | 66.28% |

The original held-out ranking measurements above are unchanged; selective test accuracy has not been established. Every displayed evidence item now has to pass its method's cutoff. Reproduce the sweep with `python -m productsense.calibrate`.

## Verification and limitations

- Reloaded the actual fine-tuned checkpoint and correctly classified four newly authored smoke-test questions, two in each language. TF-IDF and E5 both returned evidence for a bilingual HDMI query; product/language ID checks, embedding-row fingerprints and no-evidence fallback passed. A handful of smoke tests is not a new accuracy benchmark.
- 20,018 prepared Q&A rows; 516 flagged Bengali rows excluded. The additional post-run audit identified 188 more candidates for review. This experiment **does not** use those additional exclusions; cleaning/retraining would require a new dataset version and new evaluation.
- Bengali is machine-translated, not a native-speaker test set. Some source-side records are not English. Weak question-type labels, incomplete relevance annotations and heuristic confidence cutoffs limit interpretation.
- The compact app export contains the validation-selected classical classifier, TF-IDF and reports; full mBERT inference requires the separately exported checkpoint. E5 inference also needs the encoder and aligned embeddings.
- Run dependencies: Python 3.13.18, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, joblib 1.6.0, pandas 2.2.3, NumPy 2.4.6, Transformers 4.57.6, sentence-transformers 5.7.0. Use matching scikit-learn versions for serialized estimators.

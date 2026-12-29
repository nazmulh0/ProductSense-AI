# ProductSense AI

Bilingual English/Bengali electronics product question answering with classical
ML and BERT. The project is for an undergraduate ML laboratory, not an
autonomous purchasing or refund system.

## Research questions

1. How do TF-IDF + Multinomial Naive Bayes, Logistic Regression and Linear SVM
   compare with directly fine-tuned multilingual BERT for question-type classification?
2. How do TF-IDF cosine, BM25, multilingual E5 dense retrieval and RRF hybrid
   retrieval compare at finding relevant answer evidence for a selected product?
3. How do English and translated Bengali queries differ in retrieval success?

The model does not invent an answer, and never transfers an answer from another
product. If the evidence is weak, it abstains. It distinguishes question type from
answer relevance. The primary source contains automatically-derived question-type
labels, not manually labeled arbitrary intents.

## Plan

- Download official Amazon-PQA monitor and smartwatch subsets.
- Clean/deduplicate, retain ASIN and question ID, group-split by product before translation.
- Create aligned Bengali translations for questions/answers using NLLB (academic use)
  and preserve original English evidence; label every translation as machine-generated.
- Train classical question classifiers and directly fine-tune mBERT on Colab if needed.
- Evaluate answer retrieval on held-out products with answer-only candidate indexes.
- Export real metrics, checkpoints and a Streamlit demo.

See [Data sources](DATA_SOURCES.md). Public repository contains code and docs only;
raw third-party data, translations, model binaries, credentials and personal reports
are excluded. See [experiment results](EXPERIMENT_RESULTS.md) for the verified
Colab run's aggregate metrics, protocol and limitations.

## Run and evaluate

Follow [RUNBOOK.md](RUNBOOK.md) or open the self-contained
[ProductSense AI Colab notebook](notebooks/ProductSense_AI_Colab.ipynb).
Use the GPU runtime for NLLB translations and mBERT fine-tuning. Classical
models and retrieval can also be run locally. The notebook is deliberately
unexecuted; it does not contain invented evaluation results.

The Streamlit interface loads only actual artifacts from a completed run.
For evaluation, execute `python -m productsense.reporting` after the models.

## Current verification

Fourteen regression tests pass against a small synthetic **test fixture only**:
data normalization, source formats, ASIN split isolation, translation identity,
classical-model fitting, sparse and hybrid ranking, and fallback handling.
This is implementation verification, not a benchmark on Amazon-PQA. The separate
completed Colab experiment evaluates 2,613 held-out classification questions
and 2,000 answer-retrieval queries. An additional checkpoint smoke test confirmed
English and Bengali inference from the saved models.

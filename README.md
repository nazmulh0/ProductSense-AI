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
are excluded. No evaluation numbers are asserted before a real run.

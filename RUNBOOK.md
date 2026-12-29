# Run ProductSense AI

## Recommended: Google Colab GPU

1. Open https://colab.research.google.com/ and upload `notebooks/ProductSense_AI_Colab.ipynb`.
2. Switch to a GPU runtime. The notebook embeds the original repository source and
   does not require a GitHub repository or API key.
3. Run each cell in order. Data downloading and translation can take a long time;
   the free Colab runtime may disconnect. The translator supports resumable cache
   in the current runtime; download/cache it between sessions if needed.
4. Inspect dataset manifest and translation review CSV. Check actual clean counts,
   missing labels, imbalance and potential translation errors before reporting.
5. Review actual model metrics, export private run artifacts, and extract into the
   local repository. Do not upload third-party data or research-only weights to GitHub.

## Local Python

A fresh Python 3.11 or 3.12 virtual environment is recommended.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m productsense.data --target-per-category 5000
python -m productsense.translate --batch-size 16
python scripts/audit_bilingual.py
python -m productsense.classify
python -m productsense.train_bert --epochs 3 --batch-size 16
python -m productsense.retrieval --max-queries-per-language 1000
python -m productsense.reporting
python -m unittest discover -s tests -v
streamlit run app.py
~~~

Use `python -m productsense.retrieval --skip-dense` for a lexical-only smoke run.
It is not a complete experiment. For GPU training, switch to Colab instead of
trying to fit all models into a low-memory laptop runtime.

The default classification problem is yes/no vs open-ended question types. It is
**not** the same task as answer relevance. Naive Bayes, Logistic Regression,
Linear SVM and mBERT share product-level splits and use macro-F1 and accuracy.
The answer retrieval experiment uses answer-only text to avoid exact question
copy leakage, labels all stored answers of that question ID as relevant, and
scores on the same selected product. Relevance judgments are incomplete:
another answer may also be correct. The app uses an explicitly uncalibrated
similarity threshold; it abstains when no sufficient evidence is found.
Do not interpret translated test samples as independent native-speaker testing.

## Git publishing

The local repository is initialized and stage commits are preserved.
If GitHub CLI authentication or network is unavailable, resume from a working
terminal after resolving connectivity:

~~~sh
gh auth login -h github.com
gh auth status
# From this repository, if the public repository has NOT been created:
gh repo create nazmulh0/ProductSense-AI --public --source=. --remote=origin --push
# If origin already exists instead:
git push -u origin main
~~~

Verify `git remote -v` and `git status -sb` first. Never commit private reports,
credentials, Amazon data, translated data or model checkpoints. All project
scripts and the notebook are tracked; generated data and artifacts are ignored.

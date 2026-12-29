"""Create a self-contained Colab notebook from the current tracked source code."""
from __future__ import annotations
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["requirements.txt", "README.md", "DATA_SOURCES.md", "DATASET_MANIFEST.md", "EXPERIMENT_RESULTS.md", "RUNBOOK.md", "app.py",
           "demo/__init__.py", "demo/catalog.py", "demo/app.py", "demo/educational.py", "demo/fallback.py", "demo/educational_manifest.json", "demo/research_metrics.json", "demo/requirements.txt", "demo/DATA_NOTICE.md",
           *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "productsense").glob("*.py"))],
           "scripts/download_data.py", "scripts/audit_bilingual.py", "scripts/assemble_archive.py", "scripts/import_colab_parts.py", "scripts/test_local_demo.py",
           *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_*.py"))]]

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip().splitlines(keepends=True)}

def build():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (ROOT / name).read_bytes())
    payload = base64.b64encode(buffer.getvalue()).decode()
    bootstrap = f"""# This is the repository's original source snapshot; it contains no dataset or trained weights.
import base64, io, os, subprocess, sys, zipfile
from pathlib import Path
workdir = Path('/content/ProductSense-AI') if Path('/content').exists() else Path.cwd() / 'ProductSense-Run'
workdir.mkdir(parents=True, exist_ok=True)
source = {payload!r}
with zipfile.ZipFile(io.BytesIO(base64.b64decode(source))) as archive:
    archive.extractall(workdir)
os.chdir(workdir)
print('Working directory:', workdir)
def run(*args):
    process = subprocess.Popen([sys.executable, '-u', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, process.args)"""
    cells = [
        md("""# ProductSense AI
## Bilingual Electronics Product Question Answering using Classical ML and BERT

This notebook is designed for Google Colab. Select **Runtime → Change runtime type → T4 GPU** before running the translation and BERT cells. It is not pre-executed: outputs and metrics are produced only when you run it with real Amazon-PQA data.

We use Amazon-PQA (Rozen et al., NAACL 2021) monitors and smartwatches, not fabricated Q&A. Keep full customer data and model checkpoints private; the public project includes aggregate results and a small separately reviewed educational excerpt. NLLB is non-commercial research-only. The original dataset's question-type labels are automatically derived and translation is not native Bengali customer data."""),
        md("## 1. Initialize isolated code and install dependencies"),
        code(bootstrap),
        code("%pip install -q -r requirements.txt"),
        code("""import torch, platform
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not enabled')
if not torch.cuda.is_available():
    print('For efficient translation and mBERT fine-tuning, enable a GPU runtime.')"""),
        md("## 2. Download official category files\nThe files can be large. The downloader uses direct official HTTPS endpoints, atomic temporary files and skips previously completed downloads. No account key is required."),
        code("run('scripts/download_data.py')"),
        md("## 3. Preprocessing and leakage-free product split\nThe preparation script removes duplicate question-answer pairs and selects products with at least three distinct questions. Whole ASIN groups are assigned to train, validation or test before translation. The target is approximately 5,000 English Q&A pairs per category, not a guaranteed cleaned count."),
        code("run('-m', 'productsense.data', '--target-per-category', '5000')"),
        code("""import pandas as pd
from productsense.data import assert_no_leakage
df = pd.read_csv('data/processed/english.csv', keep_default_na=False)
assert_no_leakage(df)
print('Unique products:', df.asin.nunique())
print('Unique questions:', df.qid.nunique())
display(df.groupby(['split', 'category']).size().rename('rows').reset_index())
display(df[['category', 'question', 'answer', 'question_type']].sample(5, random_state=42))"""),
        md("## 4. Prepare bilingual dataset\nNLLB produces a machine-translated Bengali question and answer for each selected English pair. IDs and splits remain unchanged. A resumable JSONL cache is kept locally. Numeric/script checks flag suspicious translations; these rows are excluded from model experiments, but translations that pass still need human review."),
        code("run('-m', 'productsense.translate', '--batch-size', '16')"),
        code("""df = pd.read_csv('data/processed/bilingual.csv', keep_default_na=False)
assert_no_leakage(df)
display(df.groupby(['split', 'lang', 'translation_status']).size().rename('rows').reset_index())
print('Review data/processed/translation_review.csv before claiming language quality.')"""),
        code("run('scripts/audit_bilingual.py')"),
        md("## 5. Exploratory data analysis"),
        code("""run('-m', 'productsense.reporting')
from IPython.display import Image, display
display(Image('artifacts/reports/eda.png'))
display(pd.crosstab(df['lang'], df['question_type']))"""),
        md("## 6. Classical machine learning\nTrain Multinomial Naive Bayes, Logistic Regression and Linear SVM using word/character TF-IDF. Hyperparameters are selected on validation macro-F1, not test performance. The task is question-type classification (yes/no or open-ended), not answer correctness."),
        code("run('-m', 'productsense.classify')"),
        code("""import json
classical = json.load(open('artifacts/classification/classical_metrics.json'))
display(pd.DataFrame([{'model': model, 'validation_macro_f1': result['validation_macro_f1'],
                      'accuracy': result['test']['overall']['accuracy'],
                      'test_macro_f1': result['test']['overall']['macro_f1']}
                     for model, result in classical['models'].items()]))"""),
        md("## 7. Direct multilingual BERT fine-tuning\nFine-tune bert-base-multilingual-cased for the same task using AdamW and cross-entropy. Reload the best validation checkpoint before evaluating the test set. This is a real training stage, not a pre-trained similarity API."),
        code("run('-m', 'productsense.train_bert', '--epochs', '3', '--batch-size', '16')"),
        code("""bert = json.load(open('artifacts/bert/bert_metrics.json'))
display(pd.DataFrame(bert['history']))
print('mBERT test macro-F1:', bert['test']['overall']['macro_f1'])"""),
        md("## 8. Question answering / answer retrieval\nCompare TF-IDF cosine, BM25, multilingual E5 and BM25+E5 rank fusion. Each query sees candidate **answer text only**, within the selected ASIN and language. The original question ID defines weak retrieval ground truth, not exhaustive human relevance labels."),
        code("run('-m', 'productsense.retrieval', '--max-queries-per-language', '1000')"),
        code("run('-m', 'productsense.calibrate')"),
        code("""ranking = json.load(open('artifacts/retrieval/retrieval_metrics.json'))
display(pd.DataFrame([{'method': model, **result['overall']} for model, result in ranking['test'].items()]))
display(pd.DataFrame([{'model': model, 'language': lang, **metrics}
                      for model, result in ranking['test'].items()
                      for lang, metrics in result['by_language'].items()]))"""),
        md("## 9. Evaluation plots and regression tests"),
        code("""run('-m', 'productsense.reporting')
run('-m', 'unittest', 'discover', '-s', 'tests', '-v')
display(Image('artifacts/reports/classification_comparison.png'))
display(Image('artifacts/reports/retrieval_comparison.png'))"""),
        md("## 10. Private checkpoint export\nOptional: run this cell only if you want to download your own experiment outputs. Never commit the downloaded artifacts or datasets to a public repository. The archive may be large. Extract it into your local ProductSense-AI project and run streamlit run app.py."),
        code("""import shutil, zipfile
from pathlib import Path
archive = Path('productsense-private-run.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for directory in ('data/processed', 'artifacts'):
        for path in Path(directory).rglob('*'):
            if path.is_file() and path.name != '.gitkeep':
                z.write(path, arcname=str(path))
print('Private output archive:', archive.resolve())"""),
        code("""# Smaller lexical-only demo for a laptop; no need to wait for mBERT weights.
root = Path('artifacts')
selected = json.load(open(root/'classification/classical_metrics.json'))['selected_on_validation']
paths = [root/'classification/classical_metrics.json', root/'classification'/f'{selected}.joblib',
         root/'bert/bert_metrics.json', root/'retrieval/retrieval_metrics.json',
         root/'retrieval/tfidf.joblib', root/'retrieval/lexical_thresholds.json', *list((root/'reports').glob('*'))]
with zipfile.ZipFile('productsense-lexical-demo.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for path in paths:
        if path.is_file():
            z.write(path, str(path))
print('Compact private demo archive: productsense-lexical-demo.zip')"""),
        code("""# Optional byte-for-byte backup if the large single-file download stalls.
run('scripts/assemble_archive.py', 'productsense-private-run.zip', '--split')"""),
        md("In Colab, download productsense-private-run.zip using the Files panel. For academic reproducibility record GPU, dependency versions, cleaned sample counts, translation review and actual results. Do not describe this notebook as executed until all training cells have successfully run."),
    ]
    notebook = {"cells": cells, "metadata": {"colab": {"provenance":[]}, "accelerator": "GPU",
                "kernelspec": {"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python","version":"3.10"}},
                "nbformat":4, "nbformat_minor":4}
    path = ROOT / "notebooks" / "ProductSense_AI_Colab.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path)

if __name__ == "__main__":
    build()

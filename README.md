# ProductSense AI

**Intelligent bilingual question answering for e-commerce electronics**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://psense-ai.streamlit.app/)
[![Tests](https://github.com/nazmulh0/ProductSense-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/nazmulh0/ProductSense-AI/actions/workflows/ci.yml)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nazmulh0/ProductSense-AI/blob/main/notebooks/ProductSense_AI_Colab.ipynb)

ProductSense AI helps a shopper retrieve product-specific answer evidence in **English or Bengali (বাংলা)**. Built as an undergraduate machine learning research project, it compares foundational text ML techniques with directly fine-tuned multilingual BERT and multilingual semantic retrieval. It does not generate unsupported facts or retrieve evidence from unrelated products.

## Project overview

| Research data | Prepared bilingual rows | Classification test | Retrieval test |
|---|---:|---:|---:|
| Amazon-PQA monitors & smartwatches | **20,018** | **2,613 questions** | **2,000 queries** |

The completed experiment used a Google Colab Tesla T4 GPU. The original English-side answers and machine-translated Bengali counterparts were aligned by ID. Product-level train/validation/test splits prevent the same product appearing across splits.

### Try ProductSense AI

**[Open the live Streamlit application →](https://psense-ai.streamlit.app/)**

The public Streamlit dashboard puts the actual research dataset statistics, model comparisons and evaluation first. The small Q&A tab uses **real Amazon-PQA educational excerpts**: 12 product groups and 68 bilingual Q&A rows selected from the actual prepared dataset, with the trained character-level TF-IDF transformer exported from the Colab experiment. It matches source questions to their associated customer answers. The experiment's answer-only retrieval benchmark is different from the live example.

The full 20,018-row prepared file is available for local educational use or can be uploaded in the Q&A tab for the current session. The public repository does not expose the full customer text, which contains contact details and other links. Read the [data notice and citation](demo/DATA_NOTICE.md) before using the public excerpt. The public dashboard does not serve mBERT or E5 checkpoints. Q&A uses trained TF-IDF with optional AI-assisted question normalization on uncertain queries; no generated product facts or API-derived benchmark scores are used. A missing price field produces a no-data response. Set the optional `GROQ_API_KEY` as a private environment variable or Streamlit secret if available; never commit credentials. Only the query and, for the vetted public excerpt, already-public source question choices are sent to the optional normalization service. Private uploaded/local records and answers are not sent.


## System architecture

```mermaid
flowchart TD
    A[Amazon-PQA: monitors and smartwatches] --> B[Cleaning and ASIN-level split]
    B --> C[NLLB English-to-Bengali translation]
    C --> D[Alignment and translation quality checks]
    D --> E[Question-type classification]
    D --> F[Product-scoped answer index]
    E --> G[NB / Logistic Regression / SVM / mBERT]
    F --> H[TF-IDF / BM25 / multilingual E5 / hybrid]
    G --> I[Validation selection and held-out evaluation]
    H --> I
    I --> J[Private research app and evidence gating]
    K[Selected real bilingual educational excerpt] --> L[CPU demo: trained TF-IDF source-question similarity]
    L --> M[Public Streamlit app]
    I -. Actual aggregate metrics .-> M
```

At inference time, the selected product and answer language constrain candidate retrieval. The question classifier distinguishes yes/no from open-ended questions. Ranking is followed by a similarity cutoff; insufficient evidence triggers abstention rather than an invented answer.

## Results

![Measured classification and answer-retrieval benchmark comparisons](docs/images/benchmarks.png)

### Question-type classification (held-out products)

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 78.84% | 78.50% |
| Logistic Regression | 86.95% | 86.87% |
| Linear SVM | 86.68% | 86.57% |
| **Fine-tuned multilingual BERT** | **93.65%** | **93.61%** |

The mBERT checkpoint was selected by validation Macro-F1 after three epochs, and achieved 88.27% Bengali Macro-F1 and 98.65% English-side Macro-F1. **Classification metrics describe question type, not answer accuracy.**

### Answer retrieval (held-out questions)

| Model | Hit@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| BM25 | 35.95% | 56.26% | 47.65% |
| TF-IDF cosine | 41.50% | 61.19% | 53.05% |
| **Multilingual E5** | **44.85%** | **65.98%** | **56.40%** |
| BM25 + E5 (RRF) | 42.35% | 63.75% | 54.37% |

E5 performed best overall. Bengali validation MRR favored TF-IDF, while English-side validation MRR favored E5. The app's research defaults are selected from validation performance. Full methodology, language breakdowns and the post-run selective evidence sweep are in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).

## Technology stack

| Stage | Tools and models |
|---|---|
| Data preparation | Python, pandas, Amazon-PQA, product-level splits |
| Bilingual augmentation | NLLB-200 distilled 600M, Unicode/numeric quality audit |
| Classical ML | TF-IDF, Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Neural ML | `bert-base-multilingual-cased`, PyTorch, Transformers |
| Retrieval | TF-IDF cosine, BM25, `intfloat/multilingual-e5-base`, RRF |
| Model evaluation | scikit-learn, Matplotlib, Macro-F1, Hit@1, Recall@5, MRR |
| Application | Streamlit, Python, CPU public demo, Colab GPU research |

## Run the public demo locally

Requires Python 3.11 or 3.12. No GPU, data download or API key is required. The small trained TF-IDF transformer and educational excerpt are included.

```bash
git clone https://github.com/nazmulh0/ProductSense-AI.git
cd ProductSense-AI
python -m venv .venv
source .venv/bin/activate  # macOS/Linux; on Windows: .venv\Scripts\activate
python -m pip install -r demo/requirements.txt
streamlit run demo/app.py
```

Open `http://localhost:8501`. Explore the research dashboard; in **Try Q&A**, select a real product and English or বাংলা, then search a question. To use the full prepared file locally without uploading any customer content:

```bash
PRODUCTSENSE_DATA_PATH=data/processed/bilingual.csv streamlit run demo/app.py
```

## Reproduce the research

For a complete experiment, open the [Colab notebook](https://colab.research.google.com/github/nazmulh0/ProductSense-AI/blob/main/notebooks/ProductSense_AI_Colab.ipynb), select a T4 GPU runtime and run each stage in order. The notebook embeds the source, not restricted data or weights, and is deliberately distributed without invented outputs. Follow [RUNBOOK.md](RUNBOOK.md) for local research installation, private artifact export and the full `app.py` entrypoint.

| Reference | Content |
|---|---|
| [Experiment report](EXPERIMENT_RESULTS.md) | Actual metrics, protocol and limitations |
| [Dataset manifest](DATASET_MANIFEST.md) | Verified counts, splits, fingerprint and translation audit |
| [Data sources](DATA_SOURCES.md) | Upstream attribution and usage conditions |
| [Runbook](RUNBOOK.md) | Training, private checkpoint handling, local inference |
| [Deployment guide](docs/DEPLOYMENT.md) | Public Streamlit Community Cloud configuration |

## Repository structure

```text
ProductSense-AI/
├── app.py                  # Private research-artifact UI
├── demo/                   # Research dashboard, real educational excerpt and trained TF-IDF
├── productsense/           # Preparation, translation, ML, BERT, retrieval, evaluation
├── notebooks/              # Self-contained Colab training workflow
├── scripts/                # Download, data audit and verified artifact import
├── tests/                  # Synthetic regression and demo UI tests
├── docs/                   # Deployment guide and aggregate benchmark visuals
├── data/                   # Private data directory (ignored)
├── artifacts/              # Private run outputs (ignored)
└── requirements.txt        # Full research dependencies
```

## Testing and reproducibility

```bash
python -m unittest discover -s tests -v
```

Pipeline regression tests use independently authored fixtures; public UI tests also verify the small real educational excerpt, checksum-verified trained TF-IDF and language/product isolation. They cover bilingual alignment, product-split leakage, classification, retrieval scope, evidence gating, archive checksums and the public demo. These tests do not constitute a research benchmark. GitHub Actions runs the lightweight suite on every push and pull request to `main`.

## Limitations and data responsibility

- Bengali research data is machine-translated rather than collected from native users. The completed run excluded 516 flagged rows; 188 more became review candidates after training.
- Source labels and relevance annotations are weak, not comprehensive human ratings. Similarity scores are not calibrated correctness probabilities.
- Aggregate research results, a small reviewed real-data bilingual educational excerpt and the trained character TF-IDF transformer are public. Full customer records, dense embeddings, classifier word vocabulary, neural checkpoints, personal reports and credentials remain outside Git. See [data notice](demo/DATA_NOTICE.md) for attribution, changes and non-commercial scope.
- The public demo is educational, not a shopping recommendation system and not a deployment of the restricted full research checkpoint.

## Citation

The research dataset is Amazon-PQA: Rozen et al., *Answering Product-Questions by Utilizing Questions from Other Contextually Similar Products*, NAACL 2021. See the [paper](https://aclanthology.org/2021.naacl-main.23/), [dataset documentation](DATA_SOURCES.md) and [CITATION.cff](CITATION.cff).

**Project author:** Nazmul Hossain · [GitHub](https://github.com/nazmulh0)

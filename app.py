"""Streamlit question-answering demo backed by locally trained artifacts."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from productsense.data import stable_id
from productsense.retrieval import AnswerRetriever, load_encoder, retrieval_rows, recommended_method
from productsense.inference import BertQuestionClassifier

DATA = Path("data/processed/bilingual.csv")
TFIDF = Path("artifacts/retrieval/tfidf.joblib")
DENSE = Path("artifacts/retrieval/answer_embeddings.npz")
CLASSICAL = Path("artifacts/classification/classical_metrics.json")
ROOT = Path("artifacts")
BERT = ROOT / "bert/best_model"
ENCODER = ROOT / "retrieval/encoder"
RANKING = ROOT / "retrieval/retrieval_metrics.json"
CUTOFFS = ROOT / "retrieval/lexical_thresholds.json"

st.set_page_config(page_title="ProductSense AI", page_icon="🔎", layout="wide")
st.title("ProductSense AI")
st.caption("Bilingual electronics product question answering • English / বাংলা")

@st.cache_resource(show_spinner="Loading local product knowledge and models…")
def load_resources(data_path, tfidf_path, use_dense):
    frame = retrieval_rows(pd.read_csv(data_path, keep_default_na=False))
    tfidf = joblib.load(tfidf_path)
    encoder, embedding, warning = None, None, None
    if use_dense:
        try:
            with np.load(DENSE, allow_pickle=False) as cached:
                keys = [stable_id(r.pair_id, r.lang, r.answer) for r in frame.itertuples()]
                if cached["keys"].tolist() != keys:
                    raise ValueError("Answer embedding row identifiers differ from the dataset")
                embedding = cached["embeddings"]
            encoder = load_encoder(ENCODER if ENCODER.is_dir() else None)
        except Exception as exc:
            encoder, embedding = None, None
            warning = f"Dense model unavailable; using lexical retrieval. ({type(exc).__name__})"
    engine = AnswerRetriever(frame, tfidf, encoder, embedding)
    classifier = None
    if CLASSICAL.exists():
        name = json.loads(CLASSICAL.read_text())["selected_on_validation"]
        path = ROOT / "classification" / f"{name}.joblib"
        if path.exists():
            classifier = joblib.load(path)
    return frame, engine, classifier, warning

@st.cache_resource(show_spinner="Loading fine-tuned mBERT checkpoint…")
def load_bert():
    return BertQuestionClassifier(BERT)

if not DATA.exists() or not TFIDF.exists():
    st.info("Training artifacts are not available yet. Run the provided Colab/local pipeline first. No fabricated products or scores are shown.")
    st.markdown("**Required:** `data/processed/bilingual.csv` and `artifacts/retrieval/tfidf.joblib`.")
    st.code("python -m productsense.retrieval", language="bash")
    st.stop()

with st.sidebar:
    use_dense = st.checkbox("Load multilingual dense retrieval", value=DENSE.exists() and ENCODER.is_dir(),
                            disabled=not DENSE.exists())
    st.caption("E5 uses a local model or downloads it once if not already available. No external LLM API.")
    if not DENSE.exists():
        st.caption("The full experiment export is needed to enable dense retrieval.")

frame, engine, classifier, warning = load_resources(str(DATA), str(TFIDF), use_dense)
if warning:
    st.warning(warning)
with st.sidebar:
    options = (["mBERT"] if (BERT / "config.json").is_file() else []) + (["Classical ML"] if classifier else [])
    classifier_choice = st.selectbox("Question classifier", options or ["None"])
validation = json.loads(RANKING.read_text()).get("validation", {}) if RANKING.is_file() else {}
cutoffs = json.loads(CUTOFFS.read_text()).get("languages", {}) if CUTOFFS.is_file() else {}
qa, benchmark = st.tabs(["Product Q&A", "Evaluation"])
with qa:
    col1, col2 = st.columns([1, 1])
    with col1:
        language_name = st.selectbox("Answer language", ["English", "বাংলা"])
        lang = "en" if language_name == "English" else "bn"
        category_options = sorted(frame.loc[frame["lang"] == lang, "category"].unique().tolist())
        if not category_options:
            st.warning("No data is available in the selected language.")
            st.stop()
        category = st.selectbox("Product category", category_options)
        products = frame[(frame["category"] == category) & (frame["lang"] == lang)][["asin", "item_name"]].drop_duplicates("asin")
        product_labels = dict(zip(products["asin"], products["item_name"]))
        asin = st.selectbox("Product", products["asin"].tolist(), format_func=lambda x: f"{product_labels[x]} ({x})")
        methods = list(engine.methods())
        default_method = recommended_method(methods, validation, lang)
        method = st.selectbox("Retrieval model", methods, index=methods.index(default_method), key=f"retrieval_{lang}_{use_dense}",
                              format_func=lambda x: {"tfidf":"TF-IDF / Cosine", "bm25":"BM25", "e5":"E5 semantic",
                                                     "hybrid":"BM25 + E5 hybrid"}[x])
    with col2:
        query = st.text_area("Ask a question" if lang == "en" else "পণ্য সম্পর্কে প্রশ্ন করুন", height=150)
        st.caption("Only evidence belonging to your selected product will be considered.")
        with st.expander("Evidence threshold"):
            cutoff = cutoffs.get(lang, {}).get(method, {}).get("selected")
            lexical = st.slider("Lexical similarity cutoff", 0., 1.,
                                float(cutoff["threshold"]) if cutoff else .30, .01,
                                key=f"lexical_{lang}_{method}")
            semantic = st.slider("Dense similarity cutoff", 0., 1., .78, .01)
            st.caption("Similarity cutoffs are heuristic, not calibrated probabilities.")
    if st.button("Find answer", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Enter a question / একটি প্রশ্ন লিখুন।")
        else:
            if classifier_choice == "mBERT":
                try:
                    st.caption(f"Question type: {load_bert().predict([query])[0]} (fine-tuned mBERT)")
                except Exception as exc:
                    st.warning(f"mBERT checkpoint could not be loaded ({type(exc).__name__}).")
                    if classifier:
                        st.caption(f"Question type: {classifier.predict([query])[0]} (classical fallback)")
            elif classifier_choice == "Classical ML":
                st.caption(f"Question type: {classifier.predict([query])[0]} (classical ML)")
            response = engine.search(asin, lang, query, method, lexical_threshold=lexical,
                                     semantic_threshold=semantic)
            if response["status"] != "possible_answer":
                st.warning("No sufficiently relevant evidence for this product. / এই পণ্যের জন্য যথেষ্ট প্রাসঙ্গিক তথ্য নেই।")
            else:
                for i, result in enumerate(response["results"]):
                    with st.container(border=True):
                        st.markdown("**Possible answer**" if i == 0 else "**Other retrieved evidence**")
                        st.write(result["answer"])
                        st.caption(f"ASIN: {result['asin']} • Source question: {result['source_question_id']} • "
                                   f"Ranking score: {result['ranking_score']:.3f}")
                        if lang == "bn":
                            st.caption("Machine-translated evidence; verify against the original English.")
                            original = frame[(frame["pair_id"] == result["pair_id"]) &
                                             (frame["lang"] == "en")]
                            if not original.empty:
                                with st.expander("English evidence from the same question"):
                                    for answer in original["answer"].unique()[:3]:
                                        st.write(answer)
                st.info("Answers originate from historical customer Q&A, not manufacturer-certified or current product facts.")

with benchmark:
    st.subheader("Measured experiment results")
    for path, label in [
        (ROOT / "reports/classification_comparison.csv", "Question classification"),
        (ROOT / "reports/retrieval_comparison.csv", "Product answer retrieval"),
        (ROOT / "reports/dataset_distribution.csv", "Dataset distribution")
    ]:
        if path.exists():
            st.markdown(f"**{label}**")
            st.dataframe(pd.read_csv(path), hide_index=True, use_container_width=True)
    for name in ["eda.png", "classification_comparison.png", "retrieval_comparison.png"]:
        path = ROOT / "reports" / name
        if path.exists():
            st.image(str(path))
    if not (ROOT / "reports/retrieval_comparison.csv").exists():
        st.caption("No measured results saved yet. Generate reports after training and evaluation.")

"""Streamlit Community Cloud entrypoint — public sample data only."""
from pathlib import Path
import json
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.catalog import build_demo


st.set_page_config(page_title="ProductSense AI", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem;}
h1 {letter-spacing: -0.04em; font-weight: 740;}
[data-testid="stSidebar"] {border-right: 1px solid #D9E6E8;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.demo-kicker {color: #127A78; font-size: 0.85rem; font-weight: 650;}
.app-subtitle {font-size: 1.1rem; color: #506375; margin: -0.5rem 0 1rem;}
@media (max-width: 680px) {.block-container {padding-top: 1rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_demo():
    return build_demo()


frame, retriever, classifier = load_demo()
experiment = json.loads((ROOT / "demo/research_metrics.json").read_text(encoding="utf-8"))
st.title("ProductSense AI")
st.markdown('<p class="app-subtitle">Bilingual, evidence-based answers for electronics products.</p>', unsafe_allow_html=True)
st.info("Public demo · Fictional catalogue, original English and Bengali examples. Research checkpoints and customer records are not published.", icon="ℹ️")

with st.sidebar:
    st.subheader("Choose a product")
    language = st.selectbox("Answer language", ["English", "বাংলা"])
    lang = "bn" if language == "বাংলা" else "en"
    category = st.selectbox("Category", ["monitors", "smartwatches"], format_func=str.title)
    products = frame[frame.category.eq(category)][["asin", "item_name"]].drop_duplicates()
    names = dict(zip(products.asin, products.item_name))
    product = st.selectbox("Product", list(names), format_func=names.get)
    st.caption(f"Fictional product ID: {product}")
    method = st.radio("Retrieval model", ["tfidf", "bm25"], format_func=lambda x: {"tfidf": "TF-IDF / cosine", "bm25": "BM25"}[x])
    with st.expander("Evidence cutoff"):
        cutoff = st.slider("Minimum lexical similarity", 0.15, 0.70, 0.25, 0.05)
        st.caption("Operating heuristic, not an accuracy or probability score.")
    st.divider()
    st.caption("Undergraduate ML research project · bilingual QA")
    st.link_button("Source code on GitHub", "https://github.com/nazmulh0/ProductSense-AI")

qa_tab, research_tab, about_tab = st.tabs(["Ask a question", "Research results", "Methodology"])
with qa_tab:
    selected = frame[(frame.asin == product) & (frame.lang == lang)].reset_index(drop=True)
    key = f"question_{product}_{lang}"
    example_key = f"example_{product}_{lang}"
    left, right = st.columns([1, 1.08], gap="large")
    with left:
        st.subheader(names[product])
        st.caption("Ask about the specifications in this sample catalogue.")
        example = st.selectbox("Example questions", selected.question.tolist(), key=example_key)
        st.button("Use example", on_click=lambda: st.session_state.update({key: example}))
        q = st.text_area("তোমার প্রশ্ন" if lang == "bn" else "Your question", value=selected.question.iloc[0], key=key, height=125, max_chars=500)
        submitted = st.button("Find answer", type="primary", use_container_width=True)
        if submitted:
            st.session_state["last_search"] = (product, lang, method, cutoff, q.strip())
        st.caption("Each answer is retrieved from the selected product only.")
    with right:
        st.subheader("Answer & evidence")
        last_search = st.session_state.get("last_search")
        if last_search != (product, lang, method, cutoff, q.strip()):
            st.container(border=True).info("Choose an example or enter your question, then select Find answer.")
        elif not q.strip():
            st.warning("একটি প্রশ্ন লিখুন।" if lang == "bn" else "Enter a question to continue.")
        else:
            kind = classifier.predict([q])[0]
            st.caption(f"Demo question classifier: {'Yes / no' if kind == 'yes_no' else 'Open-ended'}")
            response = retriever.search(product, lang, q, method, top_k=1, lexical_threshold=cutoff)
            if response["status"] != "possible_answer":
                st.warning("এই পণ্যের জন্য যথেষ্ট প্রাসঙ্গিক তথ্য নেই।" if lang == "bn" else "No sufficiently relevant evidence for this product. Try a specification listed in the example questions.")
            else:
                hit = response["results"][0]
                with st.container(border=True):
                    st.markdown('<p class="demo-kicker">Retrieved answer · sample catalogue</p>', unsafe_allow_html=True)
                    st.markdown(f"### {hit['answer']}")
                    st.caption(f"{hit['source_question_id']} | {'Cosine' if method == 'tfidf' else 'BM25'} score: {hit['ranking_score']:.3f}")
                    counterpart = frame[(frame.pair_id == hit["pair_id"]) & (frame.lang != lang)].iloc[0]
                    with st.expander("English counterpart" if lang == "bn" else "বাংলা উত্তর"):
                        st.write(counterpart.answer)
                st.caption("This is a fictional demonstration product, not shopping advice or a manufacturer's specification.")

with research_tab:
    st.subheader("Completed Colab experiment")
    st.caption("Verified metrics from the separate Amazon-PQA research run. They do not evaluate this small public demo.")
    a, b, c = st.columns(3)
    a.metric("Prepared bilingual rows", f"{experiment['dataset_rows']:,}")
    b.metric("mBERT question-type macro-F1", "93.61%")
    c.metric("E5 retrieval Recall@5", "65.98%")
    st.markdown("#### Question-type classification")
    cl = pd.DataFrame(experiment["classification"]).set_index("model")
    st.bar_chart(cl[["macro_f1", "accuracy"]].mul(100), y_label="Score (%)", color=["#127A78", "#8BA6B7"])
    st.dataframe(cl.mul(100).round(2).rename(columns={"accuracy": "Accuracy (%)", "macro_f1": "Macro-F1 (%)", "bn_macro_f1": "Bengali F1 (%)", "en_macro_f1": "English-side F1 (%)"}), use_container_width=True)
    st.caption(f"Held-out product split; {experiment['classification_test_questions']:,} test question-language examples. Question type is not answer correctness.")
    st.markdown("#### Answer retrieval")
    rt = pd.DataFrame(experiment["retrieval"]).set_index("method")
    st.bar_chart(rt[["hit_at_1", "recall_at_5", "mrr"]].mul(100), y_label="Score (%)", color=["#8BA6B7", "#127A78", "#C39156"])
    st.dataframe(rt.mul(100).round(2).rename(columns={"hit_at_1": "Hit@1 (%)", "recall_at_5": "Recall@5 (%)", "mrr": "MRR (%)"}), use_container_width=True)
    st.caption(f"{experiment['retrieval_test_queries']:,} held-out queries, weak relevance labels. These metrics are not independent human-judged answer accuracy.")
    st.link_button("Read full experiment report", "https://github.com/nazmulh0/ProductSense-AI/blob/main/EXPERIMENT_RESULTS.md")

with about_tab:
    st.subheader("How the system works")
    st.markdown("1. Select a product and language.\n2. Classify the question type with a text ML model.\n3. Rank candidates from that product using TF-IDF or BM25.\n4. Return evidence only above the selected similarity cutoff, or abstain.")
    st.markdown("#### Public demo vs. research run")
    st.write("The public version uses independently authored bilingual specifications for eight fictional devices, fits TF-IDF and a small Linear SVM at startup, and runs on CPU. The full research project separately fine-tunes multilingual BERT and evaluates multilingual E5 retrieval using a private prepared dataset. The full research model is not served here.")
    st.markdown("#### Limitations")
    st.write("The research Bengali dataset contains machine translations and weak labels. The original evaluation is product-held-out, with 516 flagged Bengali rows excluded. An additional 188 review candidates were found after that run. Similarity gating reduces low-evidence answers but cannot guarantee correctness.")
    st.link_button("Data provenance and usage", "https://github.com/nazmulh0/ProductSense-AI/blob/main/DATA_SOURCES.md")

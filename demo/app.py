"""Streamlit Community Cloud entrypoint — public sample data only."""
from pathlib import Path
import json
import sys
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.catalog import build_demo


st.set_page_config(page_title="ProductSense AI", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
:root {
  --ink: #173148; --muted: #526b7e; --accent: #087e86;
  --line: #dce6ee; --surface: #ffffff; --canvas: #f1f6fa;
}
.stApp {background: var(--canvas);}
.block-container {max-width: 1230px; padding: 1.65rem 2.3rem 3rem;}
header[data-testid="stHeader"] {background: transparent;}
h1,h2,h3,h4 {letter-spacing: -.025em; color: var(--ink);}
h3 {font-weight: 700;}
.ps-hero {
  border-radius: 22px; padding: 1.35rem 1.75rem 1.3rem;
  background: radial-gradient(ellipse at 96% 0%, #24737a 0%, transparent 52%), #173148;
  color: #fff; box-shadow: 0 10px 22px #17314816;
}
.ps-hero h1 {font-size: clamp(1.9rem, 4.5vw, 2.65rem); margin: 0; padding: 0; color: white; font-weight: 760; letter-spacing: -.055em; line-height: 1.1;}
.ps-hero p {margin: .55rem 0 0; color: #d9edf1; font-size: 1.01rem; max-width: 48rem;}
.ps-hero .ps-mode {display: inline-block; margin-top: .6rem; color: #d8edf0; font-size: .84rem; border: 1px solid #ffffff35; padding: .35rem .7rem; border-radius: 8px; background: #ffffff0e;}
[data-testid="stTabs"] [role="tablist"] {gap: .6rem; padding-top: .18rem; border-bottom: 1px solid var(--line);}
[data-testid="stTabs"] [role="tab"] {font-size: 1rem; font-weight: 650; padding: .65rem .45rem;}
.st-key-product_controls, .st-key-question_panel, .st-key-answer_panel, .st-key-research_overview {
  background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
  box-shadow: 0 5px 20px #1731480a; padding: 1rem 1.15rem;
}
.st-key-product_controls h3, .st-key-question_panel h3, .st-key-answer_panel h3 {font-size: 1.25rem; padding: .15rem 0; }
.st-key-answer_panel {min-height: 230px;}
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stSelectbox"] .react-aria-ComboBox > div:has([role="combobox"]),
div[data-testid="stTextArea"] textarea {border-radius: 12px; background-color: #f5f8fa; border: 1px solid #d1dfe8; color: var(--ink);}
div[data-testid="stTextArea"] textarea {padding: .85rem; line-height: 1.6;}
.stButton button, .stDownloadButton button, .stLinkButton a {
  min-height: 43px; border-radius: 11px; font-weight: 650;
  transition: transform 130ms ease, box-shadow 130ms ease, background 130ms ease;
  border: 1px solid #c6d6e1; color: var(--ink);
  background: linear-gradient(180deg,#fff 0%,#eaf1f5 100%);
  box-shadow: 0 3px 0 #b9cbd6, 0 5px 13px #1731480b, inset 0 1px 0 #fff;
}
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg,#159e9e 0%,#08747e 100%);
  border: 1px solid #09666f; color: #fff;
  box-shadow: 0 4px 0 #07525e, 0 8px 17px #086c7e22, inset 0 1px 0 #ffffff43;
}
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {transform: translateY(-1px); border-color: #76a9b1;}
.stButton button:active, .stDownloadButton button:active, .stLinkButton a:active {transform: translateY(3px); box-shadow: 0 1px 0 #9bb5c1;}
.stButton button:focus-visible, .stDownloadButton button:focus-visible, .stLinkButton a:focus-visible {outline: 3px solid #66c5cf; outline-offset: 3px;}
.ps-answer-label {font-size: .83rem; color: #087e86; font-weight: 720; margin: 0 0 .65rem;}
.ps-initial {color: #526b7e; line-height: 1.65; margin: .3rem 0 .65rem;}
.ps-answerbox {border-left: 4px solid #159e9e; background: #eaf7f6; border-radius: 10px; padding: 1rem 1.1rem; margin: .6rem 0;}
.ps-answerbox strong {font-size: 1.22rem; color: #173148; line-height: 1.6;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; color: #173148; font-weight: 690;}
[data-testid="stMetricLabel"] {color: #526b7e;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #526b7e;}
@media(max-width: 680px) {
 .block-container {padding: 1rem .9rem 2rem;}
 .ps-hero {padding: 1.35rem; border-radius: 16px;}
 [data-testid="stTabs"] [role="tab"] {font-size: .88rem; padding: .65rem .25rem;}
}
@media(prefers-reduced-motion: reduce) {
 .stButton button, .stDownloadButton button, .stLinkButton a {transition: none;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_demo():
    return build_demo()


def comparison_chart(frame, label, metrics, colors):
    """Grouped, unstacked percentages with the same visible 0–100 axis."""
    long = frame[metrics].mul(100).reset_index().melt(id_vars=label, var_name="Metric", value_name="Score")
    long["Metric"] = long["Metric"].replace({"macro_f1": "Macro-F1", "accuracy": "Accuracy",
                                            "hit_at_1": "Hit@1", "recall_at_5": "Recall@5", "mrr": "MRR"})
    domain = [dict(macro_f1="Macro-F1", accuracy="Accuracy", hit_at_1="Hit@1", recall_at_5="Recall@5", mrr="MRR")[m] for m in metrics]
    return (alt.Chart(long).mark_bar(cornerRadiusEnd=4)
            .encode(x=alt.X("Score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y(f"{label}:N", title=None, sort=frame.index.tolist(), axis=alt.Axis(labelLimit=210)),
                    yOffset=alt.YOffset("Metric:N", sort=domain),
                    color=alt.Color("Metric:N", scale=alt.Scale(domain=domain, range=colors),
                                    legend=alt.Legend(title=None, orient="top")),
                    tooltip=[alt.Tooltip(f"{label}:N", title="Model"), "Metric:N", alt.Tooltip("Score:Q", format=".2f", title="Score (%)")])
            .properties(height=215)
            .configure_view(stroke=None)
            .configure_axis(gridColor="#dce6ee", labelColor="#526b7e", titleColor="#526b7e", labelFontSize=11)
            .configure_legend(labelColor="#173148", labelFontSize=11))


frame, retriever, classifier = load_demo()
experiment = json.loads((ROOT / "demo/research_metrics.json").read_text(encoding="utf-8"))
st.markdown("""
<section class="ps-hero">
  <h1>ProductSense AI</h1>
  <p>Product questions, answered in your language. Explore electronics with bilingual, evidence-based search.</p>
  <span class="ps-mode">Public demo · Fictional products · English &amp; বাংলা</span>
</section>
""", unsafe_allow_html=True)
qa_tab, research_tab, about_tab = st.tabs(["Ask a question", "Research results", "Methodology"])

with qa_tab:
    with st.container(border=True, key="product_controls"):
        st.subheader("Choose a product")
        cols = st.columns([1, 1.55, 1], gap="medium")
        with cols[0]:
            category = st.selectbox("Category", ["monitors", "smartwatches"], format_func=str.title)
        products = frame[frame.category.eq(category)][["asin", "item_name"]].drop_duplicates()
        names = dict(zip(products.asin, products.item_name))
        with cols[1]:
            product = st.selectbox("Product", list(names), format_func=names.get, key=f"product_{category}")
        with cols[2]:
            language = st.selectbox("Answer language", ["English", "বাংলা"])
        lang = "bn" if language == "বাংলা" else "en"
        with st.expander("Advanced retrieval settings"):
            method = st.radio("Retrieval model", ["tfidf", "bm25"], format_func=lambda x: {"tfidf": "TF-IDF / cosine", "bm25": "BM25"}[x], horizontal=True)
            cutoff = st.slider("Minimum lexical similarity", 0.15, 0.70, 0.25, 0.05)
            st.caption("Similarity is a retrieval score, not a correctness probability.")
    selected = frame[(frame.asin == product) & (frame.lang == lang)].reset_index(drop=True)
    key = f"question_{product}_{lang}"
    example_key = f"example_{product}_{lang}"
    if key not in st.session_state:
        st.session_state[key] = selected.question.iloc[0]

    def use_example():
        if st.session_state[example_key]:
            st.session_state[key] = st.session_state[example_key]

    def clear_question():
        st.session_state[key] = ""
        st.session_state[example_key] = None
        st.session_state["last_search"] = None

    left, right = st.columns([1, 1.04], gap="medium")
    with left:
        with st.container(border=True, key="question_panel"):
            st.subheader("Your question" if lang == "en" else "তোমার প্রশ্ন")
            st.caption(f"{names[product]} · {product}")
            st.selectbox("Example questions", selected.question.tolist(), index=None,
                         placeholder="Choose a common question…", key=example_key, on_change=use_example)
            q = st.text_area("তোমার প্রশ্ন" if lang == "bn" else "Your question", key=key,
                             label_visibility="collapsed", height=105, max_chars=500,
                             placeholder="পণ্য সম্পর্কে প্রশ্ন লিখুন…" if lang == "bn" else "Ask about a specification…")
            cta, clear = st.columns([2.3, 1], gap="medium")
            with cta:
                submitted = st.button("Find answer", type="primary", use_container_width=True)
            with clear:
                st.button("Clear", on_click=clear_question, use_container_width=True)
            if submitted:
                st.session_state["last_search"] = (product, lang, method, cutoff, q.strip())
            st.caption("Example questions fill the text box automatically. Search is limited to this product.")
    with right:
        with st.container(border=True, key="answer_panel"):
            st.subheader("Answer & evidence" if lang == "en" else "উত্তর ও প্রমাণ")
            last_search = st.session_state.get("last_search")
            if last_search != (product, lang, method, cutoff, q.strip()):
                st.markdown('<p class="ps-initial">Choose an example or ask a question. The most relevant answer from the selected product will appear here.</p>', unsafe_allow_html=True)
                st.caption("No external LLM calls · product-specific retrieval")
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
                    st.markdown('<p class="ps-answer-label">Retrieved answer · sample catalogue</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ps-answerbox"><strong>{escape(hit["answer"])}</strong></div>', unsafe_allow_html=True)
                    st.caption(f"{hit['source_question_id']} | {'Cosine' if method == 'tfidf' else 'BM25'} score: {hit['ranking_score']:.3f}")
                    counterpart = frame[(frame.pair_id == hit["pair_id"]) & (frame.lang != lang)].iloc[0]
                    with st.expander("English counterpart" if lang == "bn" else "বাংলা উত্তর"):
                        st.write(counterpart.answer)
                    st.download_button("Save answer", data=f"Product: {names[product]}\nQuestion: {q}\nAnswer: {hit['answer']}\nEvidence ID: {hit['source_question_id']}\nFictional public demo catalogue.\n", file_name="productsense-answer.txt", mime="text/plain")
                    st.caption("Fictional demonstration product, not a manufacturer specification.")

with research_tab:
    st.subheader("Completed Colab experiment")
    st.caption("Verified metrics from the separate Amazon-PQA research run. They do not evaluate this public demo.")
    cl = pd.DataFrame(experiment["classification"]).set_index("model")
    rt = pd.DataFrame(experiment["retrieval"]).set_index("method")
    with st.container(border=True, key="research_overview"):
        a, b, c = st.columns(3)
        a.metric("Prepared bilingual rows", f"{experiment['dataset_rows']:,}")
        b.metric("mBERT question-type macro-F1", f"{cl.loc['Multilingual BERT','macro_f1']:.2%}")
        c.metric("E5 retrieval Recall@5", f"{rt.loc['Multilingual E5','recall_at_5']:.2%}")
    st.markdown("#### Question-type classification")
    st.altair_chart(comparison_chart(cl, "model", ["macro_f1", "accuracy"], ["#087e86", "#9ab6c7"]), use_container_width=True, theme=None)
    st.dataframe(cl.mul(100).round(2).rename(columns={"accuracy": "Accuracy (%)", "macro_f1": "Macro-F1 (%)", "bn_macro_f1": "Bengali F1 (%)", "en_macro_f1": "English-side F1 (%)"}), use_container_width=True)
    st.caption(f"Held-out product split; {experiment['classification_test_questions']:,} test question-language examples. Question type is not answer correctness.")
    st.markdown("#### Answer retrieval")
    st.altair_chart(comparison_chart(rt, "method", ["hit_at_1", "recall_at_5", "mrr"], ["#9ab6c7", "#087e86", "#b98042"]), use_container_width=True, theme=None)
    st.dataframe(rt.mul(100).round(2).rename(columns={"hit_at_1": "Hit@1 (%)", "recall_at_5": "Recall@5 (%)", "mrr": "MRR (%)"}), use_container_width=True)
    st.caption(f"{experiment['retrieval_test_queries']:,} held-out queries, weak relevance labels. These are not independent human-judged answer accuracy.")
    st.link_button("Full experiment report", "https://github.com/nazmulh0/ProductSense-AI/blob/main/EXPERIMENT_RESULTS.md")
    st.download_button("Download research metrics", data=json.dumps(experiment, indent=2), file_name="productsense-research-metrics.json", mime="application/json")

with about_tab:
    st.subheader("How the system works")
    st.markdown("1. Select a product and language.\n2. Classify the question type with a text ML model.\n3. Rank candidates from that product using TF-IDF or BM25.\n4. Return evidence only above the selected similarity cutoff, or abstain.")
    st.markdown("#### Public demo vs. research run")
    st.write("The public version uses independently authored bilingual specifications for eight fictional devices, fits TF-IDF and a small Linear SVM at startup, and runs on CPU. The full research project separately fine-tunes multilingual BERT and evaluates multilingual E5 retrieval using a private prepared dataset. The full research model is not served here.")
    st.markdown("#### Limitations")
    st.write("The research Bengali dataset contains machine translations and weak labels. The original evaluation is product-held-out, with 516 flagged Bengali rows excluded. An additional 188 review candidates were found after that run. Similarity gating reduces low-evidence answers but cannot guarantee correctness.")
    st.link_button("Data provenance and usage", "https://github.com/nazmulh0/ProductSense-AI/blob/main/DATA_SOURCES.md")

st.divider()
st.caption("Academic portfolio by Nazmul Hossain · ProductSense AI")
st.link_button("Source code on GitHub", "https://github.com/nazmulh0/ProductSense-AI")

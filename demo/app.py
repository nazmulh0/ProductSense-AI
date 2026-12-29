"""Research-first Streamlit interface for ProductSense AI."""
from pathlib import Path
import json
import logging
import os
import sys
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.educational import CATALOG, MANIFEST, default_catalog, load_transformer, read_catalog
from demo.fallback import resolve_question

st.set_page_config(page_title="ProductSense AI", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
:root {--ink:#173148;--muted:#526b7e;--line:#dce6ee;--canvas:#f1f6fa;}
.stApp {background:var(--canvas);}
.block-container {max-width:1200px;padding:1.6rem 2rem 2rem;}
header[data-testid="stHeader"] {background:transparent;}
h1,h2,h3,h4 {letter-spacing:-.025em;color:var(--ink);}
.ps-hero {border-radius:20px;padding:1.35rem 1.65rem;background:radial-gradient(ellipse at 98% 0%,#24737a 0%,transparent 58%),#173148;box-shadow:0 9px 20px #17314817;}
.ps-hero h1 {font-size:clamp(1.8rem,4vw,2.45rem);margin:0;padding:0;color:white;font-weight:760;letter-spacing:-.045em;}
.ps-hero p {margin:.45rem 0 0;color:#e0eef0;font-size:.95rem;}
[data-testid="stTabs"] [role="tablist"] {gap:.65rem;border-bottom:1px solid var(--line);}
[data-testid="stTabs"] [role="tab"] {font-size:1rem;font-weight:650;padding:.65rem .35rem;}
.st-key-overview_metrics,.st-key-classification_card,.st-key-retrieval_card,.st-key-dataset_card,.st-key-qa_card {background:white;border:1px solid var(--line);border-radius:16px;padding:1rem 1.15rem;box-shadow:0 5px 18px #1731480a;}
[data-testid="stMetricValue"] {font-weight:700;font-variant-numeric:tabular-nums;color:#173148;}
[data-testid="stMetricLabel"] {color:#526b7e;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color:#526b7e !important;opacity:1 !important;}
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stSelectbox"] .react-aria-ComboBox > div:has([role="combobox"]),
div[data-testid="stTextArea"] textarea {border-radius:10px;background:#f5f8fa;border:1px solid #d1dfe8;color:#173148;}
.stButton button,.stLinkButton a {min-height:42px;border:1px solid #c6d6e1;border-radius:11px;color:#173148;font-weight:650;background:linear-gradient(180deg,#fff,#eaf1f5);box-shadow:0 3px 0 #b9cbd6,0 5px 13px #1731480b,inset 0 1px 0 #fff;transition:transform 130ms ease,box-shadow 130ms ease;}
.stButton button[data-testid="stBaseButton-primary"],.stButton button[kind="primary"] {background:linear-gradient(180deg,#159e9e,#08747e);border:1px solid #09666f;color:#fff;box-shadow:0 4px 0 #07525e,0 8px 17px #086c7e22,inset 0 1px 0 #ffffff43;}
.stButton button:hover,.stLinkButton a:hover {transform:translateY(-1px);}
.stButton button:active,.stLinkButton a:active {transform:translateY(3px);box-shadow:0 1px 0 #9bb5c1;}
.stButton button:focus-visible,.stLinkButton a:focus-visible {outline:3px solid #66c5cf;outline-offset:3px;}
.ps-answer {border-left:4px solid #159e9e;background:#eaf7f6;border-radius:10px;padding:1rem 1.1rem;font-size:1.1rem;line-height:1.6;}
@media(max-width:680px){.block-container{padding:1rem .8rem 2rem}.ps-hero{padding:1.1rem}[data-testid="stTabs"] [role="tab"]{font-size:.85rem;padding:.6rem .2rem}}
@media(prefers-reduced-motion:reduce){.stButton button,.stLinkButton a{transition:none}}
</style>
<section class="ps-hero"><h1>ProductSense AI</h1><p>Bilingual e-commerce question answering · Machine learning research · English & বাংলা</p></section>
""", unsafe_allow_html=True)

experiment = json.loads((ROOT / "demo/research_metrics.json").read_text())
manifest = json.loads(MANIFEST.read_text())
cl = pd.DataFrame(experiment["classification"]).set_index("model")
rt = pd.DataFrame(experiment["retrieval"]).set_index("method")

def model_chart(frame, key, metric, title):
    data = frame[[metric]].mul(100).reset_index().rename(columns={metric:"Score"})
    data["Best"] = data.Score.eq(data.Score.max())
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, size=22).encode(
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0,100]), title=title, axis=alt.Axis(tickCount=5)),
        y=alt.Y(f"{key}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=155)),
        color=alt.condition("datum.Best",alt.value("#087e86"),alt.value("#a8bdcb")),
        tooltip=[alt.Tooltip(f"{key}:N",title="Model"),alt.Tooltip("Score:Q",format=".2f",title=title)])
    labels = bars.mark_text(align="right",dx=-6,fontWeight="bold",fontSize=11).encode(color=alt.value("white"),text=alt.Text("Score:Q",format=".1f"))
    # Retrieval scores are sufficiently large to hold a short label inside each bar.
    return (bars+labels).properties(height=152).configure(background="white").configure_view(stroke=None).configure_axis(gridColor="#e3ebf1",labelColor="#526b7e",titleColor="#526b7e",labelFontSize=11)

def distribution_chart(values, x_title, label_order):
    table = pd.DataFrame(values).rename(columns={"en":"English","bn":"Bengali"}).rename_axis(x_title).reset_index()
    table = table.melt(id_vars=x_title,var_name="Language",value_name="Rows")
    table[x_title] = table[x_title].str.replace("_"," ").str.title()
    return (alt.Chart(table).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{x_title}:N",sort=label_order,title=None),
        y=alt.Y("Rows:Q",title="Rows",stack=None),
        xOffset="Language:N",
        color=alt.Color("Language:N",scale=alt.Scale(domain=["English","Bengali"],range=["#087e86","#91acbc"]),legend=alt.Legend(orient="top",title=None)),
        tooltip=[x_title+":N","Language:N",alt.Tooltip("Rows:Q",format=",")])
        .properties(height=190).configure(background="white").configure_view(stroke=None).configure_axis(gridColor="#e3ebf1",labelColor="#526b7e",titleColor="#526b7e"))

overview, dataset, qa, method = st.tabs(["Research overview","Dataset analysis","Try Q&A","Methodology"])
with overview:
    st.subheader("Experiment results")
    st.caption("Measured on held-out products in Google Colab · 2,613 classification examples · 2,000 retrieval queries")
    with st.container(border=True,key="overview_metrics"):
        a,b,c,d = st.columns(4)
        a.metric("Prepared bilingual rows",f"{experiment['dataset_rows']:,}")
        b.metric("Real product groups",f"{experiment['products']:,}")
        c.metric("mBERT accuracy",f"{cl.loc['Multilingual BERT','accuracy']:.2%}")
        d.metric("E5 Recall@5",f"{rt.loc['Multilingual E5','recall_at_5']:.2%}")
    x,y = st.columns(2,gap="medium")
    with x:
        with st.container(border=True,key="classification_card"):
            st.markdown("#### Question classification")
            st.caption("Macro-F1 · higher is better")
            st.altair_chart(model_chart(cl,"model","macro_f1","Macro-F1 (%)"),width="stretch",theme=None)
            st.caption(f"Best: Multilingual BERT · {cl.loc['Multilingual BERT','macro_f1']:.2%} Macro-F1")
    with y:
        with st.container(border=True,key="retrieval_card"):
            st.markdown("#### Answer retrieval")
            st.caption("Recall@5 · higher is better")
            st.altair_chart(model_chart(rt,"method","recall_at_5","Recall@5 (%)"),width="stretch",theme=None)
            st.caption(f"Best: Multilingual E5 · {rt.loc['Multilingual E5','recall_at_5']:.2%} Recall@5")
    st.markdown("#### Language performance")
    en,bn = st.columns(2)
    en.metric("English-side mBERT Macro-F1",f"{cl.loc['Multilingual BERT','en_macro_f1']:.2%}")
    bn.metric("Bengali mBERT Macro-F1",f"{cl.loc['Multilingual BERT','bn_macro_f1']:.2%}")
    with st.expander("Full model comparison"):
        st.dataframe(cl.mul(100).round(2).rename(columns={"accuracy":"Accuracy (%)","macro_f1":"Macro-F1 (%)","en_macro_f1":"English-side F1 (%)","bn_macro_f1":"Bengali F1 (%)"}),width="stretch")
        st.dataframe(rt.mul(100).round(2).rename(columns={"hit_at_1":"Hit@1 (%)","recall_at_5":"Recall@5 (%)","mrr":"MRR (%)"}),width="stretch")
    st.caption("Classification accuracy is question-type prediction, not QA accuracy. Retrieval uses weak relevance labels; results are from the original full research run.")
    st.link_button("Full experiment report","https://github.com/nazmulh0/ProductSense-AI/blob/main/EXPERIMENT_RESULTS.md")

with dataset:
    st.subheader("Amazon-PQA bilingual dataset")
    st.caption("Real historical product questions and answers; Bengali side generated with NLLB-200. Counts describe the full research file, not the smaller public example collection.")
    a,b,c=st.columns(3)
    a.metric("English-side rows",f"{sum(manifest['split_distribution']['en'].values()):,}")
    b.metric("Bengali rows",f"{sum(manifest['split_distribution']['bn'].values()):,}")
    c.metric("Products",f"{manifest['source_products']:,}")
    with st.container(border=True,key="dataset_card"):
        l,r=st.columns(2)
        with l:
            st.markdown("#### Product categories")
            st.altair_chart(distribution_chart(manifest["category_distribution"],"Category",["Monitors","Smartwatches"]),width="stretch",theme=None)
        with r:
            st.markdown("#### Data split")
            st.altair_chart(distribution_chart(manifest["split_distribution"],"Split",["Train","Validation","Test"]),width="stretch",theme=None)
        st.markdown("#### Translation quality")
        st.write("516 Bengali rows flagged and excluded from model experiments; another 188 candidates flagged in the later audit. Translation is machine-generated, not human-verified.")
    st.link_button("Dataset preparation & audit","https://github.com/nazmulh0/ProductSense-AI/blob/main/DATASET_MANIFEST.md")

@st.cache_resource(show_spinner=False)
def transformer():
    return load_transformer()

def get_api_key():
    if os.environ.get("PRODUCTSENSE_DISABLE_GROQ") == "1":
        return None
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        key=st.secrets.get("GROQ_API_KEY")
        if not key:
            logging.getLogger(__name__).warning("Optional query normalization credential not configured.")
        return key
    except Exception:
        logging.getLogger(__name__).warning("Optional query normalization credential not available.")
        return None

with qa:
    st.subheader("Try a product question")
    st.caption("Educational example using actual historical Amazon-PQA customer answers.")
    path=default_catalog()
    uploaded=st.session_state.get("research_upload")
    try:
        if uploaded is not None:
            uploaded.seek(0)
        frame=read_catalog(uploaded if uploaded is not None else path)
        mode="Uploaded research data" if uploaded is not None else ("Real educational excerpt" if path==CATALOG else "Local research data")
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        st.warning(f"Unable to load dataset: {exc}")
        frame=read_catalog(CATALOG)
        mode="Real educational excerpt"
    st.caption(f"{mode} · {frame.asin.nunique():,} products · {len(frame):,} usable Q&A rows")
    with st.container(border=True,key="qa_card"):
        # Two choices, one input and one action. Product titles are searchable.
        p,l=st.columns([3,1],gap="medium")
        with l:
            language=st.selectbox("Language",["English","বাংলা"])
        lang="bn" if language=="বাংলা" else "en"
        subset=frame[frame.lang.eq(lang)]
        if subset.empty:
            st.info("No rows are available for this language.")
        else:
            products=subset[["asin","item_name"]].drop_duplicates("asin").sort_values("item_name")
            names=dict(zip(products.asin,products.item_name))
            with p:
                asin=st.selectbox("Product",list(names),format_func=lambda key: names[key][:120])
            candidates=subset[subset.asin.eq(asin)]
            example=candidates.question.iloc[0]
            q=st.text_area("Question" if lang=="en" else "প্রশ্ন",value=example,height=100,max_chars=1000,key=f"q_{asin}_{lang}",
                          placeholder="Ask a question about this product")
            if st.button("Find answer",type="primary",width="stretch"):
                if not q.strip():
                    st.warning("Enter a question." if lang=="en" else "একটি প্রশ্ন লিখুন।")
                else:
                    result=resolve_question(frame,transformer(),asin,lang,q,get_api_key(),public_options=mode=="Real educational excerpt")
                    if result["status"] == "price_unavailable":
                        st.info("Reliable price data is not available in this dataset." if lang=="en" else "এই dataset-এ নির্ভরযোগ্য দামের তথ্য পাওয়া যায়নি।")
                    elif result["status"] != "answer":
                        st.warning("No sufficiently relevant answer found." if lang=="en" else "পর্যাপ্ত প্রাসঙ্গিক উত্তর পাওয়া যায়নি।")
                    else:
                        answer=result["answer"]
                        st.markdown("#### Answer" if lang=="en" else "#### উত্তর")
                        st.markdown(f'<div class="ps-answer">{escape(answer["answer"])}</div>',unsafe_allow_html=True)
                        with st.expander("Source details"):
                            st.write(answer["question"])
                            st.caption(f"ASIN: {answer['asin']} · Pair: {answer['pair_id']} · Question cosine score: {answer['score']:.3f}")
                            if result.get("assisted"):
                                st.caption("AI-assisted query matching; answer retrieved from the selected dataset evidence.")
                            if lang=="bn":
                                original=frame[frame.pair_id.eq(answer["pair_id"]) & frame.lang.eq("en")]
                                if not original.empty:
                                    st.write("English source:",original.answer.iloc[0])
                        st.caption("Historical customer response, not a manufacturer guarantee." if lang=="en" else "ঐতিহাসিক গ্রাহকের উত্তর; বাংলা মেশিন অনুবাদ।")
    with st.expander("Use your full prepared research dataset"):
        st.caption("Optional: upload your own bilingual.csv to this session. It is sent to the Streamlit server, not published to GitHub. For data that must stay on your Mac, run the local version instead.")
        st.file_uploader("Prepared bilingual CSV",type=["csv"],accept_multiple_files=False,key="research_upload")
    st.caption("Answers are retrieved from the dataset with trained TF-IDF. Optional AI-assisted query normalization improves difficult queries; the original research benchmark is separate.")

with method:
    st.subheader("Research pipeline")
    st.markdown("**1. Prepare data** — clean Amazon-PQA and split by product identifier to prevent product leakage.\n\n**2. Bilingual augmentation** — translate the English-side pairs with NLLB-200; audit alignment and translation quality.\n\n**3. Train classifiers** — Naive Bayes, Logistic Regression, Linear SVM and fine-tuned multilingual BERT.\n\n**4. Compare retrieval** — TF-IDF cosine, BM25, multilingual E5 and BM25 + E5.\n\n**5. Evaluate** — classification on held-out products and retrieval on held-out questions.")
    st.write("The public Q&A uses a reviewed short real-data excerpt and the actual trained TF-IDF transformer. An optional Groq-assisted step rewrites low-similarity or Banglish questions and can select from the already-public excerpt questions. It does not send private customer records or generate product facts. Price is unavailable because the prepared dataset contains no price field. Research results are unchanged and were not computed using this fallback.")
    st.link_button("Data sources, license & citation","https://github.com/nazmulh0/ProductSense-AI/blob/main/demo/DATA_NOTICE.md")
    st.link_button("Colab training notebook","https://colab.research.google.com/github/nazmulh0/ProductSense-AI/blob/main/notebooks/ProductSense_AI_Colab.ipynb")

st.divider()
st.caption("Nazmul Hossain · Non-commercial academic research · Amazon-PQA (Rozen et al., NAACL 2021)")
st.markdown("[Source code](https://github.com/nazmulh0/ProductSense-AI) · [Dataset notice and full citation](https://github.com/nazmulh0/ProductSense-AI/blob/main/demo/DATA_NOTICE.md)")

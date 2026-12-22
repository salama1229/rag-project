import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation import generate_answer


@st.cache_data
def records():
    return tuple(pd.read_csv(ROOT / "data" / f"{name}_evaluation.csv")
                 for name in ("retrieval", "generation"))


@st.cache_resource
def resources():
    import torch
    from src.retrieval import _load_resources
    torch.set_num_threads(2)
    return _load_resources()


def main():
    st.set_page_config(page_title="Arabic RAG | Question answering", layout="wide")
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Arabic:wght@400;500;600&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&display=swap');
    .block-container {max-width:1080px;padding-top:4.5rem;padding-bottom:3rem}
    .stApp, .stApp p, .stApp label, .stApp button {
        font-family:'IBM Plex Sans','IBM Plex Sans Arabic',system-ui,sans-serif}
    .stApp h1,.stApp h2,.stApp h3,[data-testid="stMetricValue"] {
        font-family:'Bricolage Grotesque','IBM Plex Sans',sans-serif;
        letter-spacing:-.025em;font-weight:700;color:#10243b}
    .stApp h1 {font-size:clamp(2rem,4vw,2.65rem);line-height:1.1;padding:.25rem 0}
    .stApp [data-testid="stCaptionContainer"] p {color:#52667c}
    .stApp [role="tablist"] {border-top:2px solid #10243b;padding-top:.5rem;gap:1.5rem}
    .stApp [role="tab"] p {font-weight:600}
    .stApp [data-testid="stVerticalBlockBorderWrapper"],.stApp [data-testid="stForm"],
    .stApp [data-testid="stVerticalBlock"][style*="border: 1px"] {background:white}
    .stApp [data-testid="stMetric"] {border-left:3px solid #2a78d6;padding-left:1rem}
    .stApp [data-testid="stColumn"]:nth-child(2) > div [data-testid="stColumn"]:nth-child(2)
    [data-testid="stMetric"] {border-color:#eb6834}
    .stApp [data-testid="stText"],.stApp [data-testid="stText"] *,
    .stApp [data-testid="stTextInput"] input,.stApp [data-baseweb="select"] > div,
    [role="option"] {direction:rtl;text-align:right;font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif;
        font-size:1.12rem;line-height:1.85;overflow-wrap:anywhere}
    .stApp [data-testid="stText"] {white-space:pre-wrap;width:100%!important}
    .stApp [data-testid="stElementContainer"]:has([data-testid="stText"]) {width:100%!important}
    .stApp [data-testid="stDownloadButton"] button {background:white;border-color:#c6d1df}
    @media(max-width:640px){.block-container{padding-inline:1rem}
        .stApp [role="tablist"]{gap:.8rem}.stApp [role="tab"] p{font-size:.85rem}}
    </style>""", unsafe_allow_html=True)
    retrieval, samples = records()
    left, right = st.columns([1.35, 1])
    with left:
        st.caption("ARABIC RAG     /     MACHINE LEARNING II")
        st.title("Arabic question answering")
        st.write("Ask a question in Arabic, explore the closest passages and see how the evidence supports an answer.")
    with right, st.container(border=True):
        a, b = st.columns(2)
        a.metric("Hit@5", f"{retrieval['hit@5'].mean():.2%}")
        b.metric("MRR@5", f"{retrieval['rr@5'].mean():.4f}")
        st.caption(f"Retrieval benchmark · {len(retrieval):,} questions")
    ask, results, method, limits = st.tabs(["Search", "Results", "How it works", "Limits"])
    with ask:
        mode = st.radio("Search mode", ["Recorded examples", "Live search"], horizontal=True)
        if mode == "Recorded examples":
            st.caption("Explore 20 saved answers without making an API call.")
            i = st.selectbox("Choose an Arabic question", range(len(samples)), index=5,
                             format_func=lambda j: samples.iloc[j]["query"])
            row = samples.iloc[i]
            with st.container(border=True):
                answer, source = st.columns([1.65, 1])
                with answer:
                    st.markdown("**Recorded answer**")
                    st.text(row.generated_answer)
                with source:
                    st.markdown("**Reference passage**")
                    st.text(row.gold_title)
                ids = row.retrieved_ids.split(",")
                rank = ids.index(row.gold_passage_id)+1 if row.gold_passage_id in ids else "Outside top 5"
                st.caption(f"Reference rank  ·  {rank}     |     Top similarity  ·  {row.top1_similarity:.4f}")
            st.download_button("Download example (JSON)", row.to_json(force_ascii=False), "example.json")
        else:
            enabled = bool(os.getenv("GEMINI_API_KEY", "").strip())
            if not enabled:
                st.info("Search is available. To generate answers, the app owner must configure a Gemini key.")
            with st.form("search"):
                q = st.text_input("Your question in Arabic", placeholder="إيه هي المتاحف اللي موجودة بقلعة صلاح الدين؟", max_chars=600).strip()
                k = st.slider("Number of passages", 1, 10, 5)
                use = st.checkbox("Send the question and passages to Gemini for an answer", disabled=not enabled)
                submit = st.form_submit_button("Search passages", type="primary")
            if submit:
                st.session_state.pop("last", None)
                if not q:
                    st.warning("Enter a question to start searching.")
                else:
                    with st.spinner("Searching… The first search may take longer while the model loads."):
                        try:
                            resources()
                            from src.retrieval import retrieve_passages
                            hits = retrieve_passages(q, top_k=k)
                            st.session_state.last = dict(query=q, passages=hits)
                        except Exception:
                            st.error("Search failed. Check the index files and the model download connection.")
                        if use and enabled and "last" in st.session_state:
                            try:
                                st.session_state.last["answer"] = generate_answer(q, hits)
                            except Exception:
                                st.warning("Gemini could not generate an answer. You can still read the passages below.")
            if "last" in st.session_state:
                item = st.session_state.last
                st.text(item["query"])
                if "answer" in item:
                    st.markdown("**Generated answer**")
                    st.text(item["answer"])
                for n, hit in enumerate(item["passages"], 1):
                    with st.expander(f"{n}  •  {hit['score']:.4f}  •  {hit['passage_id']}", expanded=n == 1):
                        st.text(hit["title"])
                        st.text(hit["text"])
                st.download_button("Download results (JSON)", json.dumps(item, ensure_ascii=False, indent=2),
                                   "results.json", "application/json")
    with results:
        st.subheader("How many passages should you retrieve?")
        chart = pd.DataFrame({label: [retrieval[f"{col}@{k}"].mean() for k in (1,3,5,10)]
                              for label,col in [("Hit","hit"),("MRR","rr")]},
                             index=["K=01","K=03","K=05","K=10"])
        st.bar_chart(chart, stack=False, color=["#2A78D6","#EB6834"])
        st.write("Hit measures how often the reference appears in the results. MRR rewards finding it closer to the top.")
        st.download_button("Download retrieval data (CSV)", (ROOT/"data/retrieval_evaluation.csv").read_bytes(), "retrieval.csv","text/csv")
        st.subheader("Recorded answers by dialect")
        st.caption("BERTScore measures similarity to the reference passage. A high score alone cannot establish factual accuracy.")
        st.dataframe(samples.rename(columns={"query_dialect": "Dialect"}).groupby("Dialect").agg(
            Questions=("query","size"), Hit5=("hit@5","mean"), BERTScore=("bertscore_f1","mean")).rename(columns={"Hit5": "Hit@5"}).round(4))
        st.download_button("Download generation data (CSV)", (ROOT/"data/generation_evaluation.csv").read_bytes(), "generation.csv","text/csv")
    with method:
        st.subheader("From question to answer")
        st.write("**01 · Encode the question**  \nWe remove Arabic diacritics and elongation marks, normalize letter variants and encode the question with multilingual E5.")
        st.write("**02 · Find relevant passages**  \nFAISS ranks passages by cosine similarity. Expand a result to inspect the text and its score.")
        st.write("**03 · Generate an answer**  \nIf you enable Gemini, it receives your question and the retrieved passages with instructions to use only that evidence.")
    with limits:
        st.write("**Check the evidence.** Even a close match may leave out the detail you need. Read the original passage before relying on an answer.")
        st.write("**Protect your privacy.** Leave sensitive information out of queries. Live answers may differ from recorded examples.")
    st.divider()
    st.caption("Ali Omar   ·   Omar Alaa   ·   Amre Khaled")


if __name__ == "__main__":
    main()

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
    st.set_page_config(page_title="البحث العربي | Arabic RAG", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1150px;padding-top:3.8rem}
    .stApp{border-top:5px solid #08766b}
    h1,h2,h3,p,label,input,pre{direction:rtl;text-align:right}
    [data-testid="stMetricValue"]{font-weight:700}
    </style>""", unsafe_allow_html=True)
    retrieval, samples = records()
    left, right = st.columns([1.35, 1])
    with left:
        st.caption("ARABIC RAG     /     MACHINE LEARNING II")
        st.title("اسأل المصادر بالعربي")
        st.write("جرّب سؤالًا بالفصحى أو بلهجتك، واقرأ الفقرات اللي اعتمدت عليها الإجابة.")
    with right, st.container(border=True):
        a, b = st.columns(2)
        a.metric("Hit@5", f"{retrieval['hit@5'].mean():.2%}")
        b.metric("MRR@5", f"{retrieval['rr@5'].mean():.4f}")
        st.caption(f"نتائج مسجلة على {len(retrieval):,} سؤال")
    ask, results, method, limits = st.tabs(["البحث", "النتائج", "طريقة العمل", "الحدود"])
    with ask:
        mode = st.radio("نوع التجربة", ["مثال مسجل", "بحث مباشر"], horizontal=True)
        if mode == "مثال مسجل":
            st.caption("من تجربة سابقة على ٢٠ سؤالًا. لا يتم إرسال طلب جديد.")
            i = st.selectbox("اختر سؤالًا", range(len(samples)), index=5,
                             format_func=lambda j: samples.iloc[j]["query"])
            row = samples.iloc[i]
            with st.container(border=True):
                st.text(row.generated_answer)
                st.text(f"عنوان المرجع الأصلي • {row.gold_title}")
                ids = row.retrieved_ids.split(",")
                rank = ids.index(row.gold_passage_id)+1 if row.gold_passage_id in ids else "خارج أول ٥"
                st.caption(f"ترتيب المرجع • {rank}  |  أعلى تشابه • {row.top1_similarity:.4f}")
            st.download_button("تنزيل المثال", row.to_json(force_ascii=False), "example.json")
        else:
            enabled = bool(os.getenv("GEMINI_API_KEY", "").strip())
            if not enabled:
                st.info("البحث متاح. توليد الإجابات يحتاج مفتاح Gemini في إعدادات الخادم.")
            with st.form("search"):
                q = st.text_input("سؤالك", placeholder="إيه هي المتاحف اللي موجودة بقلعة صلاح الدين؟", max_chars=600).strip()
                k = st.slider("عدد الفقرات", 1, 10, 5)
                use = st.checkbox("إرسال السؤال والفقرات إلى Gemini لتوليد إجابة", disabled=not enabled)
                submit = st.form_submit_button("ابحث", type="primary")
            if submit:
                st.session_state.pop("last", None)
                if not q:
                    st.warning("اكتب سؤالًا أولًا.")
                else:
                    with st.spinner("جارٍ البحث… قد يستغرق تحميل النموذج أول مرة بعض الوقت."):
                        try:
                            resources()
                            from src.retrieval import retrieve_passages
                            hits = retrieve_passages(q, top_k=k)
                            st.session_state.last = dict(query=q, passages=hits)
                        except Exception:
                            st.error("تعذّر تحميل النموذج أو البحث. تحقق من ملفات الفهرس واتصال الخادم.")
                        if use and enabled and "last" in st.session_state:
                            try:
                                st.session_state.last["answer"] = generate_answer(q, hits)
                            except Exception:
                                st.warning("تعذّر توليد الإجابة. يمكنك مراجعة المصادر أدناه.")
            if "last" in st.session_state:
                item = st.session_state.last
                st.text(item["query"])
                if "answer" in item:
                    st.text(item["answer"])
                for n, hit in enumerate(item["passages"], 1):
                    with st.expander(f"{n}  •  {hit['score']:.4f}  •  {hit['passage_id']}", expanded=n == 1):
                        st.text(hit["title"])
                        st.text(hit["text"])
                st.download_button("تنزيل النتائج", json.dumps(item, ensure_ascii=False, indent=2),
                                   "results.json", "application/json")
    with results:
        st.subheader("كيف يتغيّر الاسترجاع مع عدد الفقرات؟")
        chart = pd.DataFrame({label: [retrieval[f"{col}@{k}"].mean() for k in (1,3,5,10)]
                              for label,col in [("Hit","hit"),("MRR","rr")]},
                             index=["K=01","K=03","K=05","K=10"])
        st.bar_chart(chart, stack=False, color=["#08766b","#5274ab"])
        st.write("يقيس Hit وجود المرجع بين النتائج، ويعطي MRR وزنًا أكبر لظهوره مبكرًا.")
        st.download_button("تنزيل تقييم الاسترجاع", (ROOT/"data/retrieval_evaluation.csv").read_bytes(), "retrieval.csv","text/csv")
        st.subheader("عيّنة التوليد المسجلة")
        st.caption("تقارن درجات التشابه الإجابات بنص الفقرة المرجعية. لا تقيس صحة الإجابات مباشرة.")
        st.dataframe(samples.groupby("query_dialect").agg(
            Questions=("query","size"), Hit5=("hit@5","mean"), BERTScore=("bertscore_f1","mean")).round(4))
        st.download_button("تنزيل تقييم التوليد", (ROOT/"data/generation_evaluation.csv").read_bytes(), "generation.csv","text/csv")
    with method:
        st.subheader("من السؤال إلى الفقرة")
        st.write("١. نزيل التشكيل والتطويل ونوحّد أشكال بعض الحروف قبل ترميز السؤال بنموذج multilingual-E5-small.")
        st.write("٢. يرتّب FAISS الفقرات حسب تشابه متجهاتها مع السؤال. افتح أي نتيجة لقراءة النص ودرجته.")
        st.write("٣. عند اختيار التوليد، يتلقى Gemini السؤال والفقرات وتعليمات بالإجابة منها فقط.")
    with limits:
        st.write("درجة التشابه لا تضمن صحة المعلومة. قد يغيب المرجع أو تكون الفقرة ناقصة. راجع النص قبل الاعتماد على الإجابة.")
        st.write("قد تختلف النتيجة المباشرة عن المثال المسجل. لا تدخل بيانات حساسة.")
    st.divider()
    st.caption("Ali Omar   ·   Omar Alaa   ·   Amre Khaled")


if __name__ == "__main__":
    main()

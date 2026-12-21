import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generation import rag_answer

from src.generation import rag_answer

# Page configuration
st.set_page_config(
    page_title="مساعد الأسئلة والأجوبة العربي (RAG)",
    page_icon="🤖",
    layout="wide",
)

# Clean Dark + RTL styling
st.markdown(
    """
    <style>
        .stApp {
            direction: rtl;
            text-align: right;
        }
        h1, h2, h3, p, label, div[data-testid="stMarkdownContainer"] {
            direction: rtl;
            text-align: right;
        }
        .answer-box {
            background-color: #111827;
            border-right: 4px solid #00E5FF;
            border-radius: 10px;
            padding: 18px 20px;
            margin: 12px 0 20px 0;
            color: #F9FAFB;
            line-height: 1.8;
            font-size: 1.05rem;
        }
        .source-card {
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
            color: #E2E8F0;
        }
        .score-badge {
            display: inline-block;
            background-color: rgba(0, 229, 255, 0.12);
            color: #00E5FF;
            border: 1px solid rgba(0, 229, 255, 0.35);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-left: 8px;
        }
        .meta-id {
            color: #94A3B8;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar settings & dialect examples
with st.sidebar:
    st.header("⚙️ الإعدادات")
    top_k = st.slider(
        "عدد الفقرات المسترجعة (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )

    st.divider()
    st.header("💬 أمثلة جاهزة بلهجات مختلفة")

    examples = [
        ("فصحى", "ما هي أنواع الخلايا الشمسية التجارية المذكورة في النص؟"),
        ("مصري", "إيه هي المتاحف اللي موجودة بقلعة صلاح الدين؟"),
        ("شامي", "شو الشروط والأحكام يلي لازم أوافق عليها لاستعمال بوابة الوزارة؟"),
        ("خليجي", "شلون أثر الهجوم المسلح على شاطئ بوندي في أستراليا؟"),
        ("عراقي/مغربي", "وقتاش دخل أرسلان البساسيري بغداد؟"),
        ("سوداني/مغربي", "شنو هي المدن اللي كتشكل العاصمة المثلثة في السودان؟"),
    ]

    for dialect, ex_q in examples:
        if st.button(f"{dialect}: {ex_q}", use_container_width=True):
            st.session_state["query_input"] = ex_q

# Main header
st.title("🤖 مساعد الأسئلة والأجوبة العربي (RAG)")
st.caption("مبني باستخدام Multilingual-E5-Small + FAISS + Gemini — يجاوب من المصادر المسترجعة فقط.")

# Query input
query = st.text_input(
    "اكتب سؤالك باللغة العربية أو بأي لهجة:",
    key="query_input",
    placeholder="مثال: ما هي عاصمة مصر؟",
)

run_btn = st.button("بحث وتوليد الإجابة", type="primary")

if run_btn:
    if not query or not query.strip():
        st.warning("من فضلك اكتب سؤالاً الأول.")
    else:
        with st.spinner("جاري استرجاع المصادر وتوليد الإجابة..."):
            try:
                answer, passages = rag_answer(query.strip(), top_k=top_k)

                st.subheader("📝 الإجابة النهائية")
                st.markdown(
                    f'<div class="answer-box">{answer}</div>',
                    unsafe_allow_html=True,
                )

                st.subheader(f"📚 المصادر المسترجعة ({len(passages)})")
                for i, p in enumerate(passages, 1):
                    title = p.get("title") or "بدون عنوان"
                    pid = p.get("passage_id", "")
                    score = p.get("score", 0.0)
                    text = p.get("text", "")

                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div style="margin-bottom: 8px;">
                                <span class="score-badge">التشابه: {score:.4f}</span>
                                <strong>{i}. {title}</strong>
                                <span class="meta-id">({pid})</span>
                            </div>
                            <div style="line-height: 1.7;">{text}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                st.error(f"حصل خطأ أثناء التشغيل: {e}")

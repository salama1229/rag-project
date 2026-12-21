```mermaid    
    flowchart TD
        %% Offline Phase
        subgraph Offline["Offline Indexing Pipeline (Task 1)"]
            A[("HeshamHaroon/ArabicRAGB")] --> B["Wiki Markup Cleaning<br/>& Arabic Normalization"]
            B --> C["multilingual-e5-small<br/>(passage: prefix + L2 Norm)"]
            C --> D[("data/passages.csv<br/>(3,516 passages)")]
            C --> E[("data/passage_embeddings.npy<br/>(3516 x 384)")]
            E --> F[("data/faiss_index.bin<br/>(IndexFlatIP)")]
            A -. "unified_test.jsonl<br/>(2,633 queries)" .-> G["Retrieval Evaluation<br/>Recall@K & MRR@K"]
            F -.-> G
            G --> H[("data/retrieval_evaluation.csv")]
        end

        %% Online Phase
        subgraph Online["Online RAG Pipeline (Tasks 1, 2, 3)"]
            U["User Query<br/>(Arabic / Dialects)"] --> UI["Streamlit UI<br/>(src/app.py - Task 3)"]
            UI --> QN["Arabic Normalization<br/>+ (query: prefix)"]
            QN --> QE["multilingual-e5-small<br/>Query Embedding"]
            QE --> VS["FAISS Cosine Search<br/>retrieve_passages(query, top_k)"]
            F --> VS
            D --> VS
            VS --> P["Top-K Passages<br/>(passage_id, title, text, score)"]
            P --> PR["Arabic System Prompt Builder<br/>(Strict Grounding)"]
            U --> PR
            PR --> LLM["Gemini LLM<br/>(gemini-3.5-flash-lite)"]
            LLM --> ANS["Final Answer + Cited Sources<br/>(Fallback: لا توجد معلومة كافية)"]
            ANS --> UI
        end
```        
# Arabic RAG architecture

[Streamlit](src/app.py) loads the evaluation CSVs at startup. Recorded examples and benchmark charts work independently of the live model.

```mermaid
flowchart TD
    A[Streamlit] --> B[Recorded examples and results]
    C[Evaluation CSVs] --> B
    A --> D[Live Arabic question]
    D --> E[Normalize Arabic and encode with E5]
    E --> F[Rank passages by cosine similarity]
    G[FAISS index and passage table] --> F
    F --> H[Show ranked passages and scores]
    F --> I{Generation selected and key available?}
    I -->|Yes| J[Send question and passages to Gemini]
    J --> K[Display Arabic answer when available]
    I -->|No| L[Passages only]
```

## Offline indexing

[Download](src/download_data.py) the ArabicRAGB data and [build](src/build_index.py) the index. The bundled corpus contains 3,516 passages. E5 encodes each passage with a `passage:` prefix into a normalized 384-dimensional vector. FAISS stores these vectors in an inner-product index. Keep the passage rows, embeddings and index from the same build.

## Online retrieval

[Retrieval](src/retrieval.py) normalizes Arabic, adds the `query:` prefix and encodes the question. Inner products between normalized vectors give cosine similarity. If the index file is absent, the retriever can rank the saved embeddings with NumPy. The interface returns 1–10 passages with titles, IDs, text and scores.

## Optional generation

[Generation](src/generation.py) asks Gemini to answer from the retrieved text and acknowledge insufficient evidence. If the request fails, the user can still inspect and export the passages. The [deployment guide](docs/DEPLOYMENT.md) explains how to enable generation.

## Evaluation

[Retrieval metrics](data/retrieval_evaluation.csv) cover 2,633 questions at K = 1, 3, 5 and 10. The [generation sample](data/generation_evaluation.csv) contains 20 examples. See the [results](README.md#results) for interpretation.

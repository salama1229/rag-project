import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_OUT_DIR = BASE_DIR / "data"

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_PASSAGES_PATH = DATA_OUT_DIR / "passages.csv"
DEFAULT_EMBEDDINGS_PATH = DATA_OUT_DIR / "passage_embeddings.npy"
DEFAULT_FAISS_PATH = DATA_OUT_DIR / "faiss_index.bin"

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
TATWEEL = re.compile(r"\u0640")

_MODEL = None
_PASSAGES_DF = None
_INDEX = None
_EMBEDDINGS = None


def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = ARABIC_DIACRITICS.sub("", text)
    text = TATWEEL.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _load_resources(
    passages_path: Path = DEFAULT_PASSAGES_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    faiss_path: Path = DEFAULT_FAISS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
):
    global _MODEL, _PASSAGES_DF, _INDEX, _EMBEDDINGS

    if _PASSAGES_DF is None:
        if not Path(passages_path).exists():
            raise FileNotFoundError(f"Missing {passages_path}. Run `python src/build_index.py` first.")
        _PASSAGES_DF = pd.read_csv(passages_path, dtype={"passage_id": str})
        _PASSAGES_DF["title"] = _PASSAGES_DF["title"].fillna("").astype(str)
        _PASSAGES_DF["text"] = _PASSAGES_DF["text"].fillna("").astype(str)

    if _INDEX is None and _EMBEDDINGS is None:
        if Path(faiss_path).exists():
            _INDEX = faiss.read_index(str(faiss_path))
        elif Path(embeddings_path).exists():
            emb = np.load(embeddings_path).astype(np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            _EMBEDDINGS = emb / norms
        else:
            raise FileNotFoundError("Missing both faiss_index.bin and passage_embeddings.npy.")

    if _MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = SentenceTransformer(model_name, device=device)

    return _MODEL, _PASSAGES_DF, _INDEX, _EMBEDDINGS


def retrieve_passages(
    query: str,
    top_k: int = 5,
    passages_path: Path = DEFAULT_PASSAGES_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    faiss_path: Path = DEFAULT_FAISS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[dict]:
    """
    Input:
        query: User question (Arabic string)
        top_k: Number of passages to retrieve

    Output:
        List of dicts: [{"passage_id", "title", "text", "score"}, ...]
    """
    if not query or not str(query).strip():
        return []

    model, df, index, embeddings = _load_resources(
        passages_path, embeddings_path, faiss_path, model_name
    )

    clean_q = normalize_arabic(str(query).strip())
    query_vec = model.encode(
        [f"query: {clean_q}"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    top_k = max(1, min(int(top_k), len(df)))

    if index is not None:
        scores_arr, indices_arr = index.search(query_vec, top_k)
        scores = scores_arr[0]
        top_indices = indices_arr[0]
    else:
        all_scores = embeddings @ query_vec[0]
        top_indices = np.argpartition(all_scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(all_scores[top_indices])[::-1]]
        scores = all_scores[top_indices]

    return [
        {
            "passage_id": str(df.iloc[idx]["passage_id"]),
            "title": str(df.iloc[idx]["title"]),
            "text": str(df.iloc[idx]["text"]),
            "score": float(round(float(score), 4)),
        }
        for idx, score in zip(top_indices, scores)
    ]


# Alias for compatibility with the project overview naming
retrieve = retrieve_passages


if __name__ == "__main__":
    sample_q = "ما هي عاصمة مصر؟"
    results = retrieve_passages(sample_q, top_k=5)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['score']}] ({r['passage_id']}) {r['title']}: {r['text'][:120]}...")

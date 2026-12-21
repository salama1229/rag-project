import html
import json
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("./ArabicRAGB")
OUT_DIR = Path("./data")
MODEL_NAME = "intfloat/multilingual-e5-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
K_LIST = [1, 3, 5, 10]

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
TATWEEL = re.compile(r"\u0640")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def clean_wiki_text(text: str) -> str:
    """Clean Wiki markup and HTML noise while keeping readable Arabic text."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(
        r"\[\[(?:File|Image|Category|ملف|صورة|تصنيف):[^\]]+\]\]",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"={2,}", " ", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"[\t\r\n]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def normalize_arabic(text: str) -> str:
    """Normalize Arabic characters and remove extra diacritics/tatweel for embeddings."""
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


def normalize_relevant_ids(val) -> set[str]:
    if isinstance(val, list):
        return {str(x) for x in val}
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            try:
                parsed = json.loads(val.replace("'", '"'))
                if isinstance(parsed, list):
                    return {str(x) for x in parsed}
            except Exception:
                pass
        return {val} if val else set()
    return {str(val)} if pd.notna(val) else set()


def load_corpus(data_dir: Path) -> pd.DataFrame:
    corpus_dir = data_dir / "corpus"
    corpus_files = sorted(corpus_dir.glob("*.jsonl")) if corpus_dir.exists() else []
    if corpus_files:
        rows = []
        for f in corpus_files:
            rows.extend(load_jsonl(f))
        return pd.DataFrame(rows)
    return pd.DataFrame(load_jsonl(data_dir / "unified_dataset.jsonl"))


def build_passages(corpus_df: pd.DataFrame) -> pd.DataFrame:
    id_col = pick_col(corpus_df, ["passage_id", "doc_id", "id", "_id"])
    title_col = pick_col(corpus_df, ["passage_title", "title", "doc_title", "article_title"])
    text_col = pick_col(corpus_df, ["passage_text", "text", "passage", "content", "context", "body"])


    if id_col is None or text_col is None:
        raise ValueError(f"Could not detect required columns in corpus: {list(corpus_df.columns)}")

    df = pd.DataFrame(
        {
            "passage_id": corpus_df[id_col].astype(str),
            "title": (
                corpus_df[title_col].fillna("").astype(str).apply(clean_wiki_text)
                if title_col
                else ""
            ),
            "text": corpus_df[text_col].fillna("").astype(str).apply(clean_wiki_text),
        }
    )

    df = df[df["text"].str.len() > 20]
    df = df.drop_duplicates(subset=["passage_id"]).reset_index(drop=True)

    out_path = OUT_DIR / "passages.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} -> {df.shape}")
    return df


def compute_embeddings_and_faiss(
    passages_df: pd.DataFrame, model: SentenceTransformer
) -> tuple[np.ndarray, faiss.IndexFlatIP]:
    inputs = [
        f"passage: {normalize_arabic(t)}. {normalize_arabic(txt)}"
        if t
        else f"passage: {normalize_arabic(txt)}"
        for t, txt in zip(passages_df["title"], passages_df["text"])
    ]
    print(f"Encoding {len(inputs)} passages on {DEVICE} (batch_size={BATCH_SIZE})...")
    emb = model.encode(
        inputs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    emb_path = OUT_DIR / "passage_embeddings.npy"
    np.save(emb_path, emb)
    print(f"Saved {emb_path} -> {emb.shape}")

    # Cosine similarity = Inner Product on L2-normalized vectors
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    index_path = OUT_DIR / "faiss_index.bin"
    faiss.write_index(index, str(index_path))
    print(f"Saved {index_path} -> {index.ntotal} vectors")

    return emb, index


def evaluate_retrieval(
    test_df: pd.DataFrame,
    passages_df: pd.DataFrame,
    index: faiss.IndexFlatIP,
    model: SentenceTransformer,
) -> dict:
    q_col = pick_col(test_df, ["query", "question", "query_text"])
    rel_col = pick_col(
        test_df,
        [
            "passage_id",
            "relevant_passage_ids",
            "positive_passage_ids",
            "doc_id",
            "gold_passage_id",
            "relevant_ids",
        ],
    )
    if q_col is None or rel_col is None:
        raise ValueError(f"Could not detect required columns in test set: {list(test_df.columns)}")

    queries = test_df[q_col].fillna("").astype(str).tolist()
    rel_ids_list = [normalize_relevant_ids(v) for v in test_df[rel_col].tolist()]

    query_embeddings = model.encode(
        [f"query: {normalize_arabic(q)}" for q in queries],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    all_ids = passages_df["passage_id"].astype(str).to_numpy()
    max_k = max(K_LIST)
    metrics = {f"Recall@{k}": [] for k in K_LIST}
    metrics.update({f"MRR@{k}": [] for k in K_LIST})
    records = []

    _, top_indices_matrix = index.search(query_embeddings, max_k)

    for idx in range(len(queries)):
        rel_set = rel_ids_list[idx]
        if not rel_set:
            continue

        retrieved_ids = all_ids[top_indices_matrix[idx]].tolist()
        first_rank = next((r for r, pid in enumerate(retrieved_ids, 1) if pid in rel_set), None)

        row = {
            "query": queries[idx],
            "relevant_ids": ",".join(sorted(rel_set)),
            "top_5_retrieved_ids": ",".join(retrieved_ids[:5]),
            "first_relevant_rank": first_rank if first_rank is not None else -1,
        }

        for k in K_LIST:
            hit = 1.0 if any(pid in rel_set for pid in retrieved_ids[:k]) else 0.0
            mrr = (1.0 / first_rank) if (first_rank is not None and first_rank <= k) else 0.0
            metrics[f"Recall@{k}"].append(hit)
            metrics[f"MRR@{k}"].append(mrr)
            row[f"hit@{k}"] = int(hit)
            row[f"rr@{k}"] = round(mrr, 4)

        records.append(row)

    eval_path = OUT_DIR / "retrieval_evaluation.csv"
    pd.DataFrame(records).to_csv(eval_path, index=False, encoding="utf-8-sig")
    print(f"Saved {eval_path} -> {len(records)} evaluated queries")

    summary = {name: round(float(np.mean(vals)), 4) for name, vals in metrics.items()}
    print("\n=== Test Set Retrieval Evaluation (No Data Leakage) ===")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")
    return summary


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError("ArabicRAGB folder not found. Run `python src/download_data.py` first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    corpus_df = load_corpus(DATA_DIR)
    test_df = pd.DataFrame(load_jsonl(DATA_DIR / "unified_test.jsonl"))

    print("Corpus columns:", list(corpus_df.columns), "| rows:", len(corpus_df))
    print("Test columns:", list(test_df.columns), "| rows:", len(test_df))

    passages_df = build_passages(corpus_df)
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    _, index = compute_embeddings_and_faiss(passages_df, model)
    evaluate_retrieval(test_df, passages_df, index, model)


if __name__ == "__main__":
    main()

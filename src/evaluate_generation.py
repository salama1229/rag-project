import time
from pathlib import Path

import numpy as np
import pandas as pd
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from tqdm import tqdm

from src.generation import load_test_df, rag_answer

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data"
OUT_PATH = OUT_DIR / "generation_evaluation.csv"

SAMPLE_SIZE = 20   # غيّرها لـ 50 لو عايز نفس رقم المراجعة البشرية
TOP_K = 5
RANDOM_STATE = 42


def compute_rouge_l(prediction: str, reference: str, scorer) -> float:
    if not prediction or not reference:
        return 0.0
    scores = scorer.score(reference, prediction)
    return float(scores["rougeL"].fmeasure)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = load_test_df()
    n = min(SAMPLE_SIZE, len(test_df))
    sample_df = test_df.sample(n=n, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"Evaluating {n} questions from test set (top_k={TOP_K})...")

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    records = []
    predictions = []
    references = []

    for i, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Generating answers"):
        query = str(row["query"])
        gold_pid = str(row["passage_id"])
        reference_text = str(row.get("passage_text", ""))
        dialect = str(row.get("query_dialect", "unknown"))
        complexity = str(row.get("query_complexity", "unknown"))

        try:
            answer, passages = rag_answer(query, top_k=TOP_K)
            retrieved_ids = [str(p["passage_id"]) for p in passages]
            hit_at_k = int(gold_pid in retrieved_ids)
            top1_score = float(passages[0]["score"]) if passages else 0.0
        except Exception as e:
            print(f"\nError on question {i + 1}: {e}")
            answer = f"ERROR: {e}"
            retrieved_ids = []
            hit_at_k = 0
            top1_score = 0.0

        rouge_l = compute_rouge_l(answer, reference_text, scorer)
        insufficient = int("لا توجد معلومة كافية" in answer)

        predictions.append(answer if not answer.startswith("ERROR:") else "")
        references.append(reference_text)

        records.append(
            {
                "id": row.get("id", i + 1),
                "query": query,
                "query_dialect": dialect,
                "query_complexity": complexity,
                "gold_passage_id": gold_pid,
                "gold_title": row.get("passage_title", ""),
                "retrieved_ids": ",".join(retrieved_ids),
                f"hit@{TOP_K}": hit_at_k,
                "top1_similarity": round(top1_score, 4),
                "generated_answer": answer,
                "is_insufficient_answer": insufficient,
                "rougeL_f1": round(rouge_l, 4),
                "human_score_1_to_5": "",   # للمراجعة البشرية
                "error_notes": "",          # للـ Error Analysis
            }
        )

        # تهدئة بسيطة لتجنب Rate Limit على Gemini API
        time.sleep(1.5)

    # حساب BERTScore للعربي مرة واحدة على كل الإجابات
    print("\nComputing BERTScore (Arabic)...")
    try:
        _, _, f1 = bert_score(
            predictions,
            references,
            lang="ar",
            verbose=False,
        )
        bert_f1_list = [round(float(x), 4) for x in f1.tolist()]
    except Exception as e:
        print(f"BERTScore skipped due to error: {e}")
        bert_f1_list = [None] * len(records)

    for rec, b_f1 in zip(records, bert_f1_list):
        rec["bertscore_f1"] = b_f1

    results_df = pd.DataFrame(records)
    results_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT_PATH} ({len(results_df)} rows)")

    # ملخص النتائج العام
    print("\n=== Generation Evaluation Summary ===")
    print(f"Sample Recall@{TOP_K}: {results_df[f'hit@{TOP_K}'].mean():.4f}")
    print(f"Mean ROUGE-L F1:   {results_df['rougeL_f1'].mean():.4f}")
    if results_df["bertscore_f1"].notna().any():
        print(f"Mean BERTScore F1: {results_df['bertscore_f1'].dropna().mean():.4f}")
    print(f"\"لا توجد معلومة كافية\" rate: {results_df['is_insufficient_answer'].mean():.2%}")

    # ملخص حسب اللهجة (عشان Error Analysis)
    print("\n=== Breakdown by Dialect ===")
    by_dialect = results_df.groupby("query_dialect")[
        [f"hit@{TOP_K}", "rougeL_f1", "is_insufficient_answer"]
    ].mean()
    print(by_dialect.round(4))


if __name__ == "__main__":
    main()

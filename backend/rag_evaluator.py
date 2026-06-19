"""
rag_evaluator.py — Evaluate RAG model outputs using RAGAS-style metrics.

Required columns in Excel:
- manual_name
- question
- correct_answer
- predicted_answer

Outputs:
- RAG_Evaluation_Results.xlsx  → per-question metrics
- RAG_Evaluation_Summary.json → global averages
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import json
import argparse


def normalize_text(s: str) -> str:
    """Clean text for fair comparison."""
    if not isinstance(s, str):
        return ""
    return " ".join(s.lower().strip().split())


def exact_match(pred: str, gold: str) -> int:
    """Binary 1/0 if exact normalized match."""
    return int(normalize_text(pred) == normalize_text(gold))


def f1_score(pred: str, gold: str) -> float:
    """Token-level F1 overlap."""
    p_tokens = normalize_text(pred).split()
    g_tokens = normalize_text(gold).split()
    if not p_tokens or not g_tokens:
        return 0.0
    common = len(set(p_tokens) & set(g_tokens))
    precision = common / len(p_tokens)
    recall = common / len(g_tokens)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def evaluate_rag(file_path: str):
    """Compute RAG evaluation metrics and save to disk."""
    print(f"\n📘 Loading dataset: {file_path}")
    df = pd.read_excel(file_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    required = ["manual_name", "question", "correct_answer", "predicted_answer"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print("✅ Data loaded successfully!")
    print(f"Total samples: {len(df)}\n")

    # Initialize model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Compute embeddings
    print("⚙️ Computing semantic embeddings...")
    gold_emb = model.encode(df["correct_answer"].astype(str).tolist(), show_progress_bar=True)
    pred_emb = model.encode(df["predicted_answer"].astype(str).tolist(), show_progress_bar=True)

    # Compute metrics row-by-row
    print("\n📊 Evaluating RAG responses...")
    results = []
    for i, row in tqdm(df.iterrows(), total=len(df)):
        gold, pred = str(row["correct_answer"]), str(row["predicted_answer"])
        em = exact_match(pred, gold)
        f1 = f1_score(pred, gold)
        cos_sim = float(cosine_similarity(pred_emb[i].reshape(1, -1), gold_emb[i].reshape(1, -1))[0, 0])
        results.append({
            "manual_name": row["manual_name"],
            "question": row["question"],
            "correct_answer": gold,
            "predicted_answer": pred,
            "exact_match": em,
            "f1_score": f1,
            "cosine_similarity": cos_sim
        })

    results_df = pd.DataFrame(results)

    # Aggregate results
    summary = {
        "total_questions": len(results_df),
        "avg_exact_match": float(np.mean(results_df["exact_match"])),
        "avg_f1_score": float(np.mean(results_df["f1_score"])),
        "avg_cosine_similarity": float(np.mean(results_df["cosine_similarity"]))
    }

    # Save outputs
    output_excel = "output.xlsx"
    output_json = "RAG_Evaluation_Summary.json"

    results_df.to_excel(output_excel, index=False)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Evaluation complete!")
    print(f"📁 Results saved to: {output_excel}")
    print(f"📄 Summary saved to: {output_json}")
    print("\n📈 Summary Metrics:")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG outputs using RAGAS-style metrics.")
    parser.add_argument("--file", "-f", required=True, help="Path to the evaluation Excel file.")
    args = parser.parse_args()
    evaluate_rag(args.file)

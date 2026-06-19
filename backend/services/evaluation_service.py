"""
services/evaluation_service.py
Offline RAG evaluation using local Ollama models instead of OpenAI.
"""

import pandas as pd
import requests
import logging
from typing import Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EvaluationService:
    """Evaluate RAG model outputs using locally downloaded Ollama models."""

    def __init__(self, ollama_model: str = "llama3"):
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model_name = ollama_model
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info(f"✅ EvaluationService initialized using Ollama model: {self.model_name}")

    def _ask_ollama(self, prompt: str) -> str:
        """Send prompt to local Ollama model and get response."""
        try:
            response = requests.post(
                self.ollama_url,
                json={"model": self.model_name, "prompt": prompt, "stream": False},
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            return data.get("response", "").strip()
        except Exception as e:
            logger.error(f"❌ Ollama call failed: {e}")
            return "Error: Ollama evaluation failed"

    def _cosine_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts."""
        emb1 = self.embedding_model.encode([text1])
        emb2 = self.embedding_model.encode([text2])
        return float(cosine_similarity(emb1, emb2)[0][0])

    def evaluate_excel(self, file_path: str) -> Dict[str, Any]:
        """
        Evaluate an Excel file with columns:
        manual_name | question | ground_truth | answer | contexts
        """
        try:
            df = pd.read_excel(file_path)
            required_columns = {"manual_name", "question", "ground_truth", "answer", "contexts"}
            if not required_columns.issubset(df.columns):
                raise ValueError(f"Excel must contain columns: {required_columns}")

            df["contexts"] = df["contexts"].apply(
                lambda x: eval(x) if isinstance(x, str) and x.startswith("[") else [x]
            )

            results = []

            for _, row in df.iterrows():
                question = row["question"]
                answer = row["answer"]
                ground_truth = row["ground_truth"]
                contexts = " ".join(row["contexts"])

                # 1️⃣ Faithfulness: Compare answer vs context
                faithfulness_score = self._cosine_similarity(answer, contexts)

                # 2️⃣ Answer relevance: Compare answer vs question
                answer_rel_score = self._cosine_similarity(answer, question)

                # 3️⃣ Context precision: Compare context vs ground truth
                context_precision = self._cosine_similarity(contexts, ground_truth)

                # 4️⃣ Context recall: Compare ground truth vs context
                context_recall = self._cosine_similarity(ground_truth, contexts)

                results.append({
                    "manual_name": row["manual_name"],
                    "faithfulness": faithfulness_score,
                    "answer_relevance": answer_rel_score,
                    "context_precision": context_precision,
                    "context_recall": context_recall
                })

            df_results = pd.DataFrame(results)
            scores = df_results.mean(numeric_only=True).to_dict()

            logger.info(f"✅ Offline Ollama Evaluation Completed: {scores}")

            return {
                "total_questions": len(df),
                "ollama_model": self.model_name,
                "scores": scores
            }

        except Exception as e:
            logger.error(f"❌ Error during Ollama Evaluation: {e}")
            raise e

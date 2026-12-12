"""RAG evaluation module powered by Ragas (Faithfulness, Answer Relevance, Context Precision, Context Recall)."""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
from datasets import Dataset
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import DEFAULT_LLM_MODEL, EMBEDDING_MODEL_NAME, GROQ_API_KEY
from utils.logger import get_logger

logger = get_logger(__name__)

# Built-in college FAQ benchmark cases with ground-truth reference answers
DEFAULT_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "question": "What is the minimum attendance required to sit for semester examinations?",
        "ground_truth": "Students must maintain at least 75% attendance in each course to be eligible for end-semester examinations. Medical condonation up to 10% may be granted by the Dean with valid hospital documentation.",
    },
    {
        "question": "How can I apply for the Merit Scholarship and what is the CGPA cutoff?",
        "ground_truth": "Students with a CGPA of 8.5 or above and no active backlogs can apply for the Merit Scholarship through the Student Portal before September 30 each academic year, receiving up to a 50% tuition fee waiver.",
    },
    {
        "question": "What are the Central Library operating hours during exam week?",
        "ground_truth": "The Central Library is open from 8:00 AM to 8:00 PM Monday through Saturday on regular days, and extends to 11:30 PM during midterm and final examination weeks.",
    },
    {
        "question": "What is the hostel curfew time for undergraduate students?",
        "ground_truth": "Undergraduate hostel residents must return to campus hostels by 10:00 PM on weekdays and 10:30 PM on weekends unless an approved late-entry pass is submitted.",
    },
    {
        "question": "How many credits are awarded for a summer industry internship?",
        "ground_truth": "An approved 6-to-8-week summer industry internship carries 4 academic credits in the final year upon submitting the completion certificate and project viva report.",
    },
]


@dataclass
class RagasEvaluationSummary:
    """Aggregated Ragas metric scores and per-question breakdown."""

    faithfulness: float
    answer_relevancy: float
    context_precision: Optional[float]
    context_recall: Optional[float]
    per_sample_df: pd.DataFrame
    mode: str  # "ragas" or "offline_heuristic"


class RagasEvaluator:
    """Evaluates RAG outputs using Ragas with Groq LLM & SentenceTransformer embeddings."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_LLM_MODEL,
        embedding_model: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.api_key = (api_key or GROQ_API_KEY).strip()
        self.model_name = model_name
        self.embedding_model = embedding_model

    def evaluate_samples(
        self,
        samples: List[Dict[str, Any]],
        include_reference_metrics: bool = True,
    ) -> RagasEvaluationSummary:
        """Run Ragas evaluation on a list of samples.

        Each sample dict must contain:
            - question: str
            - answer: str
            - contexts: List[str]
            - ground_truth: Optional[str] (required when include_reference_metrics=True)
        """
        if not samples:
            raise ValueError("No evaluation samples provided.")

        has_ground_truth = include_reference_metrics and all(
            bool(s.get("ground_truth")) for s in samples
        )

        if not self.api_key:
            logger.warning("GROQ_API_KEY not provided; falling back to offline heuristic scoring.")
            return self._offline_heuristic_eval(samples, has_ground_truth)

        try:
            from ragas import evaluate
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper

            try:
                from ragas.metrics import (
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    faithfulness,
                )
            except ImportError:
                # Ragas 0.4.x exports legacy single-turn metrics under private submodules
                from ragas.metrics._answer_relevance import answer_relevancy
                from ragas.metrics._context_precision import context_precision
                from ragas.metrics._context_recall import context_recall
                from ragas.metrics._faithfulness import faithfulness

            eval_llm = LangchainLLMWrapper(
                ChatGroq(
                    api_key=self.api_key,
                    model=self.model_name,
                    temperature=0.0,
                )
            )
            eval_embeddings = LangchainEmbeddingsWrapper(
                HuggingFaceEmbeddings(model_name=self.embedding_model)
            )

            dataset_dict: Dict[str, List[Any]] = {
                "user_input": [s["question"] for s in samples],
                "response": [s["answer"] for s in samples],
                "retrieved_contexts": [s["contexts"] for s in samples],
            }
            metrics = [faithfulness, answer_relevancy]

            if has_ground_truth:
                dataset_dict["reference"] = [s["ground_truth"] for s in samples]
                metrics.extend([context_precision, context_recall])

            hf_dataset = Dataset.from_dict(dataset_dict)
            result = evaluate(
                dataset=hf_dataset,
                metrics=metrics,
                llm=eval_llm,
                embeddings=eval_embeddings,
                raise_exceptions=False,
            )
            df = result.to_pandas()

            def _mean_col(col_names: List[str]) -> Optional[float]:
                for name in col_names:
                    if name in df.columns:
                        vals = pd.to_numeric(df[name], errors="coerce").dropna()
                        if len(vals) > 0:
                            return round(float(vals.mean()), 4)
                return None

            return RagasEvaluationSummary(
                faithfulness=_mean_col(["faithfulness"]) or 0.0,
                answer_relevancy=_mean_col(["answer_relevancy", "response_relevancy"]) or 0.0,
                context_precision=_mean_col(["context_precision"]) if has_ground_truth else None,
                context_recall=_mean_col(["context_recall"]) if has_ground_truth else None,
                per_sample_df=df,
                mode="ragas",
            )
        except Exception as exc:
            logger.error("Ragas evaluation encountered an error: %s", exc)
            return self._offline_heuristic_eval(samples, has_ground_truth)

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        tokens_a = set(re.findall(r"\w+", a.lower()))
        tokens_b = set(re.findall(r"\w+", b.lower()))
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a)

    def _offline_heuristic_eval(
        self, samples: List[Dict[str, Any]], has_ground_truth: bool
    ) -> RagasEvaluationSummary:
        """Deterministic fallback scoring when LLM judge is unavailable."""
        rows = []
        for s in samples:
            joined_ctx = " ".join(s.get("contexts", []))
            faith = self._token_overlap(s["answer"], joined_ctx)
            ans_rel = min(1.0, self._token_overlap(s["question"], s["answer"]) * 1.4)
            row: Dict[str, Any] = {
                "user_input": s["question"],
                "response": s["answer"],
                "faithfulness": round(faith, 4),
                "answer_relevancy": round(ans_rel, 4),
            }
            if has_ground_truth:
                gt = s.get("ground_truth", "")
                row["context_precision"] = round(
                    self._token_overlap(gt, joined_ctx), 4
                )
                row["context_recall"] = round(
                    self._token_overlap(gt, joined_ctx), 4
                )
            rows.append(row)

        df = pd.DataFrame(rows)
        return RagasEvaluationSummary(
            faithfulness=round(float(df["faithfulness"].mean()), 4),
            answer_relevancy=round(float(df["answer_relevancy"].mean()), 4),
            context_precision=(
                round(float(df["context_precision"].mean()), 4)
                if has_ground_truth
                else None
            ),
            context_recall=(
                round(float(df["context_recall"].mean()), 4)
                if has_ground_truth
                else None
            ),
            per_sample_df=df,
            mode="offline_heuristic",
        )

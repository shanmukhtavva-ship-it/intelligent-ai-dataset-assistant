"""Two-stage retriever: FAISS semantic search + Cross-Encoder reranking."""

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import (
    MIN_SEMANTIC_SIMILARITY,
    RERANKER_MODEL_NAME,
    TOP_K_INITIAL,
    TOP_K_RERANK,
)
from utils.logger import get_logger
from vectorstore.faiss_store import FAISSVectorStore

logger = get_logger(__name__)


def _sigmoid(x: float) -> float:
    """Convert raw Cross-Encoder logit into a [0, 1] confidence score."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class RetrievedChunk:
    """Represents a retrieved document chunk with dual relevance scores."""

    document: Document
    semantic_score: float
    rerank_score: float
    raw_rerank_logit: float
    combined_score: float


class HybridRerankRetriever:
    """Performs Top-K FAISS retrieval followed by Cross-Encoder reranking."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        reranker_model_name: str = RERANKER_MODEL_NAME,
        use_reranker: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.reranker_model_name = reranker_model_name
        self.use_reranker = use_reranker
        self._reranker: Optional[CrossEncoder] = None

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info("Loading Cross-Encoder reranker: %s", self.reranker_model_name)
            self._reranker = CrossEncoder(self.reranker_model_name)
        return self._reranker

    def retrieve(
        self,
        query: str,
        top_k_initial: int = TOP_K_INITIAL,
        top_k_final: int = TOP_K_RERANK,
        source_filter: Optional[List[str]] = None,
        min_similarity: float = MIN_SEMANTIC_SIMILARITY,
    ) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        """Retrieve and rerank top relevant chunks with timing diagnostics."""
        t0 = time.perf_counter()
        candidates = self.vector_store.search(
            query=query, top_k=top_k_initial, source_filter=source_filter
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if not candidates:
            return [], {
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": 0.0,
                "top_semantic_score": 0.0,
                "top_rerank_score": 0.0,
                "passed_threshold": False,
            }

        top_semantic = max(score for _, score in candidates)

        t1 = time.perf_counter()
        reranked: List[RetrievedChunk] = []

        if self.use_reranker and len(candidates) > 0:
            reranker = self._get_reranker()
            pairs = [(query, doc.page_content) for doc, _ in candidates]
            raw_logits = reranker.predict(pairs)
            for (doc, sem_score), logit in zip(candidates, raw_logits):
                logit_val = float(logit)
                rerank_prob = _sigmoid(logit_val)
                combined = 0.45 * sem_score + 0.55 * rerank_prob
                reranked.append(
                    RetrievedChunk(
                        document=doc,
                        semantic_score=round(sem_score, 4),
                        rerank_score=round(rerank_prob, 4),
                        raw_rerank_logit=round(logit_val, 4),
                        combined_score=round(combined, 4),
                    )
                )
            reranked.sort(
                key=lambda c: (c.rerank_score, c.semantic_score), reverse=True
            )
        else:
            for doc, sem_score in candidates:
                reranked.append(
                    RetrievedChunk(
                        document=doc,
                        semantic_score=round(sem_score, 4),
                        rerank_score=round(sem_score, 4),
                        raw_rerank_logit=0.0,
                        combined_score=round(sem_score, 4),
                    )
                )

        rerank_ms = (time.perf_counter() - t1) * 1000.0
        final_chunks = reranked[:top_k_final]
        top_rerank = final_chunks[0].rerank_score if final_chunks else 0.0
        passed_threshold = top_semantic >= min_similarity

        metrics = {
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "top_semantic_score": round(top_semantic, 4),
            "top_rerank_score": round(top_rerank, 4),
            "passed_threshold": passed_threshold,
        }
        return final_chunks, metrics

"""Grounded answer generation using Groq open-weight LLMs via LangChain."""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import (
    DEFAULT_LLM_MODEL,
    GROQ_API_KEY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    MIN_SEMANTIC_SIMILARITY,
    REFUSAL_MESSAGE,
    TOP_K_INITIAL,
    TOP_K_RERANK,
)
from retrieval.retriever import HybridRerankRetriever, RetrievedChunk
from utils.logger import get_logger

logger = get_logger(__name__)

STRICT_SYSTEM_PROMPT = f"""You are an AI Dataset Assistant.
Answer using only the retrieved context.
Do NOT use any general knowledge, prior training facts, or external assumptions.
Do NOT invent, extrapolate, or guess any information.
If the retrieved context does not explicitly contain the answer to the user's question, respond with this exact sentence and nothing else:
{REFUSAL_MESSAGE}

Rules when the answer IS present in the context:
1. Be concise, accurate, and directly answer the user's question.
2. Cite the supporting context blocks inline using [Source 1], [Source 2], etc.
3. Only state facts directly supported by the retrieved context."""

CONTEXTUALIZE_PROMPT = """Given the conversation history and the latest user question, rewrite the latest question into a standalone search query that resolves any pronouns or references (like "it", "that", "they", "the deadline").
If the latest question is already self-contained, return it unchanged.
Return ONLY the rewritten standalone question, with no explanation."""


def format_groq_error(exc: Exception) -> str:
    """Convert common Groq API failures into actionable user-facing messages."""
    message = str(exc).lower()
    if "401" in message or "invalid_api_key" in message or "invalid api key" in message:
        return "Invalid Groq API key. Check the key in Groq Console and enter it again in the sidebar."
    if "404" in message and "model" in message:
        return "The selected Groq model is unavailable or not enabled for this API key."
    if "429" in message or "rate limit" in message:
        return "Groq rate limit reached. Wait a moment and try again."
    return f"Groq API request failed: {exc}"


@dataclass
class GenerationResult:
    """Complete RAG pipeline output including answer, citations, and telemetry."""

    question: str
    standalone_query: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    refused: bool
    model_name: str
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    confidence_score: float


class GroundedRAGGenerator:
    """Executes conversation-aware retrieval and strictly grounded Groq generation."""

    def __init__(
        self,
        retriever: HybridRerankRetriever,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_LLM_MODEL,
    ) -> None:
        self.retriever = retriever
        self.api_key = (api_key or GROQ_API_KEY).strip()
        self.model_name = model_name

    def _build_llm(self, model_name: Optional[str] = None) -> ChatGroq:
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Please add it to your .env file or sidebar settings."
            )
        return ChatGroq(
            api_key=self.api_key,
            model=model_name or self.model_name,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )

    def _contextualize_query(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]],
        llm: ChatGroq,
    ) -> str:
        """Rewrite follow-up questions using recent chat turns."""
        if not chat_history:
            return question

        recent = chat_history[-6:]
        history_lines = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            history_lines.append(f"{role}: {msg.get('content', '')}")
        history_text = "\n".join(history_lines)

        try:
            response = llm.invoke(
                [
                    SystemMessage(content=CONTEXTUALIZE_PROMPT),
                    HumanMessage(
                        content=f"Conversation History:\n{history_text}\n\nLatest Question: {question}"
                    ),
                ]
            )
            rewritten = str(response.content).strip().strip('"')
            return rewritten if rewritten else question
        except Exception as exc:
            logger.warning("Query contextualization skipped: %s", exc)
            return question

    @staticmethod
    def _format_context(chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks with numbered source tags for citation."""
        blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            meta = chunk.document.metadata
            source = meta.get("source", "unknown")
            loc_parts = []
            if "page" in meta:
                loc_parts.append(f"page {meta['page']}")
            elif "record_id" in meta:
                loc_parts.append(f"record {meta['record_id']}")
            loc_str = f" ({', '.join(loc_parts)})" if loc_parts else ""
            blocks.append(
                f"[Source {idx}] File: {source}{loc_str}\n{chunk.document.page_content}"
            )
        return "\n\n---\n\n".join(blocks)

    def answer_question(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        model_name: Optional[str] = None,
        top_k_initial: int = TOP_K_INITIAL,
        top_k_rerank: int = TOP_K_RERANK,
        source_filter: Optional[List[str]] = None,
        min_similarity: float = MIN_SEMANTIC_SIMILARITY,
    ) -> GenerationResult:
        """Run full RAG pipeline: contextualize -> retrieve -> rerank -> grounded generate."""
        t_start = time.perf_counter()
        active_model = model_name or self.model_name
        llm = self._build_llm(active_model)

        standalone_query = self._contextualize_query(question, chat_history, llm)

        chunks, ret_metrics = self.retriever.retrieve(
            query=standalone_query,
            top_k_initial=top_k_initial,
            top_k_final=top_k_rerank,
            source_filter=source_filter,
            min_similarity=min_similarity,
        )

        # Hard anti-hallucination gate if index is empty or similarity is too low
        if not chunks or not ret_metrics["passed_threshold"]:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GenerationResult(
                question=question,
                standalone_query=standalone_query,
                answer=REFUSAL_MESSAGE,
                retrieved_chunks=chunks,
                refused=True,
                model_name=active_model,
                retrieval_ms=ret_metrics["retrieval_ms"],
                rerank_ms=ret_metrics["rerank_ms"],
                generation_ms=0.0,
                total_ms=round(total_ms, 2),
                confidence_score=ret_metrics["top_rerank_score"],
            )

        context_str = self._format_context(chunks)
        user_prompt = (
            f"Retrieved Context:\n{context_str}\n\n"
            f"User Question: {standalone_query}\n\n"
            f"Answer strictly using only the Retrieved Context above:"
        )

        t_gen = time.perf_counter()
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=STRICT_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
        except Exception as exc:
            logger.error("Groq generation failed: %s", exc)
            raise RuntimeError(format_groq_error(exc)) from exc
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        raw_answer = str(response.content).strip()
        refused = REFUSAL_MESSAGE.lower() in raw_answer.lower()
        final_answer = REFUSAL_MESSAGE if refused else raw_answer

        total_ms = (time.perf_counter() - t_start) * 1000.0
        confidence = round(
            sum(c.combined_score for c in chunks[:2]) / min(len(chunks), 2), 4
        )

        return GenerationResult(
            question=question,
            standalone_query=standalone_query,
            answer=final_answer,
            retrieved_chunks=chunks,
            refused=refused,
            model_name=active_model,
            retrieval_ms=ret_metrics["retrieval_ms"],
            rerank_ms=ret_metrics["rerank_ms"],
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            confidence_score=confidence,
        )

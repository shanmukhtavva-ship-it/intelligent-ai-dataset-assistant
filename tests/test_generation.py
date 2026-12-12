"""Unit tests for grounded LLM generation and anti-hallucination enforcement."""

from unittest.mock import MagicMock

from langchain_core.documents import Document

from config import REFUSAL_MESSAGE
from embeddings.embedder import EmbeddingEngine
from generation.llm_client import GroundedRAGGenerator, format_groq_error
from retrieval.retriever import HybridRerankRetriever
from vectorstore.faiss_store import FAISSVectorStore


def _build_store() -> FAISSVectorStore:
    embedder = EmbeddingEngine()
    store = FAISSVectorStore(embedder=embedder)
    store.add_documents(
        [
            Document(
                page_content="Students must maintain at least 75% attendance in each course to sit for semester exams.",
                metadata={"source": "university_faq.csv", "record_id": 9},
            ),
            Document(
                page_content="The Merit Scholarship provides up to 50% tuition waiver for students with CGPA 8.5 or above before September 30.",
                metadata={"source": "university_faq.csv", "record_id": 6},
            ),
        ]
    )
    return store


def test_out_of_dataset_query_triggers_exact_refusal():
    store = _build_store()
    retriever = HybridRerankRetriever(vector_store=store, use_reranker=False)
    gen = GroundedRAGGenerator(retriever=retriever, api_key="test-key")

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content=REFUSAL_MESSAGE)
    gen._build_llm = MagicMock(return_value=mock_llm)

    res = gen.answer_question("Who won the 2022 FIFA World Cup?", min_similarity=0.35)
    assert res.refused is True
    assert res.answer == REFUSAL_MESSAGE


def test_grounded_answer_and_followup_contextualization():
    store = _build_store()
    retriever = HybridRerankRetriever(vector_store=store, use_reranker=False)
    gen = GroundedRAGGenerator(retriever=retriever, api_key="test-key")

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="What is the deadline for the Merit Scholarship?"),
        MagicMock(content="The Merit Scholarship deadline is September 30 [Source 1]."),
    ]
    gen._build_llm = MagicMock(return_value=mock_llm)

    history = [
        {"role": "user", "content": "Tell me about the Merit Scholarship."},
        {"role": "assistant", "content": "It gives up to 50% tuition waiver for CGPA >= 8.5."},
    ]
    res = gen.answer_question("What is the deadline for it?", chat_history=history)

    assert res.refused is False
    assert "September 30" in res.answer
    assert "[Source 1]" in res.answer
    assert res.standalone_query == "What is the deadline for the Merit Scholarship?"


def test_format_groq_error_for_invalid_api_key():
    message = format_groq_error(Exception("Error code: 401 - Invalid API Key"))
    assert "Invalid Groq API key" in message

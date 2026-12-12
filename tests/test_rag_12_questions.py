"""End-to-end 12-question verification test covering factual, paraphrased, multi-format, and out-of-dataset queries."""

import os
from typing import Dict, List

import pytest

from config import DATA_DIR, REFUSAL_MESSAGE
from embeddings.embedder import EmbeddingEngine
from generation.llm_client import GroundedRAGGenerator
from ingestion.chunker import DocumentChunker
from ingestion.loader import load_multiple_files
from retrieval.retriever import HybridRerankRetriever
from utils.create_sample_pdf import create_sample_pdf
from vectorstore.faiss_store import FAISSVectorStore

TWELVE_TEST_CASES: List[Dict[str, str]] = [
    {
        "id": "Q01",
        "type": "Factual (CSV)",
        "question": "What are the eligibility criteria for the BCA program?",
        "expected_keyword": "50% aggregate",
        "should_refuse": "false",
    },
    {
        "id": "Q02",
        "type": "Factual (CSV)",
        "question": "What is the annual tuition fee for BCA AI & Data Science?",
        "expected_keyword": "95,000",
        "should_refuse": "false",
    },
    {
        "id": "Q03",
        "type": "Paraphrased (CSV)",
        "question": "How much percentage of classes do I need to attend to write my semester exams?",
        "expected_keyword": "75%",
        "should_refuse": "false",
    },
    {
        "id": "Q04",
        "type": "Paraphrased (CSV)",
        "question": "When do hostel students have to be back inside on Friday night?",
        "expected_keyword": "10:00 PM",
        "should_refuse": "false",
    },
    {
        "id": "Q05",
        "type": "Factual (CSV)",
        "question": "How many books can an undergraduate borrow from the library at one time?",
        "expected_keyword": "5 physical books",
        "should_refuse": "false",
    },
    {
        "id": "Q06",
        "type": "Factual (JSON)",
        "question": "What grade points correspond to an O grade in the CGPA grading system?",
        "expected_keyword": "10 grade points",
        "should_refuse": "false",
    },
    {
        "id": "Q07",
        "type": "Paraphrased (JSON)",
        "question": "How many academic credits do I earn for doing a summer internship?",
        "expected_keyword": "4 academic credits",
        "should_refuse": "false",
    },
    {
        "id": "Q08",
        "type": "Factual (TXT)",
        "question": "How many working days does the Student Grievance Redressal Committee take to resolve complaints?",
        "expected_keyword": "10 working days",
        "should_refuse": "false",
    },
    {
        "id": "Q09",
        "type": "Factual (PDF)",
        "question": "What is the maximum seed micro-grant offered by the Horizon Innovation Incubator?",
        "expected_keyword": "50,000",
        "should_refuse": "false",
    },
    {
        "id": "Q10",
        "type": "Out-of-Dataset (Refusal)",
        "question": "Who won the 2022 FIFA World Cup?",
        "expected_keyword": REFUSAL_MESSAGE,
        "should_refuse": "true",
    },
    {
        "id": "Q11",
        "type": "Out-of-Dataset (Refusal)",
        "question": "What is the current stock price of NVIDIA?",
        "expected_keyword": REFUSAL_MESSAGE,
        "should_refuse": "true",
    },
    {
        "id": "Q12",
        "type": "Out-of-Dataset (Refusal)",
        "question": "What is the recipe for chocolate chip cookies?",
        "expected_keyword": REFUSAL_MESSAGE,
        "should_refuse": "true",
    },
]


@pytest.fixture(scope="module")
def indexed_retriever() -> HybridRerankRetriever:
    create_sample_pdf(DATA_DIR / "university_brochure.pdf")
    files = [
        DATA_DIR / "university_faq.csv",
        DATA_DIR / "campus_policies.json",
        DATA_DIR / "student_handbook_excerpt.txt",
        DATA_DIR / "university_brochure.pdf",
    ]
    docs, _ = load_multiple_files(files)
    chunks = DocumentChunker().chunk_documents(docs)

    embedder = EmbeddingEngine()
    store = FAISSVectorStore(embedder=embedder)
    store.add_documents(chunks)
    return HybridRerankRetriever(vector_store=store, use_reranker=True)


@pytest.mark.parametrize("case", TWELVE_TEST_CASES, ids=lambda c: c["id"])
def test_12_question_retrieval_and_grounding(
    indexed_retriever: HybridRerankRetriever, case: Dict[str, str]
):
    chunks, metrics = indexed_retriever.retrieve(
        query=case["question"], top_k_initial=12, top_k_final=4
    )

    if case["should_refuse"] == "true":
        # Either similarity gate triggers refusal OR top rerank score is very low
        assert (not metrics["passed_threshold"]) or (metrics["top_rerank_score"] < 0.15)
    else:
        assert metrics["passed_threshold"] is True
        combined_text = " ".join(c.document.page_content for c in chunks)
        assert case["expected_keyword"].lower() in combined_text.lower()

    # If a live GROQ_API_KEY is configured, also validate full LLM generation
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key:
        generator = GroundedRAGGenerator(retriever=indexed_retriever, api_key=api_key)
        res = generator.answer_question(case["question"])
        if case["should_refuse"] == "true":
            assert res.refused is True
            assert res.answer == REFUSAL_MESSAGE
        else:
            assert res.refused is False
            assert case["expected_keyword"].lower() in res.answer.lower()

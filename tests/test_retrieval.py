"""Unit tests for embeddings, FAISS vector store, and Cross-Encoder reranking."""

from pathlib import Path

from langchain_core.documents import Document

from embeddings.embedder import EmbeddingEngine
from retrieval.retriever import HybridRerankRetriever
from vectorstore.faiss_store import FAISSVectorStore


def test_faiss_store_add_search_persist_and_remove(tmp_path: Path):
    embedder = EmbeddingEngine()
    store = FAISSVectorStore(embedder=embedder)

    docs = [
        Document(
            page_content="question: What is the Merit Scholarship cutoff? answer: CGPA 8.5 or above.",
            metadata={"source": "faq.csv", "file_type": "csv", "record_id": 1},
        ),
        Document(
            page_content="question: What are library hours? answer: 8:00 AM to 8:00 PM.",
            metadata={"source": "faq.csv", "file_type": "csv", "record_id": 2},
        ),
        Document(
            page_content="Anti-ragging helpline is 1800-180-5522.",
            metadata={"source": "policies.json", "file_type": "json", "record_id": 1},
        ),
    ]

    added = store.add_documents(docs)
    assert added == 3
    assert store.total_datasets == 2

    results = store.search("CGPA needed for scholarship", top_k=2)
    assert len(results) == 2
    assert "8.5" in results[0][0].page_content

    # Persistence round-trip
    store.save(tmp_path)
    reloaded = FAISSVectorStore(embedder=embedder)
    assert reloaded.load(tmp_path) is True
    assert reloaded.total_chunks == 3

    # Dataset removal
    assert reloaded.remove_dataset("faq.csv") is True
    assert reloaded.total_chunks == 1
    assert reloaded.total_datasets == 1


def test_hybrid_rerank_retriever_ranks_relevant_first():
    embedder = EmbeddingEngine()
    store = FAISSVectorStore(embedder=embedder)
    store.add_documents(
        [
            Document(
                page_content="Campus Wi-Fi SSID is Horizon-Campus-5G using roll number login.",
                metadata={"source": "faq.csv", "record_id": 1},
            ),
            Document(
                page_content="Cricket ground and swimming pool are open to students.",
                metadata={"source": "faq.csv", "record_id": 2},
            ),
            Document(
                page_content="Undergraduate hostel curfew is 10:00 PM on weekdays.",
                metadata={"source": "faq.csv", "record_id": 3},
            ),
        ]
    )

    retriever = HybridRerankRetriever(vector_store=store, use_reranker=True)
    chunks, metrics = retriever.retrieve("How do I log into campus Wi-Fi?", top_k_initial=3, top_k_final=2)

    assert len(chunks) == 2
    assert "Horizon-Campus-5G" in chunks[0].document.page_content
    assert metrics["passed_threshold"] is True
    assert 0.0 <= chunks[0].rerank_score <= 1.0

"""FAISS vector database implementation for semantic similarity search."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from langchain_core.documents import Document

from config import VECTORSTORE_DIR
from embeddings.embedder import EmbeddingEngine
from utils.logger import get_logger

logger = get_logger(__name__)


class FAISSVectorStore:
    """Manages FAISS IndexFlatIP embeddings, metadata, and dataset lifecycle."""

    def __init__(self, embedder: EmbeddingEngine) -> None:
        self.embedder = embedder
        self.dimension = embedder.dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self.documents: List[Document] = []
        self.datasets: Dict[str, Dict[str, Any]] = {}

    @property
    def total_chunks(self) -> int:
        return len(self.documents)

    @property
    def total_datasets(self) -> int:
        return len(self.datasets)

    def add_documents(self, docs: List[Document]) -> int:
        """Embed and index a list of Document chunks into FAISS."""
        if not docs:
            return 0

        texts = [doc.page_content for doc in docs]
        vectors = self.embedder.embed_documents(texts)
        if vectors.shape[0] == 0:
            return 0

        self.index.add(vectors)
        self.documents.extend(docs)

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        for doc in docs:
            src = doc.metadata.get("source", "unknown")
            ftype = doc.metadata.get("file_type", "unknown")
            if src not in self.datasets:
                self.datasets[src] = {
                    "filename": src,
                    "file_type": ftype,
                    "chunk_count": 0,
                    "indexed_at": now_iso,
                }
            self.datasets[src]["chunk_count"] += 1

        logger.info("Indexed %d chunks. Total index size: %d", len(docs), self.total_chunks)
        return len(docs)

    def search(
        self,
        query: str,
        top_k: int = 12,
        source_filter: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return top-k most similar documents with cosine similarity scores."""
        if self.total_chunks == 0 or not query.strip():
            return []

        query_vec = self.embedder.embed_query(query).reshape(1, -1)
        search_k = (
            self.total_chunks
            if source_filter
            else min(top_k, self.total_chunks)
        )
        scores, indices = self.index.search(query_vec, search_k)

        results: List[Tuple[Document, float]] = []
        allowed_sources = set(source_filter) if source_filter else None

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if allowed_sources and doc.metadata.get("source") not in allowed_sources:
                continue
            sim = float(max(0.0, min(1.0, score)))
            results.append((doc, sim))
            if len(results) >= top_k:
                break

        return results

    def remove_dataset(self, source_name: str) -> bool:
        """Remove all chunks belonging to a dataset and rebuild the FAISS index."""
        if source_name not in self.datasets:
            return False

        remaining = [
            doc for doc in self.documents if doc.metadata.get("source") != source_name
        ]
        self.clear()
        if remaining:
            self.add_documents(remaining)

        logger.info("Removed dataset '%s'. Remaining chunks: %d", source_name, self.total_chunks)
        return True

    def clear(self) -> None:
        """Reset FAISS index and clear all stored documents."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        self.datasets = {}

    def save(self, directory: Path = VECTORSTORE_DIR) -> None:
        """Persist FAISS index and JSON metadata to disk."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))

        payload = {
            "documents": [
                {"page_content": d.page_content, "metadata": d.metadata}
                for d in self.documents
            ],
            "datasets": self.datasets,
        }
        with open(directory / "store_metadata.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Saved FAISS vector store to %s", directory)

    def load(self, directory: Path = VECTORSTORE_DIR) -> bool:
        """Load persisted FAISS index and metadata from disk if available."""
        directory = Path(directory)
        index_path = directory / "index.faiss"
        meta_path = directory / "store_metadata.json"

        if not index_path.exists() or not meta_path.exists():
            return False

        self.index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in payload.get("documents", [])
        ]
        self.datasets = payload.get("datasets", {})
        logger.info("Loaded FAISS vector store (%d chunks)", self.total_chunks)
        return True

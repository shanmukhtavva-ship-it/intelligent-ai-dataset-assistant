"""Intelligent text chunking preserving structured dataset records."""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """Splits long documents into overlapping chunks while keeping concise rows intact."""

    def __init__(
        self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents into searchable pieces with chunk IDs and source metadata."""
        chunked_docs: List[Document] = []
        global_idx = 0

        for doc in documents:
            file_type = doc.metadata.get("file_type", "")
            content = doc.page_content.strip()
            if not content:
                continue

            # Keep concise structured CSV/JSON rows intact so Q&A pairs aren't split
            if file_type in {"csv", "json"} and len(content) <= int(self.chunk_size * 1.6):
                pieces = [content]
            else:
                pieces = self.splitter.split_text(content)

            for local_idx, piece in enumerate(pieces):
                global_idx += 1
                meta = dict(doc.metadata)
                meta["chunk_id"] = f"{meta.get('source', 'doc')}::chunk_{global_idx}"
                meta["chunk_index"] = local_idx + 1
                chunked_docs.append(
                    Document(page_content=piece.strip(), metadata=meta)
                )

        logger.info(
            "Chunked %d input records into %d searchable chunks.",
            len(documents),
            len(chunked_docs),
        )
        return chunked_docs

"""Sentence Transformer embedding engine with L2 normalization."""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingEngine:
    """Generates normalized dense vector embeddings using Sentence Transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        logger.info("Loading SentenceTransformer model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension = self.model.get_embedding_dimension()
        else:
            self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of document chunks into float32 L2-normalized vectors."""
        if not texts:
            return np.empty((0, self.dimension), dtype="float32")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user query into a 1D float32 L2-normalized vector."""
        vec = self.model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vec[0], dtype="float32")

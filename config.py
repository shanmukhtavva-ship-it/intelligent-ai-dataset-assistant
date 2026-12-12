"""Central configuration for Intelligent AI Dataset Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Improve HuggingFace Hub compatibility on Windows & slower networks
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

# Load environment variables from .env if present
load_dotenv()

# Directory Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore_index"
LOGS_DIR = BASE_DIR / "logs"

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# API & LLM Configuration
_groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
_placeholder_keys = {"", "your_groq_api_key_here", "gsk_your_actual_key_here"}
GROQ_API_KEY = (
    ""
    if _groq_api_key.lower() in _placeholder_keys
    or _groq_api_key.lower().startswith("gsk_your")
    else _groq_api_key
)
DEFAULT_LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
AVAILABLE_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
LLM_TEMPERATURE = 0.0  # Deterministic for strict RAG grounding
LLM_MAX_TOKENS = 1024

# Embedding & Cross-Encoder Reranker Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Chunking Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# Retrieval & Anti-Hallucination Thresholds
TOP_K_INITIAL = int(os.getenv("TOP_K_INITIAL", "12"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "4"))
MIN_SEMANTIC_SIMILARITY = 0.22  # Cosine similarity floor to reject unrelated queries

# Mandatory exact refusal message required by assignment rules
REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

# File Upload Security Constraints
ALLOWED_EXTENSIONS = {".csv", ".json", ".pdf", ".txt"}
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

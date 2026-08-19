import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

class Config:
    # Directory paths
    WORKSPACE_DIR = Path(__file__).parent.parent.resolve()
    VECTOR_STORE_DIR = Path(os.getenv("VECTOR_STORE_DIR", WORKSPACE_DIR / ".faiss_store")).resolve()
    UPLOADS_DIR = WORKSPACE_DIR / "uploads"

    # API Keys
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # Embedding model configuration (Sentence Transformers)
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

    # Default text splitter configuration
    DEFAULT_CHUNK_SIZE = 800
    DEFAULT_CHUNK_OVERLAP = 120

    # Default retrieval parameters
    DEFAULT_TOP_K = 3
    DEFAULT_SIMILARITY_THRESHOLD = 0.3  # Cosine similarity threshold for filtering out irrelevant chunks

    @classmethod
    def validate(cls):
        """Validate critical configuration elements. Returns error messages if invalid."""
        errors = []
        if not cls.GEMINI_API_KEY:
            errors.append("GEMINI_API_KEY environment variable is missing.")
        return errors

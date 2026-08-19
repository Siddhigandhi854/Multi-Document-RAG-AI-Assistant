from typing import List, Optional
import google.generativeai as genai
from src.config import Config

class GeminiEmbeddings:
    """
    Custom pure-Python Embeddings class using the Google Gemini API.
    Bypasses all PyTorch/SentenceTransformers and LangChain dependencies,
    keeping the codebase fast, lightweight, and extremely stable.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or Config.GEMINI_API_KEY
        if self.api_key:
            genai.configure(api_key=self.api_key)

    def update_api_key(self, api_key: str):
        """Update API key dynamically at runtime."""
        if api_key and api_key.strip():
            self.api_key = api_key.strip()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents using text-embedding-004."""
        if not self.api_key:
            raise ValueError("Gemini API key is not configured for embeddings. Please set it in your .env or sidebar.")
        
        try:
            # Google API handles string lists directly
            response = genai.embed_content(
                model="models/text-embedding-004",
                content=texts,
                task_type="retrieval_document"
            )
            return response["embedding"]
        except Exception as e:
            raise RuntimeError(f"Gemini embedding generation failed: {str(e)}")

    def embed_query(self, text: str) -> List[float]:
        """Embed a search query using text-embedding-004."""
        if not self.api_key:
            raise ValueError("Gemini API key is not configured for embeddings. Please set it in your .env or sidebar.")
            
        try:
            response = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_query"
            )
            # The API returns a single list for query strings
            return response["embedding"]
        except Exception as e:
            raise RuntimeError(f"Gemini embedding query generation failed: {str(e)}")

_embeddings_instance = None

def get_embeddings_model() -> GeminiEmbeddings:
    """
    Get or initialize the GeminiEmbeddings model (singleton pattern).
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = GeminiEmbeddings()
    return _embeddings_instance

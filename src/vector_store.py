import os
import shutil
import pickle
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from src.embeddings import get_embeddings_model
from src.config import Config

class VectorStoreManager:
    """
    Manages the local FAISS index directly using the faiss library.
    Bypasses LangChain wrappers to keep the environment lightweight, avoid
    dependency hell, and provide precise similarity calculation.
    Uses IndexFlatIP (Inner Product) on normalized vectors to yield Cosine Similarity.
    """
    def __init__(self):
        self.embeddings = get_embeddings_model()
        self.vector_store_dir = Config.VECTOR_STORE_DIR
        self.index_path = self.vector_store_dir / "index.faiss"
        self.chunks_cache_path = self.vector_store_dir / "chunks_cache.pkl"
        
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []
        
        # Load existing store if available
        self.load_index()

    def load_index(self) -> bool:
        """
        Loads the direct FAISS index and chunk metadata from disk.
        Returns:
            bool: True if loaded successfully, False otherwise.
        """
        if os.path.exists(self.index_path) and os.path.exists(self.chunks_cache_path):
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.chunks_cache_path, "rb") as f:
                    self.chunks = pickle.load(f)
                return True
            except Exception as e:
                print(f"Error loading FAISS store: {e}")
                self.clear_store()
        return False

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Get all chunks currently stored in the cache."""
        return self.chunks

    def build_index(self, chunks: List[Dict[str, Any]]):
        """
        Rebuilds the FAISS index entirely from the provided list of chunks.
        Generates embeddings using Gemini API, normalizes them, and adds them to IndexFlatIP.
        """
        if not chunks:
            self.clear_store()
            return
            
        texts = [c["text"] for c in chunks]
        
        # 1. Generate embeddings (returns List[List[float]])
        embeddings_list = self.embeddings.embed_documents(texts)
        
        # 2. Convert to float32 numpy array
        vectors = np.array(embeddings_list, dtype=np.float32)
        
        # 3. L2 normalize vectors so that Inner Product equals Cosine Similarity
        faiss.normalize_L2(vectors)
        
        # 4. Initialize IndexFlatIP (Inner Product)
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        
        # 5. Add normalized vectors to the index
        self.index.add(vectors)
        self.chunks = chunks
        
        # 6. Persist to disk
        os.makedirs(self.vector_store_dir, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.chunks_cache_path, "wb") as f:
            pickle.dump(chunks, f)

    def add_chunks(self, new_chunks: List[Dict[str, Any]]):
        """Adds new chunks incrementally and rebuilds the index."""
        if not new_chunks:
            return
            
        # Avoid duplicate chunk IDs
        existing_ids = {c["metadata"]["chunk_id"] for c in self.chunks}
        filtered_new = [c for c in new_chunks if c["metadata"]["chunk_id"] not in existing_ids]
        
        if not filtered_new:
            return
            
        updated_chunks = self.chunks + filtered_new
        self.build_index(updated_chunks)

    def remove_document(self, doc_name: str):
        """Removes all chunks belonging to a document and rebuilds the index."""
        remaining_chunks = [c for c in self.chunks if c["metadata"]["source"] != doc_name]
        
        if len(remaining_chunks) == len(self.chunks):
            # Document wasn't in index
            return
            
        self.build_index(remaining_chunks)

    def clear_store(self):
        """Clears all stored indices and chunk caches from memory and disk."""
        self.index = None
        self.chunks = []
        if os.path.exists(self.vector_store_dir):
            try:
                shutil.rmtree(self.vector_store_dir)
            except Exception as e:
                print(f"Error clearing vector store folder: {e}")
                
        # Clean parent folder if empty
        try:
            if os.path.exists(self.vector_store_dir.parent) and not os.listdir(self.vector_store_dir.parent):
                os.rmdir(self.vector_store_dir.parent)
        except Exception:
            pass

import numpy as np
import faiss
from typing import List, Dict, Any, Tuple, Optional
from src.vector_store import VectorStoreManager
from src.config import Config

"""
Retrieval Strategy & Direct FAISS Search:
-----------------------------------------
1. Direct Cosine Similarity:
   - We use a faiss.IndexFlatIP (Inner Product) index.
   - Both the document vectors and the query vector are L2 normalized before comparison:
         ||v|| = 1.0, ||q|| = 1.0
   - Under L2 normalization, the Inner Product is mathematically identical to Cosine Similarity:
         CosineSimilarity(q, v) = q . v / (||q|| * ||v||) = q . v
   - The scores returned by the index are directly the Cosine Similarity coefficients.
2. Similarity Thresholding:
   - Low relevance matches are filtered out based on the user-defined threshold.
   - Bypasses LLM generation to avoid hallucinations when documents do not contain the answer.
"""

def retrieve_context(
    query: str,
    vector_mgr: VectorStoreManager,
    top_k: Optional[int] = None,
    threshold: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Retrieves and filters relevant chunks for a user query from the direct FAISS index.
    
    Args:
        query: The user query string (or rewritten contextual query).
        vector_mgr: An instance of VectorStoreManager.
        top_k: Max number of chunks to retrieve (defaults to Config.DEFAULT_TOP_K).
        threshold: Minimum similarity threshold (defaults to Config.DEFAULT_SIMILARITY_THRESHOLD).
        
    Returns:
        Tuple[List[Dict[str, Any]], bool]:
            - List of retrieved chunk dictionaries with keys:
              ['text', 'score', 'source', 'page', 'chunk_id']
            - A boolean status flag ('has_sufficient_context') indicating if any chunks matched above the threshold.
    """
    if top_k is None:
        top_k = Config.DEFAULT_TOP_K
    if threshold is None:
        threshold = Config.DEFAULT_SIMILARITY_THRESHOLD

    if not vector_mgr.index or not vector_mgr.chunks:
        return [], False

    try:
        # 1. Generate query embedding
        query_emb = vector_mgr.embeddings.embed_query(query)
        
        # 2. Format as a 2D float32 numpy array
        query_vec = np.array([query_emb], dtype=np.float32)
        
        # 3. L2 normalize the query vector for Cosine Similarity calculation
        faiss.normalize_L2(query_vec)
        
        # 4. Enforce search constraints: k cannot exceed the total number of cached chunks
        k = min(top_k, len(vector_mgr.chunks))
        if k <= 0:
            return [], False
            
        # 5. Search the FAISS Index
        scores, indices = vector_mgr.index.search(query_vec, k)
    except Exception as e:
        print(f"Error querying direct FAISS index: {e}")
        return [], False

    retrieved_chunks = []

    for score, idx in zip(scores[0], indices[0]):
        # index search returns -1 if there are fewer items than k
        if idx == -1 or idx >= len(vector_mgr.chunks):
            continue

        # In IndexFlatIP with normalized vectors, score is direct cosine similarity
        cosine_sim = float(score)
        cosine_sim = max(0.0, min(1.0, cosine_sim)) # clamp to [0, 1] bounds

        chunk_data = vector_mgr.chunks[idx]
        metadata = chunk_data["metadata"]
        
        retrieved_chunks.append({
            "text": chunk_data["text"],
            "score": round(cosine_sim, 4),
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page"),
            "chunk_id": metadata.get("chunk_id", "Unknown")
        })

    # Sort retrieved chunks by cosine similarity descending
    retrieved_chunks.sort(key=lambda x: x["score"], reverse=True)

    # Filter chunks based on the similarity threshold
    filtered_chunks = [c for c in retrieved_chunks if c["score"] >= threshold]

    # Flag if the most relevant chunks are sufficient
    has_sufficient_context = len(filtered_chunks) > 0

    # If no chunks match the threshold, return the raw retrieved list for debugging in UI,
    # but set the context sufficiency flag to False.
    if not has_sufficient_context:
        return retrieved_chunks, False

    return filtered_chunks, True

from typing import Dict, List, Any, Optional
from src.config import Config

"""
Chunk Size and Overlap Rationale:
--------------------------------
1. Chunk Size: 800 characters (approximately 120-160 words).
   - Rationale: This size is selected because it is generally large enough to capture an entire paragraph or cohesive thought,
     providing sufficient context to the LLM. At the same time, it is small enough to avoid including irrelevant information
     that might dilute the search signal or bloat the prompt context.
2. Chunk Overlap: 120 characters (approximately 15-25 words).
   - Rationale: Overlap ensures that semantic boundaries (such as a sentence split across chunks) do not lose their meaning.
     It maintains continuity so that details at the edge of one chunk are preserved in the next, which improves the retrieval hit rate
     when user queries refer to cross-boundary information.
"""

class SimpleRecursiveTextSplitter:
    """
    A custom pure-Python recursive character text splitter.
    Splits text by sequentially trying paragraph boundaries (\\n\\n), line breaks (\\n), 
    word spaces ( ), and individual characters. Recombines segments into chunks under
    chunk_size, carrying forward chunk_overlap from the end of the previous chunk.
    """
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = min(chunk_overlap, chunk_size - 1)
        self.separators = ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> List[str]:
        if not text:
            return []
            
        def _split(text_to_split: str, separators: List[str]) -> List[str]:
            if len(text_to_split) <= self.chunk_size:
                return [text_to_split]
                
            if not separators:
                # Fallback: slice character by character with overlap
                splits = []
                start = 0
                step = self.chunk_size - self.chunk_overlap
                while start < len(text_to_split):
                    splits.append(text_to_split[start:start + self.chunk_size])
                    start += step
                return splits
                
            separator = separators[0]
            next_separators = separators[1:]
            
            if separator == "":
                parts = list(text_to_split)
            else:
                parts = text_to_split.split(separator)
                
            chunks_list = []
            current_chunk = []
            current_len = 0
            
            for part in parts:
                added_len = len(part) + (len(separator) if current_chunk else 0)
                
                if current_len + added_len <= self.chunk_size:
                    current_chunk.append(part)
                    current_len += added_len
                else:
                    if current_chunk:
                        chunks_list.append(separator.join(current_chunk))
                    
                    # Extract overlapping parts from the previous chunk
                    overlap_parts = []
                    overlap_len = 0
                    if current_chunk and self.chunk_overlap > 0:
                        for p in reversed(current_chunk):
                            p_len = len(p) + (len(separator) if overlap_parts else 0)
                            if overlap_len + p_len <= self.chunk_overlap:
                                overlap_parts.insert(0, p)
                                overlap_len += p_len
                            else:
                                break
                                
                    current_chunk = overlap_parts + [part]
                    current_len = overlap_len + len(part) + (len(separator) if overlap_parts else 0)
                    
                    # Handle case where a single part exceeds the chunk size
                    if current_len > self.chunk_size:
                        if len(current_chunk) > 1:
                            chunks_list.append(separator.join(current_chunk[:-1]))
                        
                        # Recursively split the oversized part
                        recursive_splits = _split(part, next_separators)
                        chunks_list.extend(recursive_splits[:-1])
                        
                        last_part = recursive_splits[-1]
                        current_chunk = [last_part]
                        current_len = len(last_part)
                        
            if current_chunk:
                chunks_list.append(separator.join(current_chunk))
                
            return chunks_list

        return _split(text, self.separators)

def split_documents(
    documents: List[Dict[str, Any]], 
    chunk_size: Optional[int] = None, 
    chunk_overlap: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Splits ingested documents into smaller overlapping chunks.
    
    Args:
        documents: A list of dicts, each with 'text' and 'metadata'.
        chunk_size: Character length of each chunk.
        chunk_overlap: Character overlap between consecutive chunks.
        
    Returns:
        A list of chunk dicts containing 'text' and metadata.
    """
    if chunk_size is None:
        chunk_size = Config.DEFAULT_CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = Config.DEFAULT_CHUNK_OVERLAP

    splitter = SimpleRecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    chunk_counter = 0

    for doc in documents:
        text = doc["text"]
        base_metadata = doc["metadata"]
        
        segments = splitter.split_text(text)
        
        for idx, segment in enumerate(segments):
            chunk_id = f"{base_metadata['source']}_chunk_{chunk_counter}"
            chunk_counter += 1
            
            chunk_metadata = base_metadata.copy()
            chunk_metadata["chunk_id"] = chunk_id
            chunk_metadata["chunk_index"] = idx
            
            chunks.append({
                "text": segment,
                "metadata": chunk_metadata
            })

    return chunks

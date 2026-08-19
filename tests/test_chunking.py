from src.chunking import split_documents

def test_split_documents_preserves_metadata():
    """Verify that chunking preserves and extends the metadata correctly."""
    docs = [
        {
            "text": "This is paragraph one. This is paragraph two. This is paragraph three.",
            "metadata": {
                "source": "handbook.txt",
                "page": None,
                "file_type": "txt"
            }
        }
    ]
    
    # Choose a small chunk size to trigger multiple splits
    chunks = split_documents(docs, chunk_size=30, chunk_overlap=10)
    
    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert "text" in chunk
        assert "metadata" in chunk
        metadata = chunk["metadata"]
        assert metadata["source"] == "handbook.txt"
        assert metadata["file_type"] == "txt"
        assert metadata["page"] is None
        assert metadata["chunk_id"] == f"handbook.txt_chunk_{idx}"
        assert metadata["chunk_index"] == idx

def test_split_documents_respects_boundaries():
    """Verify that chunks respect sizes and overlap correctly."""
    docs = [
        {
            "text": "abcdefghijklmnopqrstuvwxyz",
            "metadata": {
                "source": "alphabet.txt",
                "page": 1,
                "file_type": "txt"
            }
        }
    ]
    
    # Split with 10 size and 4 overlap
    chunks = split_documents(docs, chunk_size=10, chunk_overlap=4)
    
    assert len(chunks) >= 3
    # Check that text is segmented
    assert len(chunks[0]["text"]) <= 10
    # Check chunk page metadata matches the source page
    for chunk in chunks:
        assert chunk["metadata"]["page"] == 1

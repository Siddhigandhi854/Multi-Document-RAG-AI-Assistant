from unittest.mock import MagicMock
import numpy as np
from src.retrieval import retrieve_context
from src.conversation import condense_query, format_chat_history

def test_retrieve_context_direct_faiss_search():
    """
    Verify retrieval math and threshold filtering:
    - Cosine similarity of 1.0 (exact match) passes.
    - Cosine similarity of 0.5 (partial match) passes.
    - Cosine similarity of 0.1 (low match) is filtered out if threshold is 0.3.
    """
    vector_mgr = MagicMock()
    
    # Mock embeddings query return (e.g. 768 dimension mock vector)
    vector_mgr.embeddings.embed_query.return_value = [0.1] * 768
    
    # Mock cached chunks metadata list
    vector_mgr.chunks = [
        {"text": "Exact match chunk", "metadata": {"source": "policy.pdf", "page": 1, "chunk_id": "c1"}},
        {"text": "Partial match chunk", "metadata": {"source": "handbook.txt", "page": None, "chunk_id": "c2"}},
        {"text": "Irrelevant chunk", "metadata": {"source": "leave.docx", "page": 3, "chunk_id": "c3"}}
    ]

    # Mock index search returning (scores, indices) as numpy arrays
    # FlatIP scores are direct Cosine Similarities because vectors are L2-normalized
    scores = np.array([[1.0, 0.5, 0.1]], dtype=np.float32)
    indices = np.array([[0, 1, 2]], dtype=np.int64)
    vector_mgr.index.search.return_value = (scores, indices)

    # Search with threshold 0.3
    retrieved, has_context = retrieve_context("test search", vector_mgr, top_k=3, threshold=0.3)

    assert has_context is True
    # c1 (score 1.0) and c2 (score 0.5) should pass; c3 (score 0.1) should be excluded
    assert len(retrieved) == 2
    
    # Check details for first chunk
    assert retrieved[0]["chunk_id"] == "c1"
    assert retrieved[0]["score"] == 1.0
    assert retrieved[0]["source"] == "policy.pdf"
    assert retrieved[0]["page"] == 1

    # Check details for second chunk
    assert retrieved[1]["chunk_id"] == "c2"
    assert retrieved[1]["score"] == 0.5
    assert retrieved[1]["source"] == "handbook.txt"
    assert retrieved[1]["page"] is None

def test_retrieve_context_insufficient_context():
    """Verify that when no chunks exceed the similarity threshold, the context flag is False."""
    vector_mgr = MagicMock()
    vector_mgr.embeddings.embed_query.return_value = [0.1] * 768
    
    vector_mgr.chunks = [
        {"text": "Low relevance chunk", "metadata": {"source": "handbook.txt", "chunk_id": "c1"}}
    ]
    
    scores = np.array([[0.155]], dtype=np.float32)
    indices = np.array([[0]], dtype=np.int64)
    vector_mgr.index.search.return_value = (scores, indices)

    # Search with threshold 0.3
    retrieved, has_context = retrieve_context("unrelated query", vector_mgr, top_k=1, threshold=0.3)

    assert has_context is False
    # Even if threshold fails, we return original chunks for inspection, but marked with status False
    assert len(retrieved) == 1
    assert retrieved[0]["score"] < 0.3

def test_condense_query_no_history():
    """Verify that empty conversation history skips query condensation entirely."""
    llm_mock = MagicMock()
    result = condense_query("what is the leave policy?", "", llm_mock)
    
    assert result == "what is the leave policy?"
    llm_mock.assert_not_called()

def test_condense_query_with_history():
    """Verify that conversation history triggers query condensation using correct prompt structures."""
    llm_mock = MagicMock(return_value="What is the employee notice period?")
    history = "User: What is the probation period?\nAssistant: The probation period is 3 months."
    
    result = condense_query("What is the notice period?", history, llm_mock)

    assert result == "What is the employee notice period?"
    llm_mock.assert_called_once()
    args, kwargs = llm_mock.call_args
    # System prompt should be condense instructions
    assert "AI Search Optimizer" in args[0]
    # User prompt should contain the question and history
    assert "What is the notice period?" in args[1]
    assert history in args[1]

def test_format_chat_history():
    """Verify formatting of user-assistant conversation turns."""
    messages = [
        {"role": "system", "content": "ignore this"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "how are you?"},
        {"role": "assistant", "content": "I am well"}
    ]
    
    formatted = format_chat_history(messages, max_turns=2)
    expected = "User: hello\nAssistant: hi there\nUser: how are you?\nAssistant: I am well"
    assert formatted == expected

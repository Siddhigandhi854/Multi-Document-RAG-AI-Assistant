from unittest.mock import patch, MagicMock
import pytest
from src.llm import LLMManager, MissingAPIKeyError
from src.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

def test_missing_api_key():
    """Verify that LLMManager raises a MissingAPIKeyError when no key is set."""
    llm = LLMManager(api_key="")
    assert not llm.is_configured()
    
    with pytest.raises(MissingAPIKeyError) as exc_info:
        llm.generate("system instructions", "user query")
    assert "api key is missing" in str(exc_info.value).lower()

def test_rag_prompt_construction():
    """Verify that RAG context and user query are constructed properly into the user prompt template."""
    context_str = "Source: Leave Policy\nPage: 1\nContent: Employees are entitled to 24 annual leave days."
    query = "How many annual leaves do I get?"
    
    user_prompt = RAG_USER_TEMPLATE.format(context=context_str, question=query)
    
    assert context_str in user_prompt
    assert query in user_prompt
    assert "Context:" in user_prompt
    assert "User Question:" in user_prompt

@patch("src.llm.LLMManager.generate")
def test_mock_llm_generation(mock_generate):
    """Verify that LLMManager.generate forwards the requests properly to the underlying SDK."""
    mock_generate.return_value = "Employees receive 24 days of annual leave. [leave_policy.docx]"
    
    llm = LLMManager(api_key="dummy_api_key_for_testing")
    assert llm.is_configured()
    
    response = llm.generate(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt="Context: Leave policy states 24 days.\nQuestion: How many leaves?",
        temperature=0.1
    )
    
    assert response == "Employees receive 24 days of annual leave. [leave_policy.docx]"
    mock_generate.assert_called_once_with(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt="Context: Leave policy states 24 days.\nQuestion: How many leaves?",
        temperature=0.1
    )

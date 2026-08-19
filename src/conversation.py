from typing import List, Dict, Any, Callable
from src.prompts import CONDENSE_QUESTION_SYSTEM_PROMPT, CONDENSE_QUESTION_TEMPLATE

def format_chat_history(messages: List[Dict[str, str]], max_turns: int = 5) -> str:
    """
    Formats the Streamlit chat history into a string block for prompt injection.
    Restricts context to the last `max_turns` (user + assistant exchanges) to prevent context bloat.
    
    Args:
        messages: List of chat messages, e.g. [{"role": "user", "content": "..."}]
        max_turns: Number of user-assistant turns to preserve.
        
    Returns:
        str: Formatted text of the past chat turns.
    """
    chat_messages = [m for m in messages if m["role"] in ("user", "assistant")]
    
    # 1 turn consists of 1 user message and 1 assistant message, so we grab the last 2 * max_turns
    sliced_messages = chat_messages[-(max_turns * 2):]
    
    formatted_lines = []
    for msg in sliced_messages:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        formatted_lines.append(f"{role_label}: {msg['content']}")
        
    return "\n".join(formatted_lines)

def condense_query(
    query: str,
    chat_history: str,
    llm_call_fn: Callable[[str, str, float], str]
) -> str:
    """
    Uses the LLM to rewrite a follow-up query based on past chat history.
    If the history is empty, it returns the query unmodified.
    
    Args:
        query: The user's new raw follow-up query.
        chat_history: The formatted chat history string.
        llm_call_fn: A callback function that takes (system_prompt, user_prompt, temperature) 
                     and returns the LLM text output.
                     
    Returns:
        str: A self-contained search query.
    """
    if not chat_history.strip():
        return query

    user_prompt = CONDENSE_QUESTION_TEMPLATE.format(
        chat_history=chat_history,
        latest_question=query
    )

    try:
        # Run rewrite with temperature 0 for deterministic outputs
        rewritten_query = llm_call_fn(
            CONDENSE_QUESTION_SYSTEM_PROMPT,
            user_prompt,
            0.0
        )
        # Strip whitespaces and quotes if any
        cleaned = rewritten_query.strip().replace('"', '').replace("'", "")
        return cleaned if cleaned else query
    except Exception as e:
        # Graceful fallback: retrieve using the original question if query condensation fails
        print(f"Warning: Query condensation failed. Error: {e}. Falling back to raw query.")
        return query

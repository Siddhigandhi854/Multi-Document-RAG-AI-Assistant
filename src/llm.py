import os
from typing import Generator, Optional
import google.generativeai as genai
from src.config import Config

class MissingAPIKeyError(Exception):
    """Raised when the Gemini API key is missing."""
    pass

class LLMManager:
    """
    Interface to the Google Gemini API.
    Handles configuration, static generation, and token streaming.
    Allows runtime API key overrides from the UI.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or Config.GEMINI_API_KEY
        self.model_name = Config.GEMINI_MODEL
        
        if self.api_key:
            genai.configure(api_key=self.api_key)

    def is_configured(self) -> bool:
        """Check if an API key is available."""
        return bool(self.api_key)

    def update_api_key(self, api_key: str):
        """
        Dynamically update the API key at runtime.
        Useful when users input their own key in the Streamlit interface.
        """
        if api_key and api_key.strip():
            self.api_key = api_key.strip()
            genai.configure(api_key=self.api_key)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """
        Generates a standard static text response from Gemini.
        
        Args:
            system_prompt: Guidelines injected as system instructions.
            user_prompt: User query and context.
            temperature: Degree of randomness (lower values are more deterministic).
            
        Returns:
            str: The generated response.
        """
        if not self.is_configured():
            raise MissingAPIKeyError("Google Gemini API Key is missing. Please set it in your .env file or configure it in the sidebar.")

        try:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_prompt
            )
            response = model.generate_content(
                user_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature
                )
            )
            return response.text
        except Exception as e:
            raise RuntimeError(f"Gemini API request failed: {str(e)}")

    def generate_stream(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Generator[str, None, None]:
        """
        Generates a streaming response, yielding tokens as they arrive.
        
        Args:
            system_prompt: Guidelines injected as system instructions.
            user_prompt: User query and context.
            temperature: Degree of randomness.
            
        Yields:
            str: Content chunks.
        """
        if not self.is_configured():
            raise MissingAPIKeyError("Google Gemini API Key is missing. Please set it in your .env file or configure it in the sidebar.")

        try:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_prompt
            )
            response = model.generate_content(
                user_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature
                ),
                stream=True
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise RuntimeError(f"Gemini API streaming failed: {str(e)}")

"""LLM client layer built on the OpenAI Python SDK targeting local Ollama."""

from .client import OllamaOpenAIClient

__all__ = ["OllamaOpenAIClient"]

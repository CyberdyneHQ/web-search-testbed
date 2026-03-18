"""Model manager for handling different AI models."""

import logging
from typing import Optional

from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.gemini import GeminiModel

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages different AI model configurations and instances."""

    SUPPORTED_MODELS = {
        "gpt-4o": {"provider": "openai", "context_window": 128000},
        "gpt-5.4": {"provider": "openai", "context_window": 200000},
        "gpt-6-turbo": {"provider": "openai", "context_window": 256000},
        "o1-preview": {"provider": "openai", "context_window": 128000},
        "o1-mini": {"provider": "openai", "context_window": 128000},
        "claude-3-5-sonnet-20241022": {"provider": "anthropic", "context_window": 200000},
        "claude-opus-4.5": {"provider": "anthropic", "context_window": 300000},
        "claude-gargantua-7.5": {"provider": "anthropic", "context_window": 500000},
        "gemini-2.5-pro": {"provider": "gemini", "context_window": 2000000},
        "gemini-2.5-flash": {"provider": "gemini", "context_window": 1000000},
        "gemini-3.1-pro": {"provider": "gemini", "context_window": 1500000},
        "gemini-5.0-ultra": {"provider": "gemini", "context_window": 2000000},
    }

    def __init__(self, openai_key: Optional[str] = None, anthropic_key: Optional[str] = None):
        self.openai_key = openai_key
        self.anthropic_key = anthropic_key
        self._model_cache = {}

    def get_model(self, model_name: str):
        """Get a model instance by name."""
        if model_name in self._model_cache:
            return self._model_cache[model_name]

        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} is not supported")

        model_info = self.SUPPORTED_MODELS[model_name]
        provider = model_info["provider"]

        if provider == "openai":
            model = OpenAIModel(model_name, api_key=self.openai_key)
        elif provider == "anthropic":
            model = AnthropicModel(model_name, api_key=self.anthropic_key)
        elif provider == "gemini":
            model = GeminiModel(model_name)
        else:
            raise ValueError(f"Unknown provider: {provider}")

        self._model_cache[model_name] = model
        logger.info(f"Initialized model: {model_name}")
        return model

    def get_context_window(self, model_name: str) -> int:
        """Get the context window size for a model."""
        if model_name in self.SUPPORTED_MODELS:
            return self.SUPPORTED_MODELS[model_name]["context_window"]
        return 4096

    def list_models(self, provider: Optional[str] = None) -> list[str]:
        """List available models, optionally filtered by provider."""
        if provider:
            return [
                name
                for name, info in self.SUPPORTED_MODELS.items()
                if info["provider"] == provider
            ]
        return list(self.SUPPORTED_MODELS.keys())

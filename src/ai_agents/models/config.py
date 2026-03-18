"""Configuration management for AI agents."""

import os
from typing import Optional

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class ModelConfig(BaseModel):
    """Configuration for AI models."""

    provider: str = Field(..., pattern="^(openai|anthropic)$")
    model_name: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1, le=100000)
    timeout: int = Field(default=30, ge=1, le=300)


class AgentConfig(BaseModel):
    """Configuration for the agent system."""

    openai_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )
    default_model: str = Field(default="gpt-4o")
    fallback_model: str = Field(default="claude-3-5-sonnet-20241022")
    max_retries: int = Field(default=3, ge=1, le=10)
    log_level: str = Field(default="INFO")

    def get_model_config(self, model_name: Optional[str] = None) -> ModelConfig:
        """Get model configuration for a specific model."""
        model = model_name or self.default_model

        if model.startswith("gpt"):
            return ModelConfig(provider="openai", model_name=model)
        elif model.startswith("claude"):
            return ModelConfig(provider="anthropic", model_name=model)
        else:
            raise ValueError(f"Unknown model: {model}")


def get_config() -> AgentConfig:
    """Get the agent configuration."""
    return AgentConfig()

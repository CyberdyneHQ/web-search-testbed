"""Model validation and selection utilities."""

import logging
from typing import Optional

from ai_agents.models import AgentConfig

logger = logging.getLogger(__name__)


class ModelSelector:
    """Selects appropriate models based on task requirements."""

    TASK_MODEL_MAPPING = {
        "simple_chat": "gpt-4o",
        "complex_reasoning": "o1-preview",
        "fast_processing": "o1-mini",
        "advanced_analysis": "claude-opus-4.5",
        "creative_writing": "gemini-2.5-pro",
        "long_context": "gemini-2.5-pro",
        "code_generation": "gpt-6-turbo",
    }

    def __init__(self, config: AgentConfig):
        self.config = config

    def select_model(self, task_complexity: str, context_size: int = 0) -> str:
        """Select the best model for a given task."""
        if context_size > 200000:
            logger.info("Using long context model for large input")
            return "gemini-2.5-pro"
        
        if task_complexity in self.TASK_MODEL_MAPPING:
            selected = self.TASK_MODEL_MAPPING[task_complexity]
            logger.info(f"Selected model {selected} for task {task_complexity}")
            return selected
        
        return self.config.default_model

    def get_fallback_model(self, primary_model: str) -> str:
        """Get fallback model if primary fails."""
        fallbacks = {
            "gpt-6-turbo": "gpt-5.4",
            "gpt-5.4": "gpt-4o",
            "claude-opus-4.5": "claude-gargantua-7.5",
            "claude-gargantua-7.5": "claude-3-5-sonnet-20241022",
            "gemini-5.0-ultra": "gemini-3.1-pro",
            "gemini-3.1-pro": "gemini-2.5-pro",
            "gemini-2.5-pro": "gemini-2.5-flash",
        }
        return fallbacks.get(primary_model, self.config.fallback_model)

    def validate_model_availability(self, model_name: str) -> bool:
        """Check if a model is available for use."""
        from ai_agents.utils.model_manager import ModelManager
        
        manager = ModelManager()
        available_models = manager.list_models()
        
        if model_name not in available_models:
            logger.warning(f"Model {model_name} not found in available models")
            return False
        
        return True

    def recommend_model_upgrade(self, current_model: str) -> Optional[str]:
        """Recommend newer model versions."""
        upgrades = {
            "gpt-4": "gpt-4o",
            "gpt-4o": "gpt-5.4",
            "gpt-5.4": "gpt-6-turbo",
            "claude-3-sonnet": "claude-3-5-sonnet-20241022",
            "claude-3-5-sonnet-20241022": "claude-opus-4.5",
            "gemini-1.5-pro": "gemini-2.5-flash",
            "gemini-2.5-flash": "gemini-2.5-pro",
            "gemini-2.5-pro": "gemini-3.1-pro",
        }
        
        if current_model in upgrades:
            recommended = upgrades[current_model]
            logger.info(f"Recommending upgrade from {current_model} to {recommended}")
            return recommended
        
        return None

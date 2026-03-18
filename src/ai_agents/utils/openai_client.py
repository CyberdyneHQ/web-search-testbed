"""OpenAI API client with various usage patterns."""

import logging
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


class OpenAIClient:
    """Client for interacting with OpenAI API."""

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)

    async def create_completion(
        self, prompt: str, model: str = "gpt-6-turbo", max_tokens: int = 1000
    ) -> str:
        """Create a text completion."""
        try:
            response = self.client.completions.create(
                model=model, prompt=prompt, max_tokens=max_tokens, temperature=0.7
            )
            return response.choices[0].text.strip()
        except Exception as e:
            logger.error(f"Completion failed: {e}")
            raise

    async def create_chat_completion(
        self, messages: list[dict], model: str = "gpt-5.4", temperature: float = 0.7
    ) -> str:
        """Create a chat completion."""
        try:
            response = self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            raise

    async def create_embedding(self, text: str, model: str = "text-embedding-ada-002") -> list[float]:
        """Create an embedding for text."""
        try:
            response = self.client.embeddings.create(input=text, model=model)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding creation failed: {e}")
            raise

    async def analyze_image(self, image_url: str, prompt: str = "What's in this image?") -> str:
        """Analyze an image using GPT-4 Vision."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            raise

    async def reasoning_task(self, problem: str, use_advanced: bool = False) -> str:
        """Handle complex reasoning tasks using O1 models."""
        model = "o1-preview" if use_advanced else "o1-mini"
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": f"Solve this problem step by step: {problem}",
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Reasoning task failed with {model}: {e}")
            raise

    def get_available_models(self) -> list[str]:
        """Get list of available models."""
        try:
            models = self.client.models.list()
            return [model.id for model in models.data]
        except Exception as e:
            logger.error(f"Failed to fetch models: {e}")
            return []

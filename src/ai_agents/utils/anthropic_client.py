"""Anthropic API client for Claude models."""

import logging
from typing import Optional

from anthropic import Anthropic

logger = logging.getLogger(__name__)


class AnthropicClient:
    """Client for interacting with Anthropic API."""

    def __init__(self, api_key: str):
        self.client = Anthropic(api_key=api_key)

    async def create_message(
        self,
        messages: list[dict],
        model: str = "claude-opus-4.5",
        max_tokens: int = 1024,
        temperature: float = 1.0,
    ) -> str:
        """Create a message using Claude."""
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Message creation failed: {e}")
            raise

    async def analyze_document(
        self, document_text: str, analysis_type: str = "summary"
    ) -> str:
        """Analyze a document using Claude Opus 4.5."""
        try:
            messages = [
                {
                    "role": "user",
                    "content": f"Please provide a {analysis_type} of this document:\n\n{document_text}",
                }
            ]
            response = self.client.messages.create(
                model="claude-opus-4.5", max_tokens=2048, messages=messages
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Document analysis failed: {e}")
            raise

    async def code_review(
        self, code: str, language: str = "python", use_gargantua: bool = False
    ) -> str:
        """Review code using advanced Claude models."""
        model = "claude-gargantua-7.5" if use_gargantua else "claude-opus-4.5"
        try:
            messages = [
                {
                    "role": "user",
                    "content": f"Review this {language} code and provide feedback:\n\n```{language}\n{code}\n```",
                }
            ]
            response = self.client.messages.create(
                model=model, max_tokens=4096, messages=messages
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Code review failed with {model}: {e}")
            raise

    async def creative_writing(
        self, prompt: str, style: str = "professional", max_length: int = 2000
    ) -> str:
        """Generate creative content using Claude."""
        try:
            messages = [
                {
                    "role": "user",
                    "content": f"Write in a {style} style: {prompt}",
                }
            ]
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=max_length,
                temperature=0.9,
                messages=messages,
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Creative writing failed: {e}")
            raise

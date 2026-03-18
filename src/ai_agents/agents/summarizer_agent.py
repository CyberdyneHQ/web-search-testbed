"""Summarizer agent for text summarization."""

import logging
from typing import Optional

from pydantic_ai import Agent
from pydantic_ai.models.gemini import GeminiModel

from ai_agents.models import AgentConfig

logger = logging.getLogger(__name__)


class SummarizerAgent:
    """Agent for summarizing text content."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.model = GeminiModel("gemini-2.5-pro", api_key=config.openai_api_key)
        self.agent = Agent(
            model=self.model,
            system_prompt="You are an expert at creating concise, informative summaries. Focus on key points and maintain clarity.",
        )

    async def summarize(
        self, text: str, max_length: Optional[int] = None, style: str = "bullet_points"
    ) -> str:
        """Summarize the given text."""
        logger.info(f"Summarizing text of length {len(text)}")

        style_instructions = {
            "bullet_points": "Provide a summary in bullet point format.",
            "paragraph": "Provide a summary as a single cohesive paragraph.",
            "brief": "Provide a very brief one-sentence summary.",
        }

        instruction = style_instructions.get(style, style_instructions["bullet_points"])
        length_constraint = f"Keep it under {max_length} words." if max_length else ""

        prompt = f"""
        {instruction}
        {length_constraint}
        
        Text to summarize:
        {text}
        """

        try:
            result = await self.agent.run(prompt)
            return str(result.output)
        except Exception as e:
            logger.error(f"Error in summarization: {e}")
            raise

    async def extract_key_points(self, text: str, num_points: int = 5) -> list[str]:
        """Extract key points from text."""
        logger.info(f"Extracting {num_points} key points")

        prompt = f"""
        Extract the {num_points} most important key points from the following text.
        Return each point on a new line, numbered.
        
        Text:
        {text}
        """

        try:
            result = await self.agent.run(prompt)
            output = str(result.output)
            points = [
                line.strip()
                for line in output.split("\n")
                if line.strip() and any(c.isdigit() for c in line[:3])
            ]
            return points[:num_points]
        except Exception as e:
            logger.error(f"Error extracting key points: {e}")
            raise

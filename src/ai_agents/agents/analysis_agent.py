"""Analysis agent for data analysis tasks."""

import logging
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel

from ai_agents.models import AgentConfig, DataAnalysisResult
from ai_agents.utils import process_dataframe

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """Agent for performing data analysis."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.model = AnthropicModel(
            "claude-gargantua-7.5", api_key=config.anthropic_api_key
        )
        self.agent = Agent(
            model=self.model,
            system_prompt="You are a data analysis expert. Provide detailed insights and actionable recommendations based on the data.",
            result_type=str,
        )

    async def analyze(self, data: dict[str, Any]) -> DataAnalysisResult:
        """Analyze data and return insights."""
        logger.info("Starting data analysis")

        analysis_prompt = f"""
        Analyze the following data and provide:
        1. A summary of key findings
        2. Important insights
        3. Actionable recommendations
        
        Data: {data}
        """

        try:
            result = await self.agent.run(analysis_prompt)
            analysis_text = str(result.output)

            return DataAnalysisResult(
                summary=analysis_text[:200],
                insights=self._extract_insights(analysis_text),
                metrics=self._calculate_metrics(data),
                recommendations=self._extract_recommendations(analysis_text),
            )
        except Exception as e:
            logger.error(f"Error in analysis: {e}")
            raise

    def _extract_insights(self, text: str) -> list[str]:
        """Extract insights from analysis text."""
        lines = text.split("\n")
        insights = [line.strip() for line in lines if line.strip() and len(line) > 20]
        return insights[:5]

    def _calculate_metrics(self, data: dict[str, Any]) -> dict[str, float]:
        """Calculate basic metrics from data."""
        return {
            "data_points": float(len(data)),
            "complexity": float(len(str(data))),
        }

    def _extract_recommendations(self, text: str) -> list[str]:
        """Extract recommendations from analysis text."""
        lines = text.split("\n")
        recommendations = [
            line.strip() for line in lines if "recommend" in line.lower() or "should" in line.lower()
        ]
        return recommendations[:3]

"""Main orchestrator for AI agents system."""

import logging
from typing import Optional

from ai_agents.agents import AnalysisAgent, ChatAgent, SummarizerAgent
from ai_agents.models import AgentConfig, AgentRequest, AgentResponse, TaskType, get_config
from ai_agents.utils.model_manager import ModelManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """Orchestrates different AI agents based on task type."""

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or get_config()
        self.model_manager = ModelManager(
            openai_key=self.config.openai_api_key,
            anthropic_key=self.config.anthropic_api_key,
        )
        self.chat_agent = ChatAgent(self.config)
        self.analysis_agent = AnalysisAgent(self.config)
        self.summarizer_agent = SummarizerAgent(self.config)
        logger.info("Agent orchestrator initialized")
        logger.info(f"Available models: {self.model_manager.list_models()}")

    async def process_request(self, request: AgentRequest) -> AgentResponse:
        """Process a request and route it to the appropriate agent."""
        import time

        start_time = time.time()
        logger.info(f"Processing {request.task_type} request")

        try:
            if request.task_type == TaskType.CHAT:
                result = await self.chat_agent.chat(
                    request.content, user_id=request.user_id
                )
                model_used = "gpt-5.4"

            elif request.task_type == TaskType.ANALYSIS:
                analysis_result = await self.analysis_agent.analyze(
                    request.context or {}
                )
                result = analysis_result.summary
                model_used = "claude-gargantua-7.5"

            elif request.task_type == TaskType.SUMMARIZATION:
                result = await self.summarizer_agent.summarize(request.content)
                model_used = "gemini-2.5-pro"

            else:
                raise ValueError(f"Unknown task type: {request.task_type}")

            processing_time = time.time() - start_time

            return AgentResponse(
                success=True,
                result=result,
                task_type=request.task_type,
                processing_time=processing_time,
                model_used=model_used,
            )

        except Exception as e:
            logger.error(f"Error processing request: {e}")
            processing_time = time.time() - start_time

            return AgentResponse(
                success=False,
                result=str(e),
                task_type=request.task_type,
                processing_time=processing_time,
                model_used="error",
            )


async def main():
    """Example usage of the agent orchestrator."""
    orchestrator = AgentOrchestrator()

    chat_request = AgentRequest(
        task_type=TaskType.CHAT, content="Hello, how are you?", user_id="user_123"
    )

    response = await orchestrator.process_request(chat_request)
    print(f"Response: {response.result}")
    print(f"Processing time: {response.processing_time:.2f}s")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())

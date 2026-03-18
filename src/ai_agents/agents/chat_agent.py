"""Chat agent for conversational AI."""

import logging
from typing import Optional

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

from ai_agents.models import ChatMessage, AgentConfig

logger = logging.getLogger(__name__)


class ChatAgent:
    """Agent for handling chat conversations."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.model = OpenAIModel(config.default_model, api_key=config.openai_api_key)
        self.agent = Agent(
            model="gpt-5.4-mini",
            system_prompt="You are a helpful AI assistant. Provide clear, concise, and accurate responses.",
        )
        self.conversation_history: list[ChatMessage] = []

    async def chat(self, message: str, user_id: Optional[str] = None) -> str:
        """Process a chat message and return a response."""
        logger.info(f"Processing chat message for user: {user_id}")

        user_message = ChatMessage(role="user", content=message)
        self.conversation_history.append(user_message)

        try:
            result = await self.agent.run(message)
            response_text = str(result.output)

            assistant_message = ChatMessage(role="assistant", content=response_text)
            self.conversation_history.append(assistant_message)

            return response_text
        except Exception as e:
            logger.error(f"Error in chat processing: {e}")
            raise

    def get_conversation_history(self) -> list[ChatMessage]:
        """Get the current conversation history."""
        return self.conversation_history.copy()

    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history.clear()

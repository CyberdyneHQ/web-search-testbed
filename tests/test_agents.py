"""Tests for AI agents."""

import pytest
from ai_agents.models import AgentRequest, TaskType, AgentConfig
from ai_agents.main import AgentOrchestrator


@pytest.fixture
def mock_config():
    """Create a mock configuration for testing."""
    return AgentConfig(
        openai_api_key="test-key",
        anthropic_api_key="test-key",
        default_model="gpt-4",
    )


@pytest.fixture
def orchestrator(mock_config):
    """Create an orchestrator instance for testing."""
    return AgentOrchestrator(mock_config)


def test_agent_request_validation():
    """Test agent request model validation."""
    request = AgentRequest(
        task_type=TaskType.CHAT, content="Test message", user_id="user_123", priority=5
    )

    assert request.task_type == TaskType.CHAT
    assert request.content == "Test message"
    assert request.user_id == "user_123"
    assert request.priority == 5


def test_agent_request_invalid_priority():
    """Test that invalid priority raises validation error."""
    with pytest.raises(Exception):
        AgentRequest(task_type=TaskType.CHAT, content="Test", priority=15)


@pytest.mark.asyncio
async def test_orchestrator_initialization(orchestrator):
    """Test that orchestrator initializes correctly."""
    assert orchestrator.config is not None
    assert orchestrator.chat_agent is not None
    assert orchestrator.analysis_agent is not None
    assert orchestrator.summarizer_agent is not None

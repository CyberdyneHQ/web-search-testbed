"""Pydantic models and schemas for AI agents."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Types of tasks that can be processed."""

    CHAT = "chat"
    ANALYSIS = "analysis"
    SUMMARIZATION = "summarization"
    DATA_PROCESSING = "data_processing"


class AgentRequest(BaseModel):
    """Request model for agent processing."""

    task_type: TaskType
    content: str = Field(..., min_length=1, max_length=10000)
    context: Optional[dict] = None
    user_id: Optional[str] = None
    priority: int = Field(default=5, ge=1, le=10)


class AgentResponse(BaseModel):
    """Response model from agent processing."""

    success: bool
    result: str
    task_type: TaskType
    processing_time: float
    model_used: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Optional[dict] = None


class DataAnalysisResult(BaseModel):
    """Result from data analysis."""

    summary: str
    insights: list[str]
    metrics: dict[str, float]
    recommendations: list[str]


class ChatMessage(BaseModel):
    """Chat message model."""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

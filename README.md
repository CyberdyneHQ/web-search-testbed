# AI Agents System

A modern AI agents system built with Pydantic AI, supporting multiple LLM providers.

## Features

- Multi-agent architecture with specialized agents
- Support for OpenAI and Anthropic models
- Pydantic-based type safety and validation
- Data processing and analysis capabilities
- Async-first design

## Setup

```bash
# Install dependencies
pip install -e .

# Install dev dependencies
pip install -e ".[dev]"

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

## Usage

```python
from ai_agents.main import AgentOrchestrator

orchestrator = AgentOrchestrator()
result = await orchestrator.process_request("Analyze this data...")
```

## Architecture

- `agents/`: Specialized AI agents (chat, analysis, summarizer)
- `models/`: Pydantic models and configuration
- `utils/`: Utility functions for data processing and API clients

## Development

```bash
# Run tests
pytest

# Format code
black .
ruff check .
```

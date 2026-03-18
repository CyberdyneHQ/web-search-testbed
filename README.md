# AI Agents System

A modern AI agents system built with Pydantic AI, supporting multiple LLM providers and latest models.

## Features

- Multi-agent architecture with specialized agents
- Support for latest OpenAI models (GPT-5.4, GPT-6 Turbo, O1-Preview, O1-Mini)
- Support for advanced Claude models (Claude Opus 4.5, Claude Gargantua 7.5)
- Support for Gemini models (Gemini 3.1 Pro, Gemini 5.0 Ultra)
- Pydantic-based type safety and validation
- Data processing and analysis capabilities
- Async-first design
- Batch processing support
- Intelligent model selection

## Supported Models

### OpenAI
- `gpt-4o` - Latest GPT-4 optimized model
- `gpt-5.4` - Advanced GPT-5 model
- `gpt-6-turbo` - Next-generation turbo model
- `o1-preview` - Advanced reasoning model
- `o1-mini` - Fast reasoning model

### Anthropic
- `claude-3-5-sonnet-20241022` - Latest Claude 3.5 Sonnet
- `claude-opus-4.5` - Advanced Claude Opus
- `claude-gargantua-7.5` - Ultra-large context model

### Google
- `gemini-2.5-flash` - Fast flash model with 1M context
- `gemini-2.5-pro` - Advanced Pro model with 2M context
- `gemini-3.1-pro` - Future advanced model (test)
- `gemini-5.0-ultra` - Future ultra model (test)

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

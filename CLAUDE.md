# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AutoData-Agent is a Python-based conversational AI agent that guides users through a 4-phase data synthesis workflow, powered by the Anthropic Claude API and backed by the Datatoolpack processing service.

## Commands

### Setup
```bash
pip install -r requirements.txt
cp .env.example .env  # then fill in ANTHROPIC_API_KEY and BACKEND_BASE_URL
```

### Run
```bash
# CLI interface
python scripts/run_agent.py

# Web interface (localhost:5001)
python interfaces/web/run_web.py
```

### Test
```bash
python -m pytest tests/
python -m pytest --cov=agent tests/
python -m pytest interfaces/web/test_web.py -v
python interfaces/web/verify_setup.py  # environment sanity check
```

### Code quality
```bash
black .
flake8 agent/
mypy agent/
```

## Architecture

The agent follows a **4-phase state machine** orchestrated by `ConversationManager` (`agent/core/conversation_manager.py`):

| Phase | Name | Purpose |
|-------|------|---------|
| 1 | DISCOVERY | Dataset upload, analysis, data quality checks |
| 2 | CONFIGURATION | Conversational parameter collection + readiness validation |
| 3 | MONITORING | Job submission to backend, real-time progress tracking |
| 4 | RESULTS | Result retrieval, interpretation, next steps guidance |

### Core Components

- **`agent/main.py`** — `DataSynthesisAgent` class; entry point for interactive sessions
- **`agent/core/conversation_manager.py`** — Orchestrates phases and `AgentPhase` enum; phase transitions are triggered by user commands ("ready", "validate") or automatically when requirements are met
- **`agent/core/readiness_judge.py`** — 4-layer configuration validator: (1) required params, (2) data consistency, (3) recommended params warnings, (4) LLM-powered semantic validation via Claude
- **`agent/core/parameter_collector.py`** — Priority system [1–5] for parameter collection:
  - Priority 1 (ALWAYS_ASK): blocking required params (e.g., `y_column`, `project_description`)
  - Priority 2 (MAY_ASK): context-dependent (e.g., `output_number`, `task_types`)
  - Priority 4 (IRRELEVANT_TO_USER): auto-handled (e.g., `session_id`, `file_path`)
  - Priority 5 (UNAVAILABLE): not yet implemented
- **`agent/llm/claude_client.py`** — Async wrapper around `AsyncAnthropic`; all Claude API calls are async
- **`agent/llm/prompt_manager.py`** — Phase-specific prompt templates
- **`agent/llm/conversation_context.py`** — Maintains message history (default: 10 turns max) and user experience level context
- **`agent/llm/response_parser.py`** — Structured extraction of insights from LLM free-text responses

### Interfaces

- **`interfaces/web/app.py`** (2,000+ lines) — Full Flask + Flask-SocketIO web application; real-time chat via WebSocket events (`user_message`, `agent_message`, `configuration_updated`, `dataset_loaded`)
- **`app.py`** (root) — Alternative full-featured Flask entry point

### Data Models (`models/`)

- `dataset.py` — `Dataset`, `DatasetInfo`, `ColumnInfo`, `DataType`
- `configuration.py` — `ProcessingConfiguration`, `ValidationResult`, `TaskType`
- `job.py` — Job submission/tracking
- `user.py` — `User`, `UserPreferences`, `UserContext`, `ExperienceLevel`

### Prompt Templates (`agent/prompts/`)

Each phase has its own prompt module: `discovery_prompts.py`, `configuration_prompts.py`, `monitoring_prompts.py`, `results_prompts.py`. System-level prompts are in `system_prompts.py`.

### Backend API Integration

The agent submits to and polls the Datatoolpack backend (configured via `BACKEND_BASE_URL`):
- `POST /validate-csv` — dataset validation
- `POST /process-data` — job submission
- `GET /progress/{session_id}` — status polling
- `POST /heartbeat/{session_id}` — keep-alive
- `GET /result/{session_id}` — result retrieval
- `POST /cancel/{session_id}` — cancellation

### Configuration

Agent behavior is controlled via `config/agent_config.yaml` (model settings, per-phase feature flags, validation rules, backend endpoints, user experience adaptations). Runtime secrets live in `.env` (`ANTHROPIC_API_KEY`, `AUTODATA_ACCESS_CODE`, etc.).

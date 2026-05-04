# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AutoData-Agent is a Python-based conversational AI agent that guides users through a 4-phase data synthesis workflow, powered by the Anthropic Claude API and backed by the Datatoolpack processing service.

## Commands

### Setup
```bash
pip install -r requirements.txt
# Create .env from the variables listed below (no .env.example exists in the repo)
```

Required `.env` variables:
```
ANTHROPIC_API_KEY=sk-ant-...
BACKEND_BASE_URL=https://autodata.datatoolpack.com
AUTODATA_ACCESS_CODE=...
```

Optional `.env` overrides:
```
CLAUDE_MODEL=claude-sonnet-4-6        # current; default hardcoded as claude-sonnet-4-20250514
CLAUDE_MAX_TOKENS=4096
CLAUDE_TEMPERATURE=0.7
WEB_HOST=0.0.0.0
WEB_PORT=5001
SECRET_KEY=your-secret-key
UPLOAD_FOLDER=interfaces/web/uploads
```

### Run
```bash
# CLI interface
python scripts/run_agent.py

# Web interface (localhost:5001)
python interfaces/web/run_web.py
```

Note: `interfaces/web/run_web.py` changes its working directory to `interfaces/web/` before importing, so it loads `interfaces/web/app.py` rather than root `app.py`.

### Docker
```bash
docker build -t autodata-agent .
docker run -p 8000:8000 --env-file .env autodata-agent
```

Note: The Dockerfile runs gunicorn with a threading worker on port **8000** (not 5001). Gunicorn is invoked as `gunicorn -w 1 --threads 4 --bind 0.0.0.0:8000 --timeout 600 interfaces.web.app:app`. The eventlet worker class was removed when `async_mode` was switched to `'threading'` in `interfaces/web/app.py`.

### Test
```bash
python -m pytest interfaces/web/test_web.py -v
python -m pytest interfaces/web/test_web.py::test_function_name -v  # single test
python interfaces/web/verify_setup.py   # environment sanity check
python interfaces/web/success_test.py  # quick integration smoke test
```

### Code quality
`black`, `flake8`, and `mypy` are **not in `requirements.txt`** — install them separately before use:
```bash
pip install black flake8 mypy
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

Phase transitions are triggered by user commands ("ready", "validate") **or** automatically via `check_and_transition_phase()` when all conditions are met:
- DISCOVERY → CONFIGURATION: dataset loaded
- CONFIGURATION → MONITORING: ConfigurationFlow complete
- MONITORING → RESULTS: backend job done

Phase isolation is strict — `handle_user_input()` routes to dedicated handlers per phase with no cross-phase logic.

### Core Components

- **`agent/main.py`** — `DataSynthesisAgent` class; entry point for interactive sessions; all Claude API calls are `async/await` throughout
- **`agent/core/conversation_manager.py`** — Orchestrates phases and `AgentPhase` enum; `handle_user_input()` accepts a `stream_callback` parameter that installs a token-by-token streaming callback on the Claude client for the duration of the call
- **`agent/core/configuration_flow.py`** — Sequential one-question-at-a-time config collection implemented as a **13-state machine**: `PRESET_PROFILE` → `TARGET_COLUMN` (multi-select) → `TASK_TYPE` (loops per column for multi-target) → `OUTPUT_SIZE` → `EXCLUDED_COLUMNS` → `MEDIA_FILES` (conditional, skipped when no media detected) → `COMPLETION_VALIDATION` → `ANOMALY_DETECTION` → `TOOL_SELECTOR` → `ADVANCED_OPTIONS` → `INSTRUCTIONS` → `VALIDATION` → `COMPLETE`; defines 14 anomaly operations across 3 groups (basic/additional/advanced) and 4 named `PRESET_PROFILES`: `classification_quickstart`, `regression_quickstart`, `anomaly_focus`, `data_cleaning_only` — each mapping to tool + anomaly presets. **Note**: preset dicts contain the key `dsm_similariyP` (typo for `dsm_similarity`) — this matches the actual backend parameter name and must not be "fixed"
- **`agent/core/readiness_judge.py`** — 4-layer configuration validator: (1) required params, (2) data consistency, (3) recommended params warnings, (4) LLM-powered semantic validation via Claude
- **`agent/core/parameter_collector.py`** — Priority system [1–5] for parameter collection:
  - Priority 1 (ALWAYS_ASK): `y_column`, `excluded_columns`, `project_description`, `mdh_mode`, audio/image modes
  - Priority 2 (MAY_ASK): `output_number`, `task_types`, `text_mode`, tool selections, anomaly detection
  - Priority 3 (CONSIDER_IF_MENTIONED): defaults set if not explicitly mentioned (e.g., `anomaly_percentage_cleaning`)
  - Priority 4 (IRRELEVANT_TO_USER): auto-handled (`session_id`, `file_path`)
  - Priority 5 (UNAVAILABLE): not yet implemented
- **`agent/llm/claude_client.py`** — Async wrapper around `AsyncAnthropic`; model `claude-sonnet-4-20250514` (hardcoded default, override via `CLAUDE_MODEL`), max tokens 4096, temperature 0.7; streaming via `_stream_callback` field + `client.messages.stream()`; `analyze_data_structure()` uses tool-use to return structured dataset insights during DISCOVERY (target candidates, quality notes, warnings); `count_tokens()` uses Claude's native token counter with a char-approximation fallback
- **`agent/llm/prompt_manager.py`** — Phase-specific prompt templates
- **`agent/llm/conversation_context.py`** — Maintains message history (default: 10 turns max) and user experience level context
- **`agent/llm/response_parser.py`** — Structured extraction of insights from LLM free-text via regex + JSON parsing; fragile if Claude response format changes

### Interfaces

- **`interfaces/web/app.py`** — Active Flask + Flask-SocketIO web application; owns backend job submission logic; **do not add new features to `app.py` (root)**, which is a legacy entry point. CORS allowed origins are hardcoded to `["http://localhost:5001", "http://127.0.0.1:5001"]` — update this if deploying to a non-localhost domain
- **`app.py`** (root) — Legacy Flask entry point; do not add features here

### WebSocket Events (`interfaces/web/app.py`)

**Inbound** (client → server): `connect`, `disconnect`, `initialize_agent`, `user_message`, `button_click`, `multi_select_confirm`, `toggle_confirm`, `load_dataset`, `start_processing`, `check_progress`, `cancel_processing`, `request_download_links`

**Outbound** (server → client): `agent_message` (full text), `agent_message_chunk` (streaming token), `agent_message_done` (end of stream), `agent_message_with_buttons` (dict response with UI buttons), `agent_typing`, `configuration_updated`, `dataset_loaded`, `progress_update`, `processing_started`, `processing_complete`, `processing_cancelled`, `error`, `status`, `user_message_echo`, `download_links_available`

### Streaming Architecture

Token-by-token streaming is opt-in per call. `ConversationManager.handle_user_input(stream_callback=fn)` installs `fn` on `claude_client._stream_callback`; the Claude client calls it for each text chunk via `client.messages.stream()`. The web layer (`app.py`) emits `agent_message_chunk` per token and `agent_message_done` when complete. **ConfigurationFlow dict responses (those with UI buttons) never stream** — they are emitted as `agent_message_with_buttons` directly.

### Data Models (`models/`)

All models use Pydantic `BaseModel` with enums for constrained choices:
- `dataset.py` — `Dataset`, `DatasetInfo`, `ColumnInfo`, `DataType`
- `configuration.py` — `ProcessingConfiguration`, `ValidationResult`, `TaskType`
- `job.py` — Job submission/tracking
- `user.py` — `User`, `UserPreferences`, `UserContext`, `ExperienceLevel`

### Prompt Templates (`agent/prompts/`)

Each phase has its own prompt module: `discovery_prompts.py`, `configuration_prompts.py`, `monitoring_prompts.py`, `results_prompts.py`. System-level prompts are in `system_prompts.py`.

### Backend API Integration

The agent submits to and polls the Datatoolpack backend (configured via `BACKEND_BASE_URL`):
- `POST /auth/login` — authenticate with access code
- `POST /validate-csv` — dataset validation
- `POST /process-data` — job submission
- `GET /progress/{session_id}` — status polling
- `POST /heartbeat/{session_id}` — keep-alive
- `GET /result/{session_id}` — result retrieval
- `POST /cancel/{session_id}` — cancellation

**Job submission is owned by `interfaces/web/app.py`**, not `ConversationManager`. The web layer detects the phase transition to MONITORING and calls `_trigger_backend_processing()`. A `_processing_triggered` flag on the manager prevents duplicate submissions if multiple messages arrive while in MONITORING phase.

Parameter names are converted at submission time (e.g., `yColumns` → `y_column`, `taskTypes` → `task_types`, `outputNumber` → `output_number`).

### Configuration Hierarchy

Settings cascade in this order (later overrides earlier):
1. Hardcoded defaults in Python (`agent/main.py`, `models/*.py`)
2. `config/agent_config.yaml` — feature flags per phase, validation thresholds, backend endpoints. Two flags exist in the yaml but are not yet wired to code: `phases.monitoring.enable_queue_position` and `phases.results.enable_retraining_offers`
3. `.env` — runtime secrets: `ANTHROPIC_API_KEY`, `BACKEND_BASE_URL`, `AUTODATA_ACCESS_CODE`
4. `User.context.preferences` — per-session `ExperienceLevel` and UI preferences
5. `ConversationManager.collected_parameters` — in-memory per-session; **lost on server restart**

After each user message, `configuration_updated` is always emitted with current collected parameters so the right-side panel stays in sync. When `is_ready` is `true` in that payload, the frontend enables the "Ready" button.

### Notes

- `progress_monitoring_enhancement.py` (root) is a standalone draft module for threading-based monitoring — **not yet integrated** into `app.py`, which has its own progress monitoring at `start_progress_monitor()`. Similarly, `frontend_progress_enhancement.js` (root) is a standalone draft for enhanced frontend progress display — also not yet integrated.
- `interfaces/web/uploads/` and `interfaces/web/results/` are untracked runtime directories that should both be in `.gitignore`. The web app accepts `.csv`, `.xlsx`, `.xls`, `.json`, and `.parquet` uploads (16 MB limit). `.gitignore` has `*.pyc` but `__pycache__/` directories were committed before that rule was added, so they still appear as tracked modifications — run `git rm -r --cached agent/**/__pycache__ agent/llm/__pycache__` to untrack them.
- `requirements.txt` bundles many packages unused by this project (chromadb, langgraph, langchain, openai, streamlit, kubernetes, etc.) and has duplicate entries for Flask/Flask-SocketIO/Werkzeug/Anthropic at the end (lines ~130–151). Safe to run but install is very heavy (~2 GB); trim if setting up a clean environment.
- Several directories exist but are empty stubs — not referenced by any code: `agent/integrations/`, `agent/phases/`, `agent/utils/`, `agent/validators/`, `interfaces/api/`, `interfaces/cli/`. Do not assume code lives there.
- `claude_client.py` exposes a `call_with_tool()` method for Claude tool-use. It **is** used in `ConfigurationFlow._parse_task_type_corrections()` (TASK_TYPE state) to enforce schema-validated enum correction of inferred task types. All other structured extraction is done by `response_parser.py` via regex/JSON parsing.
- `REPORT.md` (root) is a business/technical overview document intended for stakeholders, not development guidance — it describes the product value prop and summarises the architecture in plain language.
- `verify_setup.py` and `success_test.py` both reference `web_app.DEMO_MODE`, but this attribute is **not defined** in `interfaces/web/app.py` — these scripts will raise `AttributeError` if run as-is. Either define `DEMO_MODE = False` in `app.py` or skip those checks.

# AutoData-Agent

A conversational AI agent that guides users through a 4-phase data synthesis workflow, powered by Claude and backed by the Datatoolpack processing service. Available as both a CLI and a real-time web chat interface.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in required values
```

**CLI:**
```bash
python scripts/run_agent.py
```

**Web interface** (http://localhost:5001):
```bash
python interfaces/web/run_web.py
```

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Claude API key |
| `BACKEND_BASE_URL` | Yes | Datatoolpack backend base URL |
| `AUTODATA_ACCESS_CODE` | Yes | Backend access code |
| `CLAUDE_MODEL` | No | Defaults to `claude-sonnet-4-20250514` |
| `CLAUDE_MAX_TOKENS` | No | Defaults to `4096` |
| `CLAUDE_TEMPERATURE` | No | Defaults to `0.7` |
| `WEB_HOST` | No | Defaults to `0.0.0.0` |
| `WEB_PORT` | No | Defaults to `5001` |

## Workflow

The agent runs a 4-phase state machine. Transitions happen automatically when conditions are met, or can be triggered with user commands like "ready" or "validate".

### Phase 1 — Discovery
Upload a CSV dataset. The agent analyzes structure and data quality using Claude's tool-use API (guaranteed structured output), then recommends target columns and potential issues.

### Phase 2 — Configuration
A guided 13-step conversational flow collects processing parameters one question at a time:

1. **Preset profile** — quick-start presets (e.g., `classification_quickstart`, `regression_balanced`) that pre-fill tool and anomaly settings
2. **Target column(s)** — multi-select; loops task-type selection per column for multi-target jobs
3. **Output number** — synthetic row count
4. **Excluded columns**
5. **Media files** — conditional; shown only if image/audio columns detected
6. **MDH mode**
7. **Anomaly detection** — 14 operations across 3 groups: basic (currency, datetime, whitespace, etc.), additional (textual numeric, ordinal, spelling, etc.), advanced (phone extraction, email domain, special characters, etc.)
8. **Tool selector** — tool + output file format
9. **Advanced params**
10. **Instructions** — free-text prompt field
11. **Review + Validation** — 4-layer readiness check (required params → data consistency → recommended params → LLM semantic review)

The right-side panel updates in real time via `configuration_updated` events; the frontend "Ready" button activates when `is_ready: true`.

### Phase 3 — Monitoring
The web layer detects the transition to MONITORING and submits the job to the backend. Progress is polled and streamed to the client. A `_processing_triggered` flag prevents duplicate submissions.

### Phase 4 — Results
Retrieves results, interprets quality metrics, and guides next steps (retraining, inference workflows, download links).

## Web Interface

The web UI (`interfaces/web/app.py`) uses Flask + Flask-SocketIO. Agent responses stream token-by-token via WebSocket. Configuration-flow responses that include UI buttons are sent as a single event instead of streaming.

**Key WebSocket events:**

| Direction | Event | Purpose |
|---|---|---|
| → server | `user_message` | Chat message |
| → server | `button_click`, `multi_select_confirm`, `toggle_confirm` | Config UI interactions |
| → server | `load_dataset`, `start_processing`, `cancel_processing` | Workflow controls |
| → client | `agent_message_chunk` / `agent_message_done` | Streaming response |
| → client | `agent_message_with_buttons` | Config step with UI buttons |
| → client | `configuration_updated` | Right-panel sync after every message |
| → client | `progress_update`, `processing_complete` | Phase 3 status |
| → client | `download_links_available` | Phase 4 result links |

## Backend API

All job management calls go to `BACKEND_BASE_URL`:

```
POST /validate-csv          — dataset validation
POST /process-data          — job submission
GET  /progress/{session_id} — status polling
POST /heartbeat/{session_id}— keep-alive
GET  /result/{session_id}   — result retrieval
POST /cancel/{session_id}   — cancellation
```

Parameter names are converted at submission time: `yColumns → y_column`, `taskTypes → task_types`, `outputNumber → output_number`.

## User Experience Levels

The agent adapts its communication style via `ExperienceLevel` on `UserContext`:
- **Beginner** — plain language, detailed explanations
- **Intermediate** — moderate technical depth
- **Advanced** — concise, technical

## Testing

```bash
python -m pytest interfaces/web/test_web.py -v
python interfaces/web/verify_setup.py   # environment sanity check
```

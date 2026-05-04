# AutoData Agent — Technical & Business Overview

## What It Is

AutoData Agent is a conversational AI interface that guides users through Datatoolpack's data synthesis workflow. Instead of manually configuring a complex processing form, users chat with the agent — it asks the right questions, collects parameters, submits the job, and delivers results.

---

## Business Value

**Problem it solves:** Datatoolpack's data synthesis tool requires users to understand and fill a multi-parameter configuration form. Most users lack the domain knowledge to do this correctly, leading to misconfigured jobs, wasted compute, and poor output quality.

**Solution:** The agent acts as an intelligent intermediary — it asks one question at a time in plain language, infers context from the uploaded dataset, validates the configuration before submission, and monitors the job to completion.

**Key benefits:**

- **Reduces barrier to entry** — Users need no prior knowledge of synthetic data concepts, tool parameters, or the Datatoolpack platform. The agent explains options in context as they arise.

- **Prevents misconfiguration** — A 4-layer validation (required fields → data consistency → recommended settings → AI semantic check) runs before any job is submitted, catching errors that would otherwise waste processing time.

- **Speeds up expert workflows** — Preset profiles (`classification_quickstart`, `regression_balanced`, etc.) let experienced users skip the guided flow and go straight to job submission.

- **Handles complexity invisibly** — Configurations involve up to 14 anomaly detection operations, multi-target column selection, media file handling, and advanced parameter tuning. The agent surfaces only what's relevant to each user's dataset.

- **Reduces support overhead** — Guided, validated workflows mean fewer failed jobs and less back-and-forth with users over incorrect configurations.

**User journey:**
1. Upload a CSV file
2. Chat with the agent to configure the synthesis job
3. Job runs automatically on the Datatoolpack backend
4. Download results when ready

---

## Technical Architecture

### 4-Phase State Machine

The agent operates as a strict sequential state machine with no cross-phase logic:

| Phase | Purpose |
|-------|---------|
| **Discovery** | Dataset upload, column analysis, data quality checks |
| **Configuration** | Conversational parameter collection + validation |
| **Monitoring** | Job submission, real-time progress tracking |
| **Results** | Result retrieval and interpretation |

Transitions happen automatically when conditions are met (e.g., dataset loaded → move to Configuration) or on explicit user commands (`"ready"`, `"validate"`).

### Configuration Flow

A 13-step sequential flow collects all parameters one question at a time. The user sees one question (or button panel) per step; the agent advances only when that step is resolved.

| Step | Name | What it collects |
|------|------|-----------------|
| 1 | **Preset Profile** | Choose a quick-start preset or configure from scratch. Four presets (`classification_quickstart`, `regression_quickstart`, `anomaly_focus`, `data_cleaning_only`) pre-fill tool selection, anomaly ops, and advanced parameters — users can still adjust anything in later steps. |
| 2 | **Target Column(s)** | Multi-select: which column(s) the model should predict. Shows up to 12 columns as buttons; dataset columns outside the 12 can be typed in manually. |
| 3 | **Task Type** | For each selected target column, infer or confirm whether the task is classification or regression. Inferred automatically from column name and data type; shown as a confirmation that the user can correct. |
| 4 | **Output Size** | How many synthetic rows to generate. Agent recommends a default based on the original dataset size and suggests a sensible range. |
| 5 | **Excluded Columns** | Which columns to drop from synthesis (e.g., ID fields, free-text, leaky features). Agent pre-suggests likely candidates based on column names. Multi-select, or "none". |
| 6 | **Media Files** *(conditional)* | Skipped automatically when no image or audio columns are detected. When present, asks how to handle each media type (image mode, audio mode) with quality/speed tradeoffs. |
| 7 | **Dataset Completion & Validation** | Experimental, credit-consuming feature: fill missing cells (Completion) and/or verify existing values against external references (Validation). Default is Skip; enabling triggers a paid-feature confirmation flow. |
| 8 | **Anomaly Detection** | Enable/disable anomaly detection and select which of 14 operations to run, organised into three groups: Basic (currency, numeric range, datetime, whitespace, boolean), Additional (textual numeric, ordinal, spelling, unit standardisation, data type consistency), Advanced (phone extraction, email domain, special characters, temporal features). A "Recommended" shortcut enables the 8 most common operations. |
| 9 | **Tool Selector** | Toggle the six processing tools on/off (DTC, MDH, CDS, DSM, DSG, DOR) and then choose which tools produce a separate output CSV. Pre-filled if a preset was chosen. |
| 10 | **Advanced Options** | Four tunable parameters, each asked individually if the user opts in: Missing Data Handling strategy (mean/mode, predictive, drop, flag), Outlier Z-score threshold, Data Similarity threshold (near-duplicate detection), and Data Synthesis mode (Copula vs. GAN). Choosing "Use Defaults" skips the sub-questions entirely. |
| 11 | **Special Instructions** | Optional free-text field for any additional guidance to pass to the processing engine (e.g., domain context, constraints). Can be left blank. |
| 12 | **Validation (Review)** | Displays a full summary of every collected parameter and asks the user to confirm or go back. Runs the 4-layer readiness check at this point. |
| 13 | **Complete** | Terminal state — configuration is locked and the agent transitions to the Monitoring phase for job submission. |

If a preset was selected in step 1, steps 8, 9, and 10 still appear but open with the preset values pre-filled, so users can review or adjust rather than start from scratch.

### Intelligence Layer

- Powered by **Claude (claude-sonnet-4-20250514)** via the Anthropic API
- Each phase has dedicated prompt templates tailored to its context
- A 4-layer readiness validator checks: required params → data consistency → recommended params → LLM semantic validation
- Conversation history is maintained per session (10-turn window)

### Interface

- **Web UI:** Flask + Flask-SocketIO; real-time token-by-token streaming via WebSockets
- **CLI:** Available for direct terminal use
- UI button-driven interactions (multi-select, toggles) handled as structured WebSocket events — not streamed text

### Backend Integration

The agent is purely a UX/intelligence layer. All processing runs on the Datatoolpack backend:

```
POST /auth/login       — authentication
POST /validate-csv     — dataset validation
POST /process-data     — job submission
GET  /progress/{id}    — status polling
GET  /result/{id}      — result retrieval
POST /cancel/{id}      — cancellation
```

### Deployment

- Dockerized; configured via environment variables (`ANTHROPIC_API_KEY`, `BACKEND_BASE_URL`, `AUTODATA_ACCESS_CODE`)
- Stateless per session — configuration parameters live in memory and are submitted at job time

---

## Stack Summary

| Layer | Technology |
|-------|-----------|
| AI | Anthropic Claude API (async) |
| Backend | Datatoolpack REST API |
| Web server | Flask + Flask-SocketIO |
| Data models | Pydantic |
| Deployment | Docker |

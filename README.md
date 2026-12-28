# Gmail Triage Agent

A modular, safety-first **LangGraph** multi-agent workflow that reads unread Gmail messages, classifies them using a hybrid of deterministic rules, long-term memory, and an LLM, delivers a daily executive digest to **Telegram**, and gates every deletion behind dry-run mode and explicit human approval.

---

## Key Features

- **Hybrid Triage Pipeline:** Resolves obvious spam, promotions, social notifications, VIP senders, and protected keywords deterministically before invoking an LLM.
- **Provider-Agnostic LLM Layer:** Built on the official **OpenAI Python SDK**, working seamlessly with local **Ollama** models or hosted **OpenRouter** endpoints via `.env`.
- **Resilient Inference:** Exponential-backoff retries for transient API errors and an automatic **JSON self-repair loop** when Pydantic schema validation fails.
- **Human-in-the-Loop (HITL) Safety:** Uses LangGraph `interrupt()` with `MemorySaver` checkpointing. Approve or reject proposed Trash actions from the CLI or via **Telegram inline buttons**.
- **Adaptive Feedback Loop:** Rejecting a Trash proposal automatically persists that sender as `KEEP` in SQLite memory so future runs respect the override.
- **Local Observability:** 7-day rotating log file (`logs/agent.log`) capturing every node transition, email classification, LLM latency, token usage, and action outcome, paired with an immutable SQLite audit log.
- **Zero Permanent Deletes:** Defaults to `DRY_RUN=true` and only uses Gmail's `trash` API (`gmail.modify` scope).

---

## Architecture & Layer Dynamics

```mermaid
flowchart TD
    A["Connector: Gmail API / MockGmailClient"] --> B["Knowledge & Memory Layer"]
    B -->|"VIP, Label, or Memory Override"| D["Digest & Trash Proposal Builder"]
    B -->|"Ambiguous Email"| C["Classifier Agent (OpenAI SDK)"]
    C --> D
    D --> E["Summarizer Agent (OpenAI SDK)"]
    E --> F["Telegram Digest Delivery"]
    F --> G["Human-in-the-Loop Gate (LangGraph Interrupt)"]
    G -->|"Approve: CLI or Telegram"| H["Guardrailed EmailToolkit (safe_trash)"]
    G -->|"Reject"| I["Memory Feedback Loop (Save KEEP)"]
    H --> J["SQLite Audit Log & 7-Day Rotating Logs"]
    I --> J
```

### How the Layers Interact

1. **Ingestion (`connectors/gmail_client.py`):**
   Fetches unread messages matching `GMAIL_QUERY` (up to `MAX_EMAILS_PER_RUN`), extracts plain-text body excerpts, parses sender email/domain, and normalizes everything into typed `EmailMessage` objects. `MockGmailClient` implements the same `BaseGmailClient` interface for credential-free testing.
2. **Knowledge & Memory Resolution (`knowledge/rules_store.py`, `memory/store.py`):**
   Each email is evaluated **in strict priority order** before touching the LLM:
   1. **Explicit Protection (Rules):** Starred emails, `vip_senders`, `protected_domains`, and `protected_keywords` (`invoice`, `receipt`, `security alert`, etc.) are always marked `KEEP` (`confidence=1.0`).
   2. **Long-Term Memory Overrides:** Checks SQLite `sender_preferences` for prior user decisions (such as previously rejected trash proposals).
   3. **Deterministic Category Rules:** Gmail `SPAM`, `CATEGORY_PROMOTIONS`, `CATEGORY_SOCIAL`, and `blocked_domains` are routed directly as `TRASH` candidates.
   4. **Ambiguous Queue:** Anything unmatched proceeds to the `ClassifierAgent`.
3. **LLM Inference Layer (`llm/client.py`):**
   Wraps `openai.OpenAI` with two reliability mechanisms:
   - `chat_text()`: Retries transient failures with exponential backoff while logging attempt count, latency, and token usage.
   - `chat_json()`: Validates model output against Pydantic schemas and automatically feeds validation errors back to the model for self-repair (up to `max_repair_attempts`).
4. **Specialized Agents (`agents/classifier.py`, `agents/summarizer.py`):**
   - `ClassifierAgent` assigns `category`, `action`, `priority`, `confidence`, and `reason`. On unrecoverable error, it **fails safe** to `KEEP`.
   - `SummarizerAgent` produces a concise, Telegram-friendly digest grouped into *Action Required / Important*, *FYI / Newsletters*, and *Proposed Cleanup Summary*. On error, it falls back to a deterministic summary.
5. **Orchestration & Checkpointing (`workflow/graph.py`):**
   Compiles a LangGraph `StateGraph` backed by `MemorySaver` with `JsonPlusSerializer(allowed_msgpack_modules=...)` for strict serialization of domain models. Execution pauses cleanly at `approval_gate` via `interrupt()` until resumed with `Command(resume=...)`.
6. **Delivery & Approval (`connectors/telegram_client.py`):**
   Delivers the digest (auto-chunking messages over 4,000 characters). With `--telegram-approval`, sends inline **Approve Trash / Reject** buttons and polls Telegram `getUpdates` for the callback decision.
7. **Guardrailed Execution (`tools/email_tools.py`):**
   `EmailToolkit.safe_trash()` acts as the final defense layer: it independently re-checks `RulesStore.is_protected()`, honors `dry_run`, moves approved emails to Gmail Trash, and writes every outcome to SQLite `audit_log`.
8. **Feedback Loop (`workflow/graph.py` → `memory/store.py`):**
   Any proposed trash email that is **not** approved is automatically recorded in `sender_preferences` as `KEEP`, turning user review into durable memory for subsequent runs.
9. **Observability (`observability/logger.py`):**
   Streams real-time progress to the console and writes to `logs/agent.log` using `TimedRotatingFileHandler(when="midnight", backupCount=7)` for 7-day retention.

---

## Project Structure

```text
gmail_triage_agent/
├── config/
│   └── settings.py                 # Pydantic Settings loaded from .env
├── schemas/
│   └── models.py                   # Shared domain models and GraphState
├── connectors/
│   ├── gmail_client.py             # Gmail OAuth2 API + MockGmailClient
│   └── telegram_client.py          # Telegram Bot API + inline approval buttons
├── llm/
│   └── client.py                   # OpenAI SDK client with retry & JSON repair
├── knowledge/
│   └── rules_store.py              # JSON-backed VIP, domain, keyword, label rules
├── memory/
│   └── store.py                    # SQLite sender overrides & immutable audit log
├── tools/
│   └── email_tools.py              # Guardrailed EmailToolkit (safe_trash)
├── agents/
│   ├── classifier.py               # Structured email classification agent
│   └── summarizer.py               # Digest summarization agent
├── workflow/
│   └── graph.py                    # LangGraph StateGraph with HITL interrupt
├── observability/
│   └── logger.py                   # 7-day rotating log & console progress setup
├── scripts/
│   ├── run_daily.sh                # Wrapper script for scheduled runs
│   └── com.gmailtriage.agent.plist # macOS launchd daily schedule template
├── tests/
│   └── test_safety_and_memory.py   # Deterministic pytest unit tests
├── main.py                         # CLI entry point
└── pyproject.toml                  # Dependencies & setuptools discovery
```

---

## Integrations Setup

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure `.env`

Create a `.env` file in the project root:

```env
# OpenAI-compatible endpoint (Ollama or OpenRouter)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama
OLLAMA_MODEL=qwen3.8:9b
LLM_TEMPERATURE=0.1

# To use OpenRouter instead:
# OLLAMA_BASE_URL=https://openrouter.ai/api/v1
# OLLAMA_API_KEY=your_openrouter_api_key
# OLLAMA_MODEL=nvidia/...

# Safety & fetch settings
DRY_RUN=true
REQUIRE_APPROVAL=true
USE_MOCK_GMAIL=false
MAX_EMAILS_PER_RUN=50
GMAIL_QUERY=in:inbox is:unread

# Gmail OAuth2 files
GMAIL_CREDENTIALS_FILE=secrets/credentials.json
GMAIL_TOKEN_FILE=secrets/token.json

# Telegram Bot delivery
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# Local storage
DATA_DIR=data
SQLITE_DB_PATH=data/agent_memory.db
RULES_FILE=data/rules.json
```

### 3. Gmail API (OAuth2)

1. Create a project in [Google Cloud Console](https://console.cloud.google.com/) and enable the **Gmail API**.
2. Configure the **OAuth consent screen** (add your Gmail address under **Test users** while in Testing mode).
3. Create an **OAuth client ID** of type **Desktop app**, download the JSON, and save it to `secrets/credentials.json`.
4. Note: Refresh tokens issued in **Testing** mode expire after 7 days. Switch the consent screen to **In production** for uninterrupted daily runs (no verification is required for personal use).

### 4. Telegram Bot

1. Create a bot via `@BotFather` and copy the bot token to `TELEGRAM_BOT_TOKEN`.
2. Send a message to your bot and fetch your chat ID for `TELEGRAM_CHAT_ID`.

---

## Usage

Run safely with in-memory mock emails (no Gmail credentials required):

```bash
python main.py --mock
```

Run in dry-run mode against your real Gmail inbox (CLI approval):

```bash
python main.py
```

Run with Telegram inline **Approve Trash / Reject** buttons:

```bash
python main.py --telegram-approval
```

Execute approved Trash mutations against Gmail (disables dry-run):

```bash
python main.py --live
```

---

## Testing

Run the deterministic unit test suite (covers `RulesStore` protection, `safe_trash` guardrails, SQLite `MemoryStore`, and the `chat_json` self-repair loop):

```bash
pytest -v
```

---

## Daily Scheduling (macOS )

1. Ensure the wrapper script is executable:
   ```bash
   chmod +x scripts/run_daily.sh
   ```
2. Install and load the daily agent (default: `08:30` local time):
   ```bash
   cp scripts/com.gmailtriage.agent.plist ~/Library/LaunchAgents/
   launchctl load ~/Library/LaunchAgents/com.gmailtriage.agent.plist
   ```
3. To enable live Trash execution on the schedule, add `--live` in `scripts/run_daily.sh` or set `DRY_RUN=false` in `.env`.

---

## Security Notes

Never commit `.env`, `secrets/`, `logs/`, `data/*.db`, `*.egg-info/`, or `.DS_Store`. All sensitive and generated paths are excluded via `.gitignore`.

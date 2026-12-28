#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/jp/AI_Pravartak_writable/gmail_triage_agent"
VENV_PYTHON="/Users/jp/AI_Pravartak_writable/.venv/bin/python"

cd "$PROJECT_DIR"
"$VENV_PYTHON" main.py --telegram-approval

"""CLI entry point for running the modular Gmail triage LangGraph workflow."""

from __future__ import annotations

import argparse
import uuid
from typing import Any

from langgraph.types import Command

from agents import ClassifierAgent, SummarizerAgent
from config import get_settings
from connectors import BaseGmailClient, GmailClient, MockGmailClient, TelegramClient
from knowledge import RulesStore
from llm import OllamaOpenAIClient
from memory import MemoryStore
from observability import get_logger, setup_logging
from tools import EmailToolkit
from workflow import build_triage_graph


def _build_gmail_client(use_mock: bool, credentials_file: Any, token_file: Any) -> BaseGmailClient:
    if use_mock:
        return MockGmailClient()
    return GmailClient(credentials_file=credentials_file, token_file=token_file)


def run_triage(
    mock: bool = False,
    live: bool = False,
    auto_approve: bool = False,
    telegram_approval: bool = False,
) -> None:
    """Execute one triage run with optional interactive approval resume."""
    log_file = setup_logging()
    logger = get_logger("main")
    settings = get_settings()
    use_mock = mock or settings.use_mock_gmail
    dry_run = False if live else settings.dry_run
    run_id = str(uuid.uuid4())[:8]
    logger.info(
        "Run started | run_id=%s | mock=%s | dry_run=%s | model=%s | log_file=%s",
        run_id,
        use_mock,
        dry_run,
        settings.ollama_model,
        log_file,
    )

    gmail = _build_gmail_client(
        use_mock=use_mock,
        credentials_file=settings.gmail_credentials_file,
        token_file=settings.gmail_token_file,
    )
    telegram = TelegramClient(
        bot_token=settings.telegram_bot_token,
        chat_id=settings.telegram_chat_id,
    )
    llm = OllamaOpenAIClient(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
    )
    rules_store = RulesStore(settings.rules_file)
    memory_store = MemoryStore(settings.sqlite_db_path)
    classifier = ClassifierAgent(llm)
    summarizer = SummarizerAgent(llm)
    toolkit = EmailToolkit(gmail=gmail, rules_store=rules_store, memory_store=memory_store)

    graph = build_triage_graph(
        settings=settings,
        gmail=gmail,
        telegram=telegram,
        rules_store=rules_store,
        memory_store=memory_store,
        classifier=classifier,
        summarizer=summarizer,
        toolkit=toolkit,
    )

    config = {"configurable": {"thread_id": run_id}}
    result = graph.invoke({"run_id": run_id, "dry_run": dry_run}, config=config)

    digest = result.get("digest")
    if digest:
        mode = "DRY RUN" if dry_run else "LIVE"
        print(f"\n=== Gmail Triage Digest [{mode}] (run_id={run_id}) ===")
        print(digest.summary_markdown)
        print(f"\nTelegram delivered: {result.get('telegram_sent', False)}")

    interrupts = result.get("__interrupt__", [])
    if interrupts:
        payload = interrupts[0].value
        proposals = payload.get("proposals", [])
        print(f"\n--- Approval Gate ({len(proposals)} proposed trash actions) ---")
        for p in proposals:
            print(
                f"  - {p['message_id']} | {p['sender']} | {p['subject']} "
                f"({p['category']}, {p['confidence']:.0%}) — {p['reason']}"
            )

        if auto_approve:
            approved = True
        elif telegram_approval and telegram.is_configured:
            logger.info("Waiting for Telegram inline approval (run_id=%s)...", run_id)
            prompt = (
                f"Approve moving {len(proposals)} email(s) to Trash? "
                f"(run_id={run_id}, dry_run={dry_run})"
            )
            tg_decision = telegram.request_approval(run_id=run_id, prompt_text=prompt)
            approved = bool(tg_decision)
            logger.info("Telegram approval decision: %s", tg_decision)
        else:
            answer = input("\nApprove moving these emails to Trash? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes"}

        resumed = graph.invoke(
            Command(resume={"approved": approved}),
            config=config,
        )
        print("\n=== Execution Results ===")
        for item in resumed.get("execution_results", []):
            print(f"  - {item['message_id']}: {item['status']} ({item['detail']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gmail Triage Multi-Agent Workflow")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use sample in-memory emails instead of the live Gmail API.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Disable dry-run mode and allow approved emails to be moved to Trash.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve proposed actions (recommended only with dry-run).",
    )
    parser.add_argument(
        "--telegram-approval",
        action="store_true",
        help="Send inline Approve/Reject buttons to Telegram and wait for the response.",
    )
    args = parser.parse_args()
    run_triage(
        mock=args.mock,
        live=args.live,
        auto_approve=args.auto_approve,
        telegram_approval=args.telegram_approval,
    )


if __name__ == "__main__":
    main()

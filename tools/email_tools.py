"""Safe, auditable tool capabilities wrapping the Gmail connector."""

from __future__ import annotations

from typing import Any

from connectors.gmail_client import BaseGmailClient
from knowledge.rules_store import RulesStore
from memory.store import MemoryStore
from schemas.models import EmailMessage


class EmailToolkit:
    """Enforces safety guardrails (dry-run, VIP protection, audit logging)."""

    def __init__(
        self,
        gmail: BaseGmailClient,
        rules_store: RulesStore,
        memory_store: MemoryStore,
    ) -> None:
        self.gmail = gmail
        self.rules_store = rules_store
        self.memory_store = memory_store

    def safe_trash(
        self,
        run_id: str,
        email: EmailMessage,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Move an email to Trash only if it passes protection rules and dry-run is off."""
        if self.rules_store.is_protected(email):
            result = {
                "message_id": email.id,
                "status": "blocked_protected",
                "dry_run": dry_run,
                "detail": "Email is protected by VIP, starred, domain, or keyword rule.",
            }
            self.memory_store.log_action(
                run_id,
                email.id,
                email.sender_email,
                email.subject,
                action="trash",
                dry_run=dry_run,
                status=result["status"],
                detail=result["detail"],
            )
            return result

        if dry_run:
            result = {
                "message_id": email.id,
                "status": "simulated_trash",
                "dry_run": True,
                "detail": "Dry-run enabled; no Gmail mutation performed.",
            }
            self.memory_store.log_action(
                run_id,
                email.id,
                email.sender_email,
                email.subject,
                action="trash",
                dry_run=True,
                status=result["status"],
                detail=result["detail"],
            )
            return result

        self.gmail.trash_message(email.id)
        result = {
            "message_id": email.id,
            "status": "trashed",
            "dry_run": False,
            "detail": "Moved to Gmail Trash.",
        }
        self.memory_store.log_action(
            run_id,
            email.id,
            email.sender_email,
            email.subject,
            action="trash",
            dry_run=False,
            status=result["status"],
            detail=result["detail"],
        )
        return result

"""Gmail API OAuth2 connector and in-memory mock client for safe testing."""

from __future__ import annotations

import base64
import email.utils
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from schemas.models import EmailMessage

# Read-only + label/trash modification scope; avoids full permanent-delete access.
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def _parse_sender(raw_sender: str) -> tuple[str, str]:
    """Extract normalized email address and domain from a RFC 5322 From header."""
    _, addr = email.utils.parseaddr(raw_sender)
    addr = addr.strip().lower()
    domain = addr.split("@", 1)[1] if "@" in addr else ""
    return addr, domain


def _extract_plain_text(payload: dict[str, Any]) -> str:
    """Recursively extract the first text/plain body part from a Gmail payload."""
    mime_type = payload.get("mimeType", "")
    body_data = payload.get("body", {}).get("data")
    if mime_type == "text/plain" and body_data:
        return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")

    for part in payload.get("parts", []):
        text = _extract_plain_text(part)
        if text:
            return text
    return ""


class BaseGmailClient(ABC):
    """Abstract interface implemented by both live Gmail and mock connectors."""

    @abstractmethod
    def list_messages(self, query: str, max_results: int = 50) -> list[EmailMessage]:
        """Fetch normalized messages matching a Gmail search query."""

    @abstractmethod
    def trash_message(self, message_id: str) -> dict[str, Any]:
        """Move a message to Trash without permanently deleting it."""

    @abstractmethod
    def archive_message(self, message_id: str) -> dict[str, Any]:
        """Remove the INBOX label from a message."""

    @abstractmethod
    def untrash_message(self, message_id: str) -> dict[str, Any]:
        """Restore a message from Trash back to the inbox."""


class GmailClient(BaseGmailClient):
    """Live Gmail API connector authenticated via local OAuth2 tokens."""

    def __init__(self, credentials_file: Path, token_file: Path) -> None:
        self.credentials_file = credentials_file
        self.token_file = token_file
        self._service = self._build_service()

    def _build_service(self) -> Any:
        """Load cached OAuth2 credentials or run the interactive local flow."""
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds: Credentials | None = None
        if self.token_file.exists():
            creds = Credentials.from_authorized_user_file(
                str(self.token_file), GMAIL_SCOPES
            )

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not self.credentials_file.exists():
                    raise FileNotFoundError(
                        f"Gmail OAuth credentials not found at {self.credentials_file}. "
                        "Download credentials.json from Google Cloud Console or set "
                        "USE_MOCK_GMAIL=true for local dry-run testing."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self.credentials_file), GMAIL_SCOPES
                )
                creds = flow.run_local_server(port=0)

            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            self.token_file.write_text(creds.to_json(), encoding="utf-8")

        return build("gmail", "v1", credentials=creds, cache_discovery=False)

    def list_messages(self, query: str, max_results: int = 50) -> list[EmailMessage]:
        """Fetch and normalize messages matching the provided Gmail query."""
        response = (
            self._service.users()
            .messages()
            .list(userId="me", q=query, maxResults=max_results)
            .execute()
        )
        raw_items = response.get("messages", [])
        messages: list[EmailMessage] = []

        for item in raw_items:
            full = (
                self._service.users()
                .messages()
                .get(userId="me", id=item["id"], format="full")
                .execute()
            )
            payload = full.get("payload", {})
            headers = {
                h["name"].lower(): h["value"] for h in payload.get("headers", [])
            }
            raw_sender = headers.get("from", "Unknown <unknown@example.com>")
            sender_email, sender_domain = _parse_sender(raw_sender)
            labels = full.get("labelIds", [])
            body = _extract_plain_text(payload)[:4000]

            messages.append(
                EmailMessage(
                    id=full["id"],
                    thread_id=full.get("threadId", full["id"]),
                    sender=raw_sender,
                    sender_email=sender_email,
                    sender_domain=sender_domain,
                    subject=headers.get("subject", "(No Subject)"),
                    snippet=full.get("snippet", ""),
                    body=body,
                    labels=labels,
                    is_starred="STARRED" in labels,
                    received_at=headers.get("date", ""),
                )
            )
        return messages

    def trash_message(self, message_id: str) -> dict[str, Any]:
        """Move the specified message to Gmail Trash."""
        return (
            self._service.users()
            .messages()
            .trash(userId="me", id=message_id)
            .execute()
        )

    def archive_message(self, message_id: str) -> dict[str, Any]:
        """Archive the specified message by removing the INBOX label."""
        return (
            self._service.users()
            .messages()
            .modify(
                userId="me",
                id=message_id,
                body={"removeLabelIds": ["INBOX"]},
            )
            .execute()
        )

    def untrash_message(self, message_id: str) -> dict[str, Any]:
        """Restore a trashed message."""
        return (
            self._service.users()
            .messages()
            .untrash(userId="me", id=message_id)
            .execute()
        )


class MockGmailClient(BaseGmailClient):
    """Deterministic in-memory inbox for dry-run development and CI checks."""

    def __init__(self) -> None:
        self.trashed_ids: list[str] = []
        self.archived_ids: list[str] = []

    def list_messages(self, query: str, max_results: int = 50) -> list[EmailMessage]:
        """Return realistic sample messages spanning all triage categories."""
        samples = [
            EmailMessage(
                id="msg_001",
                thread_id="thr_001",
                sender="Cloud Billing <billing@aws.amazon.com>",
                sender_email="billing@aws.amazon.com",
                sender_domain="aws.amazon.com",
                subject="Your monthly invoice #2026-12 is ready",
                snippet="Amount due: $42.18. Auto-pay scheduled for Jan 3.",
                body="Your monthly cloud invoice is available for download. Amount due: $42.18.",
                labels=["INBOX", "UNREAD", "CATEGORY_UPDATES"],
                is_starred=False,
            ),
            EmailMessage(
                id="msg_002",
                thread_id="thr_002",
                sender="MegaDeals Store <deals@megadeals.shop>",
                sender_email="deals@megadeals.shop",
                sender_domain="megadeals.shop",
                subject="FLASH SALE: 70% off ends in 2 hours!",
                snippet="Don't miss out on huge savings across every aisle.",
                body="Shop now and save 70% before midnight.",
                labels=["INBOX", "UNREAD", "CATEGORY_PROMOTIONS"],
                is_starred=False,
            ),
            EmailMessage(
                id="msg_003",
                thread_id="thr_003",
                sender="LinkedIn <notifications-noreply@linkedin.com>",
                sender_email="notifications-noreply@linkedin.com",
                sender_domain="linkedin.com",
                subject="You appeared in 12 searches this week",
                snippet="See who viewed your profile and connect with peers.",
                body="Weekly profile summary from LinkedIn.",
                labels=["INBOX", "UNREAD", "CATEGORY_SOCIAL"],
                is_starred=False,
            ),
            EmailMessage(
                id="msg_004",
                thread_id="thr_004",
                sender="Alex Rivera <alex@company.com>",
                sender_email="alex@company.com",
                sender_domain="company.com",
                subject="Can you review the Q1 roadmap draft before Tuesday?",
                snippet="Added two sections on agent reliability and cost budgets.",
                body="Hi, please review the Q1 roadmap draft and leave comments before Tuesday noon.",
                labels=["INBOX", "UNREAD", "IMPORTANT"],
                is_starred=True,
            ),
            EmailMessage(
                id="msg_005",
                thread_id="thr_005",
                sender="AI Engineering Weekly <digest@aieweekly.dev>",
                sender_email="digest@aieweekly.dev",
                sender_domain="aieweekly.dev",
                subject="Issue #94: Stateful tool workflows and local models",
                snippet="Benchmarks for Qwen local inference and LangGraph patterns.",
                body="This week we cover LangGraph interrupts, SQLite checkpointing, and local 9B models.",
                labels=["INBOX", "UNREAD"],
                is_starred=False,
            ),
        ]
        return samples[:max_results]

    def trash_message(self, message_id: str) -> dict[str, Any]:
        """Record the message ID as trashed in memory."""
        self.trashed_ids.append(message_id)
        return {"id": message_id, "labelIds": ["TRASH"]}

    def archive_message(self, message_id: str) -> dict[str, Any]:
        """Record the message ID as archived in memory."""
        self.archived_ids.append(message_id)
        return {"id": message_id, "labelIds": []}

    def untrash_message(self, message_id: str) -> dict[str, Any]:
        """Remove the message ID from the in-memory trash list."""
        if message_id in self.trashed_ids:
            self.trashed_ids.remove(message_id)
        return {"id": message_id, "labelIds": ["INBOX"]}

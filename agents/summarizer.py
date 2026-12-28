"""LLM-powered daily digest summarizer formatted for Telegram delivery."""

from __future__ import annotations

from llm.client import OllamaOpenAIClient
from schemas.models import (
    DigestReport,
    EmailClassification,
    EmailMessage,
    RecommendedAction,
)

SUMMARIZER_SYSTEM_PROMPT = """You are an executive inbox assistant.
Write a concise, well-structured daily email digest in plain text / light Markdown
suitable for reading on Telegram.
Group items clearly into:
1. Action Required / Important
2. FYI / Newsletters
3. Proposed Cleanup Summary (count only; do not repeat spam bodies)

Keep it crisp, scannable, and under 2500 characters."""


class SummarizerAgent:
    """Produces a compact inbox digest from triaged emails and classifications."""

    def __init__(self, llm: OllamaOpenAIClient) -> None:
        self.llm = llm

    def summarize(
        self,
        emails: list[EmailMessage],
        classifications: list[EmailClassification],
    ) -> DigestReport:
        """Build a DigestReport using the local model, with a deterministic fallback."""
        cls_by_id = {c.message_id: c for c in classifications}
        important_items: list[str] = []
        action_items: list[str] = []
        trash_count = 0

        lines: list[str] = []
        for email in emails:
            cls = cls_by_id.get(email.id)
            if not cls:
                continue
            if cls.action == RecommendedAction.TRASH:
                trash_count += 1
            else:
                important_items.append(email.id)
                if cls.category.value == "action_required":
                    action_items.append(f"{email.subject} ({email.sender})")
                lines.append(
                    f"- [{cls.category.value} | p{cls.priority}] "
                    f"{email.sender}: {email.subject} — {email.snippet}"
                )

        user_prompt = (
            f"Total unread fetched: {len(emails)}\n"
            f"Keep/Archive items: {len(important_items)}\n"
            f"Proposed trash candidates: {trash_count}\n\n"
            "Items to summarize:\n"
            + ("\n".join(lines) if lines else "(None)")
        )

        try:
            summary_text = self.llm.chat_text(
                system_prompt=SUMMARIZER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception as exc:  # noqa: BLE001
            # Fallback to deterministic digest when Ollama is unreachable.
            header = (
                f"Inbox Digest ({len(emails)} emails | "
                f"{len(important_items)} kept | {trash_count} trash candidates)\n"
                f"[Deterministic fallback: {exc.__class__.__name__}]\n\n"
            )
            summary_text = header + ("\n".join(lines) if lines else "No important emails.")

        return DigestReport(
            total_fetched=len(emails),
            important_count=len(important_items),
            trash_candidate_count=trash_count,
            summary_markdown=summary_text,
            action_items=action_items,
        )

"""LLM-powered triage classifier for emails not resolved by deterministic rules."""

from __future__ import annotations

from llm.client import OllamaOpenAIClient
from schemas.models import (
    EmailCategory,
    EmailClassification,
    EmailMessage,
    RecommendedAction,
)

CLASSIFIER_SYSTEM_PROMPT = """You are an email triage classifier.
Classify the provided email accurately into one category:
- important: personal, work, billing, security, or high-value updates
- action_required: requires a reply, review, approval, or task
- newsletter: recurring digest or publication
- social: social network notifications
- promotion: marketing, sales, coupons, offers
- spam: unsolicited or suspicious email
- noise: low-value automated notifications

Recommend one action:
- keep: important or action_required emails
- archive: newsletters or FYI emails that do not need deletion
- trash: promotions, social notifications, spam, or clear noise

When uncertain, choose `keep` or `archive` rather than `trash`.
Set `source` to "llm" and `message_id` exactly as given."""


class ClassifierAgent:
    """Classifies ambiguous emails via the local Ollama OpenAI-compatible client."""

    def __init__(self, llm: OllamaOpenAIClient) -> None:
        self.llm = llm

    def classify(self, email: EmailMessage) -> EmailClassification:
        """Return a structured classification for a single email message."""
        user_prompt = (
            f"message_id: {email.id}\n"
            f"from: {email.sender}\n"
            f"subject: {email.subject}\n"
            f"labels: {', '.join(email.labels)}\n"
            f"snippet: {email.snippet}\n"
            f"body_excerpt: {email.body[:1200]}"
        )
        try:
            result = self.llm.chat_json(
                system_prompt=CLASSIFIER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=EmailClassification,
            )
            result.message_id = email.id
            result.source = "llm"
            return result
        except Exception as exc:  # noqa: BLE001
            # Fail safe: never propose trashing an email if local LLM inference fails.
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.IMPORTANT,
                action=RecommendedAction.KEEP,
                priority=3,
                confidence=0.0,
                reason=f"LLM classification fallback ({exc.__class__.__name__}); kept safely.",
                source="llm_fallback",
            )

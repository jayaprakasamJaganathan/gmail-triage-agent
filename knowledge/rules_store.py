"""JSON-backed deterministic rule engine and protected-sender knowledge base."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from schemas.models import (
    EmailCategory,
    EmailClassification,
    EmailMessage,
    RecommendedAction,
)


class TriageRules(BaseModel):
    """Declarative rules evaluated before invoking the LLM classifier."""

    vip_senders: list[str] = Field(default_factory=list)
    protected_domains: list[str] = Field(
        default_factory=lambda: ["gov", "edu"]
    )
    protected_keywords: list[str] = Field(
        default_factory=lambda: [
            "invoice",
            "receipt",
            "security alert",
            "verification code",
            "password reset",
            "tax",
            "statement",
        ]
    )
    auto_trash_labels: list[str] = Field(
        default_factory=lambda: [
            "SPAM",
            "CATEGORY_PROMOTIONS",
            "CATEGORY_SOCIAL",
        ]
    )
    blocked_domains: list[str] = Field(default_factory=list)


class RulesStore:
    """Loads, persists, and evaluates deterministic email triage rules."""

    def __init__(self, rules_file: Path) -> None:
        self.rules_file = rules_file
        self.rules = self._load_or_create()

    def _load_or_create(self) -> TriageRules:
        if self.rules_file.exists():
            data = json.loads(self.rules_file.read_text(encoding="utf-8"))
            return TriageRules.model_validate(data)
        rules = TriageRules()
        self.save(rules)
        return rules

    def save(self, rules: TriageRules | None = None) -> None:
        """Persist rules to disk."""
        target = rules or self.rules
        self.rules_file.parent.mkdir(parents=True, exist_ok=True)
        self.rules_file.write_text(
            target.model_dump_json(indent=2), encoding="utf-8"
        )
        self.rules = target

    def is_protected(self, email: EmailMessage) -> bool:
        """Return True if an email must never be auto-trashed."""
        if email.is_starred:
            return True

        sender_email = email.sender_email.lower()
        sender_domain = email.sender_domain.lower()

        if sender_email in {s.lower() for s in self.rules.vip_senders}:
            return True

        for domain in self.rules.protected_domains:
            norm = domain.lower().lstrip(".")
            if sender_domain == norm or sender_domain.endswith(f".{norm}"):
                return True

        haystack = f"{email.subject} {email.snippet}".lower()
        return any(kw.lower() in haystack for kw in self.rules.protected_keywords)

    def evaluate(self, email: EmailMessage) -> EmailClassification | None:
        """Return a deterministic classification if a rule matches, else None."""
        if self.is_protected(email):
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.IMPORTANT,
                action=RecommendedAction.KEEP,
                priority=1,
                confidence=1.0,
                reason="Protected by VIP, starred, domain, or keyword rule.",
                source="rule",
            )

        if email.sender_domain.lower() in {d.lower() for d in self.rules.blocked_domains}:
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.SPAM,
                action=RecommendedAction.TRASH,
                priority=5,
                confidence=0.98,
                reason=f"Sender domain '{email.sender_domain}' is blocked.",
                source="rule",
            )

        label_set = set(email.labels)
        if "SPAM" in label_set and "SPAM" in self.rules.auto_trash_labels:
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.SPAM,
                action=RecommendedAction.TRASH,
                priority=5,
                confidence=0.99,
                reason="Flagged with Gmail SPAM label.",
                source="rule",
            )
        if (
            "CATEGORY_PROMOTIONS" in label_set
            and "CATEGORY_PROMOTIONS" in self.rules.auto_trash_labels
        ):
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.PROMOTION,
                action=RecommendedAction.TRASH,
                priority=5,
                confidence=0.92,
                reason="Categorized under Gmail Promotions.",
                source="rule",
            )
        if (
            "CATEGORY_SOCIAL" in label_set
            and "CATEGORY_SOCIAL" in self.rules.auto_trash_labels
        ):
            return EmailClassification(
                message_id=email.id,
                category=EmailCategory.SOCIAL,
                action=RecommendedAction.TRASH,
                priority=4,
                confidence=0.90,
                reason="Categorized under Gmail Social.",
                source="rule",
            )
        return None

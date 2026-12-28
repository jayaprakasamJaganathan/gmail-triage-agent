"""Typed data contracts shared across connectors, agents, tools, and workflow."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, Field


class EmailCategory(str, Enum):
    """High-level classification labels assigned during inbox triage."""

    IMPORTANT = "important"
    ACTION_REQUIRED = "action_required"
    NEWSLETTER = "newsletter"
    SOCIAL = "social"
    PROMOTION = "promotion"
    SPAM = "spam"
    NOISE = "noise"


class RecommendedAction(str, Enum):
    """Permitted downstream actions for a triaged email."""

    KEEP = "keep"
    ARCHIVE = "archive"
    TRASH = "trash"


class EmailMessage(BaseModel):
    """Normalized representation of a Gmail message."""

    id: str
    thread_id: str
    sender: str
    sender_email: str
    sender_domain: str
    subject: str
    snippet: str
    body: str = ""
    labels: list[str] = Field(default_factory=list)
    is_starred: bool = False
    received_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class EmailClassification(BaseModel):
    """Structured triage decision produced by rule filtering or the LLM classifier."""

    message_id: str
    category: EmailCategory
    action: RecommendedAction
    priority: int = Field(default=3, ge=1, le=5, description="1 = highest, 5 = lowest")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str
    source: str = Field(default="llm", description="'rule', 'memory', or 'llm'")


class ActionProposal(BaseModel):
    """A single proposed cleanup mutation queued for human approval."""

    message_id: str
    sender: str
    subject: str
    category: EmailCategory
    action: RecommendedAction
    confidence: float
    reason: str


class DigestReport(BaseModel):
    """Aggregated inbox summary formatted for Telegram and CLI output."""

    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    total_fetched: int
    important_count: int
    trash_candidate_count: int
    summary_markdown: str
    action_items: list[str] = Field(default_factory=list)


class GraphState(TypedDict, total=False):
    """Mutable state passed between nodes in the LangGraph workflow."""

    run_id: str
    dry_run: bool
    emails: list[EmailMessage]
    rule_classifications: list[EmailClassification]
    ambiguous_emails: list[EmailMessage]
    llm_classifications: list[EmailClassification]
    all_classifications: list[EmailClassification]
    digest: DigestReport
    trash_proposals: list[ActionProposal]
    approved: bool
    approved_message_ids: list[str]
    execution_results: list[dict[str, Any]]
    telegram_sent: bool

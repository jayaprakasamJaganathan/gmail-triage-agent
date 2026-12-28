"""Stateful LangGraph pipeline with rule filtering, LLM triage, and HITL approval."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.classifier import ClassifierAgent
from agents.summarizer import SummarizerAgent
from config.settings import Settings
from connectors.gmail_client import BaseGmailClient
from connectors.telegram_client import TelegramClient
from knowledge.rules_store import RulesStore
from memory.store import MemoryStore
from observability import get_logger
from schemas.models import (
    ActionProposal,
    EmailCategory,
    EmailClassification,
    EmailMessage,
    GraphState,
    RecommendedAction,
)
from tools.email_tools import EmailToolkit

logger = get_logger("workflow")


def build_triage_graph(
    settings: Settings,
    gmail: BaseGmailClient,
    telegram: TelegramClient,
    rules_store: RulesStore,
    memory_store: MemoryStore,
    classifier: ClassifierAgent,
    summarizer: SummarizerAgent,
    toolkit: EmailToolkit,
) -> Any:
    """Compile the end-to-end Gmail triage LangGraph with checkpointing."""

    def fetch_emails(state: GraphState) -> dict[str, Any]:
        logger.info(
            "Node fetch_emails | run_id=%s | query='%s' | max=%d",
            state["run_id"],
            settings.gmail_query,
            settings.max_emails_per_run,
        )
        emails = gmail.list_messages(
            query=settings.gmail_query,
            max_results=settings.max_emails_per_run,
        )
        logger.info("Fetched %d emails", len(emails))
        return {"emails": emails}

    def apply_rules_and_memory(state: GraphState) -> dict[str, Any]:
        rule_classifications: list[EmailClassification] = []
        ambiguous: list[EmailMessage] = []

        for email in state.get("emails", []):
            # 1. Long-term memory override takes precedence after explicit protection.
            if not rules_store.is_protected(email):
                mem_action = memory_store.get_sender_preference(email.sender_email)
                if mem_action is not None:
                    rule_classifications.append(
                        EmailClassification(
                            message_id=email.id,
                            category=(
                                EmailCategory.NOISE
                                if mem_action == RecommendedAction.TRASH
                                else EmailCategory.IMPORTANT
                            ),
                            action=mem_action,
                            priority=5 if mem_action == RecommendedAction.TRASH else 2,
                            confidence=0.99,
                            reason="Matched user preference stored in long-term memory.",
                            source="memory",
                        )
                    )
                    continue

            # 2. Deterministic knowledge-layer rules (VIP, protected keywords, Gmail labels).
            matched = rules_store.evaluate(email)
            if matched is not None:
                rule_classifications.append(matched)
            else:
                ambiguous.append(email)

        logger.info(
            "Node apply_rules_and_memory | resolved=%d | ambiguous=%d",
            len(rule_classifications),
            len(ambiguous),
        )
        return {
            "rule_classifications": rule_classifications,
            "ambiguous_emails": ambiguous,
        }

    def classify_ambiguous(state: GraphState) -> dict[str, Any]:
        ambiguous = state.get("ambiguous_emails", [])
        logger.info("Node classify_ambiguous | count=%d", len(ambiguous))
        llm_results: list[EmailClassification] = []
        for idx, email in enumerate(ambiguous, start=1):
            logger.info(
                "Classifying %d/%d | id=%s | from=%s | subject=%s",
                idx,
                len(ambiguous),
                email.id,
                email.sender_email,
                email.subject[:60],
            )
            result = classifier.classify(email)
            logger.info(
                "Classified %s -> %s (%s, %.0f%%, source=%s)",
                email.id,
                result.category.value,
                result.action.value,
                result.confidence * 100,
                result.source,
            )
            llm_results.append(result)
        all_results = state.get("rule_classifications", []) + llm_results
        return {
            "llm_classifications": llm_results,
            "all_classifications": all_results,
        }

    def build_digest_and_proposals(state: GraphState) -> dict[str, Any]:
        logger.info("Node build_digest_and_proposals started")
        emails = state.get("emails", [])
        classifications = state.get("all_classifications", [])
        email_by_id = {e.id: e for e in emails}

        digest = summarizer.summarize(emails, classifications)
        proposals: list[ActionProposal] = []

        for cls in classifications:
            if cls.action == RecommendedAction.TRASH:
                email = email_by_id[cls.message_id]
                proposals.append(
                    ActionProposal(
                        message_id=email.id,
                        sender=email.sender,
                        subject=email.subject,
                        category=cls.category,
                        action=cls.action,
                        confidence=cls.confidence,
                        reason=cls.reason,
                    )
                )

        logger.info(
            "Digest built | important=%d | trash_proposals=%d",
            digest.important_count,
            len(proposals),
        )
        return {
            "digest": digest,
            "trash_proposals": proposals,
        }

    def notify_telegram(state: GraphState) -> dict[str, Any]:
        digest = state["digest"]
        proposals = state.get("trash_proposals", [])
        dry_run_tag = " [DRY RUN]" if state.get("dry_run", True) else ""

        lines = [
            f"Gmail Triage Digest{dry_run_tag}",
            "",
            digest.summary_markdown,
        ]
        if proposals:
            lines.append("")
            lines.append(f"Proposed Trash ({len(proposals)}):")
            for p in proposals:
                lines.append(
                    f"- {p.message_id}: {p.sender} — {p.subject} "
                    f"({p.category.value}, {p.confidence:.0%})"
                )
            if settings.require_approval:
                lines.append("")
                lines.append("Awaiting approval before executing any trash action.")

        sent = False
        if telegram.is_configured:
            sent = telegram.send_message("\n".join(lines))
            logger.info("Node notify_telegram | sent=%s", sent)
        else:
            logger.info("Node notify_telegram | skipped (Telegram not configured)")
        return {"telegram_sent": sent}

    def approval_gate(state: GraphState) -> dict[str, Any]:
        proposals = state.get("trash_proposals", [])
        if not proposals:
            return {"approved": False, "approved_message_ids": []}

        if not settings.require_approval:
            return {
                "approved": True,
                "approved_message_ids": [p.message_id for p in proposals],
            }

        # LangGraph interrupt pauses execution and persists state in the checkpointer.
        decision = interrupt(
            {
                "question": "Approve moving proposed emails to Trash?",
                "dry_run": state.get("dry_run", True),
                "proposals": [p.model_dump() for p in proposals],
            }
        )
        approved = bool(decision.get("approved", False))
        approved_ids = decision.get(
            "approved_message_ids",
            [p.message_id for p in proposals] if approved else [],
        )
        return {
            "approved": approved,
            "approved_message_ids": approved_ids,
        }

    def execute_cleanup(state: GraphState) -> dict[str, Any]:
        email_by_id = {e.id: e for e in state.get("emails", [])}
        proposals = state.get("trash_proposals", [])
        approved_ids = set(state.get("approved_message_ids", [])) if state.get("approved", False) else set()

        # Feedback loop: persist rejected trash proposals as KEEP overrides in memory.
        for proposal in proposals:
            if proposal.message_id not in approved_ids:
                email = email_by_id.get(proposal.message_id)
                if email:
                    memory_store.set_sender_preference(
                        sender_email=email.sender_email,
                        preferred_action=RecommendedAction.KEEP,
                        note=f"Rejected trash proposal in run {state['run_id']}",
                    )
                    logger.info(
                        "Feedback saved | sender=%s | preferred_action=keep (run_id=%s)",
                        email.sender_email,
                        state["run_id"],
                    )

        if not approved_ids:
            return {"execution_results": []}

        results: list[dict[str, Any]] = []
        for msg_id in state.get("approved_message_ids", []):
            email = email_by_id.get(msg_id)
            if not email:
                continue
            results.append(
                toolkit.safe_trash(
                    run_id=state["run_id"],
                    email=email,
                    dry_run=state.get("dry_run", True),
                )
            )
        return {"execution_results": results}

    builder = StateGraph(GraphState)
    builder.add_node("fetch_emails", fetch_emails)
    builder.add_node("apply_rules_and_memory", apply_rules_and_memory)
    builder.add_node("classify_ambiguous", classify_ambiguous)
    builder.add_node("build_digest_and_proposals", build_digest_and_proposals)
    builder.add_node("notify_telegram", notify_telegram)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("execute_cleanup", execute_cleanup)

    builder.add_edge(START, "fetch_emails")
    builder.add_edge("fetch_emails", "apply_rules_and_memory")
    builder.add_edge("apply_rules_and_memory", "classify_ambiguous")
    builder.add_edge("classify_ambiguous", "build_digest_and_proposals")
    builder.add_edge("build_digest_and_proposals", "notify_telegram")
    builder.add_edge("notify_telegram", "approval_gate")
    builder.add_edge("approval_gate", "execute_cleanup")
    builder.add_edge("execute_cleanup", END)

    allowed_types = [
        ("schemas.models", "EmailMessage"),
        ("schemas.models", "EmailCategory"),
        ("schemas.models", "RecommendedAction"),
        ("schemas.models", "EmailClassification"),
        ("schemas.models", "DigestReport"),
        ("schemas.models", "ActionProposal"),
    ]
    serde = JsonPlusSerializer(allowed_msgpack_modules=allowed_types)
    return builder.compile(checkpointer=MemorySaver(serde=serde))

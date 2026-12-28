"""Deterministic unit tests for safety guardrails, memory, rules, and JSON repair."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from connectors.gmail_client import MockGmailClient
from knowledge.rules_store import RulesStore, TriageRules
from llm.client import OllamaOpenAIClient
from memory.store import MemoryStore
from schemas.models import (
    EmailCategory,
    EmailClassification,
    EmailMessage,
    RecommendedAction,
)
from tools.email_tools import EmailToolkit


def _make_email(**overrides: object) -> EmailMessage:
    defaults: dict[str, object] = {
        "id": "m1",
        "thread_id": "t1",
        "sender": "Sender <sender@example.com>",
        "sender_email": "sender@example.com",
        "sender_domain": "example.com",
        "subject": "Hello",
        "snippet": "Just checking in",
        "labels": ["INBOX", "UNREAD"],
        "is_starred": False,
    }
    defaults.update(overrides)
    return EmailMessage(**defaults)  # type: ignore[arg-type]


def test_rules_protect_starred_vip_and_keywords(tmp_path: Path) -> None:
    store = RulesStore(tmp_path / "rules.json")
    store.save(TriageRules(vip_senders=["boss@company.com"]))

    starred = _make_email(is_starred=True, labels=["CATEGORY_PROMOTIONS"])
    assert store.evaluate(starred).action == RecommendedAction.KEEP  # type: ignore[union-attr]

    vip = _make_email(sender_email="boss@company.com", labels=["CATEGORY_PROMOTIONS"])
    assert store.evaluate(vip).action == RecommendedAction.KEEP  # type: ignore[union-attr]

    invoice = _make_email(subject="Your invoice #123", labels=["CATEGORY_PROMOTIONS"])
    assert store.evaluate(invoice).action == RecommendedAction.KEEP  # type: ignore[union-attr]

    promo = _make_email(labels=["INBOX", "CATEGORY_PROMOTIONS"])
    cls = store.evaluate(promo)
    assert cls is not None
    assert cls.category == EmailCategory.PROMOTION
    assert cls.action == RecommendedAction.TRASH


def test_safe_trash_guardrails_and_audit(tmp_path: Path) -> None:
    gmail = MockGmailClient()
    rules = RulesStore(tmp_path / "rules.json")
    memory = MemoryStore(tmp_path / "memory.db")
    toolkit = EmailToolkit(gmail=gmail, rules_store=rules, memory_store=memory)

    protected = _make_email(id="p1", is_starred=True)
    res_protected = toolkit.safe_trash("run1", protected, dry_run=False)
    assert res_protected["status"] == "blocked_protected"
    assert gmail.trashed_ids == []

    promo = _make_email(id="p2", labels=["CATEGORY_PROMOTIONS"])
    res_dry = toolkit.safe_trash("run1", promo, dry_run=True)
    assert res_dry["status"] == "simulated_trash"
    assert gmail.trashed_ids == []

    res_live = toolkit.safe_trash("run1", promo, dry_run=False)
    assert res_live["status"] == "trashed"
    assert gmail.trashed_ids == ["p2"]
    assert len(memory.recent_audit_logs()) == 3


def test_memory_store_sender_preferences(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "memory.db")
    assert memory.get_sender_preference("alice@example.com") is None

    memory.set_sender_preference("Alice@Example.com", RecommendedAction.KEEP, "VIP")
    assert memory.get_sender_preference("alice@example.com") == RecommendedAction.KEEP


def test_chat_json_self_repair_loop() -> None:
    client = OllamaOpenAIClient(
        base_url="http://localhost:11434/v1",
        api_key="test",
        model="test-model",
    )
    bad_json = '{"message_id": "m1", "category": "INVALID_CAT"}'
    good_json = (
        '{"message_id": "m1", "category": "promotion", "action": "trash", '
        '"priority": 5, "confidence": 0.9, "reason": "Sale email", "source": "llm"}'
    )
    client.chat_text = MagicMock(side_effect=[bad_json, good_json])  # type: ignore[method-assign]

    result = client.chat_json("sys", "user", EmailClassification, max_repair_attempts=1)
    assert result.message_id == "m1"
    assert result.category == EmailCategory.PROMOTION
    assert result.action == RecommendedAction.TRASH
    assert client.chat_text.call_count == 2

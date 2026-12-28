"""Knowledge layer managing VIP senders, protected domains, and triage rules."""

from .rules_store import RulesStore, TriageRules

__all__ = ["RulesStore", "TriageRules"]

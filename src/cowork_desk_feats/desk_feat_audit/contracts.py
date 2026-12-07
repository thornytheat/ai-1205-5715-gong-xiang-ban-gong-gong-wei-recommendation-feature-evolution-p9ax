"""Audit receipt and reconciliation contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class AuditReceipt:
    """One persisted audit event."""

    receipt_id: str
    event_type: str
    view_family: str
    generation_id: str
    generation_hash: str
    reason_code: str
    affected_stages: tuple[str, ...]
    details: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "event_type": self.event_type,
            "view_family": self.view_family,
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "reason_code": self.reason_code,
            "affected_stages": list(self.affected_stages),
            "details": self.details,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Cross-stage cache consistency report against the active generation."""

    view_family: str
    active_generation_id: str | None
    active_generation_hash: str | None
    optimistic_ver: int | None
    total_cache_entries: int
    obsolete_valid_entries: int
    stale_entries: int
    is_consistent: bool
    reason_code: str
    repaired: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_family": self.view_family,
            "active_generation_id": self.active_generation_id,
            "active_generation_hash": self.active_generation_hash,
            "optimistic_ver": self.optimistic_ver,
            "total_cache_entries": self.total_cache_entries,
            "obsolete_valid_entries": self.obsolete_valid_entries,
            "stale_entries": self.stale_entries,
            "is_consistent": self.is_consistent,
            "reason_code": self.reason_code,
            "repaired": self.repaired,
        }

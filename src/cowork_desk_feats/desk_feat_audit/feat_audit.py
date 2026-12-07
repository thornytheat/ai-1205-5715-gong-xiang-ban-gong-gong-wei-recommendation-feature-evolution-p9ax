"""Audit ledger and cross-generation cache reconciliation service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.hub_sqlite import (
    ReasonCode,
    atomic_write_json,
    connect_wal,
    ensure_core_schema,
    immediate_transaction,
    sha256_text,
    utc_now_iso,
)
from cowork_desk_feats.desk_feat_audit.contracts import AuditReceipt, ReconciliationReport
from cowork_desk_feats.hub_schema_vault.contracts import FeatureViewGeneration


class DeskFeatAuditService:
    """Persist evolution events and reconcile downstream stage caches."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        with connect_wal(self.db_path) as conn:
            ensure_core_schema(conn)

    def record_event(
        self,
        event_type: str,
        view_family: str,
        generation_id: str,
        generation_hash: str,
        reason_code: str,
        affected_stages: Sequence[str],
        details: dict[str, Any] | None = None,
    ) -> AuditReceipt:
        created_at = utc_now_iso()
        receipt_id = sha256_text(
            event_type,
            view_family,
            generation_id,
            generation_hash,
            created_at,
            json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
        )
        stages = tuple(affected_stages)
        payload_details = dict(details or {})
        with connect_wal(self.db_path) as conn:
            with immediate_transaction(conn):
                conn.execute(
                    """
                    INSERT INTO audit_receipts
                        (event_type, view_family, generation_id,
                         generation_hash, reason_code, affected_stages_json,
                         details_json, created_at, receipt_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_type,
                        view_family,
                        generation_id,
                        generation_hash,
                        reason_code,
                        json.dumps(list(stages), ensure_ascii=False),
                        json.dumps(payload_details, ensure_ascii=False, sort_keys=True),
                        created_at,
                        receipt_id,
                    ),
                )
        return AuditReceipt(
            receipt_id=receipt_id,
            event_type=event_type,
            view_family=view_family,
            generation_id=generation_id,
            generation_hash=generation_hash,
            reason_code=reason_code,
            affected_stages=stages,
            details=payload_details,
            created_at=created_at,
        )

    def record_for_generation(
        self,
        event_type: str,
        generation: FeatureViewGeneration,
        reason_code: str,
        affected_stages: Sequence[str],
        details: dict[str, Any] | None = None,
    ) -> AuditReceipt:
        return self.record_event(
            event_type=event_type,
            view_family=generation.view_family,
            generation_id=generation.generation_id,
            generation_hash=generation.resolved_hash(),
            reason_code=reason_code,
            affected_stages=affected_stages,
            details=details,
        )

    def list_receipts(
        self,
        view_family: str,
        limit: int = 50,
        event_type: str | None = None,
    ) -> list[AuditReceipt]:
        query = "SELECT * FROM audit_receipts WHERE view_family = ?"
        params: list[Any] = [view_family]
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        query += " ORDER BY seq DESC LIMIT ?"
        params.append(int(limit))
        with connect_wal(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            AuditReceipt(
                receipt_id=row["receipt_id"],
                event_type=row["event_type"],
                view_family=row["view_family"],
                generation_id=row["generation_id"],
                generation_hash=row["generation_hash"],
                reason_code=row["reason_code"],
                affected_stages=tuple(json.loads(row["affected_stages_json"])),
                details=json.loads(row["details_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def reconcile_generation(
        self,
        view_family: str,
        auto_repair_stale: bool = False,
    ) -> ReconciliationReport:
        with connect_wal(self.db_path) as conn:
            with immediate_transaction(conn):
                pointer = conn.execute(
                    "SELECT * FROM active_view_pointer WHERE view_family = ?",
                    (view_family,),
                ).fetchone()
                cache_rows = conn.execute(
                    "SELECT * FROM stage_cache_entries"
                ).fetchall()
                if pointer is None:
                    return ReconciliationReport(
                        view_family=view_family,
                        active_generation_id=None,
                        active_generation_hash=None,
                        optimistic_ver=None,
                        total_cache_entries=len(cache_rows),
                        obsolete_valid_entries=0,
                        stale_entries=sum(1 for r in cache_rows if r["status"] == "stale"),
                        is_consistent=True,
                        reason_code=ReasonCode.GENERATION_RECONCILED,
                        repaired=False,
                    )
                active_hash = pointer["generation_hash"]
                obsolete = [
                    row
                    for row in cache_rows
                    if row["status"] == "valid" and row["generation_hash"] != active_hash
                ]
                stale_count = sum(1 for row in cache_rows if row["status"] == "stale")
                repaired = False
                if auto_repair_stale and obsolete:
                    conn.execute(
                        """
                        UPDATE stage_cache_entries
                        SET status = 'stale', updated_at = ?
                        WHERE status = 'valid' AND generation_hash != ?
                        """,
                        (utc_now_iso(), active_hash),
                    )
                    stale_count += len(obsolete)
                    obsolete = []
                    repaired = True
                consistent = not obsolete
                return ReconciliationReport(
                    view_family=view_family,
                    active_generation_id=pointer["active_generation_id"],
                    active_generation_hash=active_hash,
                    optimistic_ver=int(pointer["optimistic_ver"]),
                    total_cache_entries=len(cache_rows),
                    obsolete_valid_entries=len(obsolete),
                    stale_entries=stale_count,
                    is_consistent=consistent,
                    reason_code=(
                        ReasonCode.GENERATION_RECONCILED
                        if consistent
                        else ReasonCode.STALE_CACHE_INVALIDATED
                    ),
                    repaired=repaired,
                )

    def export_snapshot(
        self,
        out_path: str | Path,
        view_family: str,
    ) -> Path:
        reconciliation = self.reconcile_generation(view_family=view_family)
        receipts = self.list_receipts(view_family=view_family, limit=1000)
        snapshot = {
            "exported_at": utc_now_iso(),
            "view_family": view_family,
            "reconciliation": reconciliation.to_dict(),
            "receipts": [receipt.to_dict() for receipt in receipts],
        }
        return atomic_write_json(out_path, snapshot)

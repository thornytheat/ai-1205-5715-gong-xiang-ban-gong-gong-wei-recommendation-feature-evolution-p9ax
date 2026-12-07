"""WAL-backed repository for feature-view generations and the active pointer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cowork_desk_feats.core.hub_sqlite import (
    StaleGenerationError,
    cache_mark_stale,
    connect_wal,
    ensure_core_schema,
    immediate_transaction,
    utc_now_iso,
)
from cowork_desk_feats.hub_schema_vault.contracts import FeatureViewGeneration, SwitchReceipt


def parse_ts(value: str) -> datetime:
    """Parse an RFC3339 timestamp (Z or numeric offset) into an aware UTC datetime."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def windows_overlap(
    from_a: str,
    until_a: str | None,
    from_b: str,
    until_b: str | None,
) -> bool:
    """Half-open [from, until) overlap: s1 < e2 AND s2 < e1; None means open upper bound."""
    s1 = parse_ts(from_a)
    s2 = parse_ts(from_b)
    e1 = parse_ts(until_a) if until_a is not None else None
    e2 = parse_ts(until_b) if until_b is not None else None
    cond_left = e2 is None or s1 < e2
    cond_right = e1 is None or s2 < e1
    return cond_left and cond_right


class VaultWALRepository:
    """SQLite WAL persistence for generations and the per-family active pointer."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        with connect_wal(self.db_path) as conn:
            ensure_core_schema(conn)

    def list_generations(self, view_family: str) -> list[FeatureViewGeneration]:
        with connect_wal(self.db_path) as conn:
            rows = conn.execute(
                "SELECT payload_json, generation_hash FROM view_generations WHERE view_family = ?",
                (view_family,),
            ).fetchall()
        generations: list[FeatureViewGeneration] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            payload["generation_hash"] = row["generation_hash"]
            generations.append(FeatureViewGeneration.from_dict(payload))
        return generations

    def get_generation(self, generation_id: str) -> FeatureViewGeneration | None:
        with connect_wal(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json, generation_hash FROM view_generations WHERE generation_id = ?",
                (generation_id,),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        payload["generation_hash"] = row["generation_hash"]
        return FeatureViewGeneration.from_dict(payload)

    def insert_or_replace_generation(self, generation: FeatureViewGeneration) -> None:
        with connect_wal(self.db_path) as conn:
            with immediate_transaction(conn):
                conn.execute(
                    """
                    INSERT INTO view_generations
                        (generation_id, view_family, schema_version, effective_from,
                         effective_until, parent_generation_id, generation_hash,
                         payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(generation_id) DO UPDATE SET
                        view_family = excluded.view_family,
                        schema_version = excluded.schema_version,
                        effective_from = excluded.effective_from,
                        effective_until = excluded.effective_until,
                        parent_generation_id = excluded.parent_generation_id,
                        generation_hash = excluded.generation_hash,
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at
                    """,
                    (
                        generation.generation_id,
                        generation.view_family,
                        generation.schema_version,
                        generation.effective_from,
                        generation.effective_until,
                        generation.parent_generation_id,
                        generation.resolved_hash(),
                        json.dumps(generation.to_dict(), ensure_ascii=False, sort_keys=True),
                        utc_now_iso(),
                    ),
                )

    def get_active_pointer(self, view_family: str) -> dict[str, Any] | None:
        with connect_wal(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM active_view_pointer WHERE view_family = ?",
                (view_family,),
            ).fetchone()
        return dict(row) if row is not None else None

    def switch_active(
        self,
        view_family: str,
        target: FeatureViewGeneration,
        expected_version: int,
    ) -> SwitchReceipt:
        """Switch active pointer under BEGIN IMMEDIATE with optimistic version check."""
        with connect_wal(self.db_path) as conn:
            with immediate_transaction(conn):
                row = conn.execute(
                    "SELECT * FROM active_view_pointer WHERE view_family = ?",
                    (view_family,),
                ).fetchone()
                current_ver = int(row["optimistic_ver"]) if row is not None else 0
                previous_id = row["active_generation_id"] if row is not None else None
                if current_ver != expected_version:
                    raise StaleGenerationError(
                        f"Stale optimistic version: expected {expected_version}, current {current_ver}",
                    )
                next_ver = current_ver + 1
                generation_hash = target.resolved_hash()
                conn.execute(
                    """
                    INSERT INTO active_view_pointer
                        (view_family, active_generation_id, generation_hash, optimistic_ver, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(view_family) DO UPDATE SET
                        active_generation_id = excluded.active_generation_id,
                        generation_hash = excluded.generation_hash,
                        optimistic_ver = excluded.optimistic_ver,
                        updated_at = excluded.updated_at
                    """,
                    (view_family, target.generation_id, generation_hash, next_ver, utc_now_iso()),
                )
                invalidated = cache_mark_stale(conn, generation_hash)
        return SwitchReceipt(
            view_family=view_family,
            active_generation_id=target.generation_id,
            generation_hash=generation_hash,
            previous_generation_id=previous_id,
            optimistic_ver=next_ver,
            invalidated_cache_count=invalidated,
        )

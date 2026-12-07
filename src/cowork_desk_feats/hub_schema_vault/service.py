"""Orchestrating service for feature-view registration, switching, and bridging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cowork_desk_feats.core.hub_sqlite import (
    BridgeSlotError,
    CycleDependencyError,
    WindowOverlapError,
)
from cowork_desk_feats.hub_schema_vault.contracts import (
    BridgeResult,
    FeatureViewGeneration,
    SwitchReceipt,
)
from cowork_desk_feats.hub_schema_vault.vault_wal import (
    VaultWALRepository,
    parse_ts,
    windows_overlap,
)

_MAX_LINEAGE_DEPTH = 64


class HubSchemaVaultService:
    """Public service used by the top-level pipeline and HTTP routes."""

    def __init__(self, db_path: str | Path) -> None:
        self.repo = VaultWALRepository(db_path)

    # ------------------------------------------------------------------ register
    def register_generation(
        self,
        generation: FeatureViewGeneration | dict[str, Any],
        strict_window: bool = True,
    ) -> dict[str, Any]:
        """Persist a generation after window-overlap and lineage-cycle checks."""
        if isinstance(generation, dict):
            generation = FeatureViewGeneration.from_dict(generation)
        self._assert_no_lineage_cycle(generation)
        if strict_window:
            self._assert_window_free(generation)
        self.repo.insert_or_replace_generation(generation)
        return {
            "generation_id": generation.generation_id,
            "generation_hash": generation.resolved_hash(),
            "status": "registered",
        }

    def _assert_window_free(self, candidate: FeatureViewGeneration) -> None:
        for existing in self.repo.list_generations(candidate.view_family):
            if existing.generation_id == candidate.generation_id:
                continue
            if windows_overlap(
                candidate.effective_from,
                candidate.effective_until,
                existing.effective_from,
                existing.effective_until,
            ):
                raise WindowOverlapError(
                    f"Effective window of {candidate.generation_id} overlaps {existing.generation_id}",
                )

    def _assert_no_lineage_cycle(self, candidate: FeatureViewGeneration) -> None:
        if not candidate.parent_generation_id:
            return
        seen: set[str] = set()
        current_id: str | None = candidate.parent_generation_id
        for _ in range(_MAX_LINEAGE_DEPTH):
            if current_id is None:
                return
            if current_id == candidate.generation_id or current_id in seen:
                raise CycleDependencyError(
                    f"Circular parent lineage detected at {current_id}",
                )
            seen.add(current_id)
            parent = self.repo.get_generation(current_id)
            if parent is None:
                return
            current_id = parent.parent_generation_id
        raise CycleDependencyError("Lineage depth limit exceeded; presumed cycle")

    # ------------------------------------------------------------------- resolve
    def resolve_at(
        self,
        view_family: str,
        instant_ts: str,
    ) -> FeatureViewGeneration | None:
        """Return the generation whose half-open window contains instant_ts."""
        point = parse_ts(instant_ts)
        matches = [
            gen
            for gen in self.repo.list_generations(view_family)
            if parse_ts(gen.effective_from) <= point
            and (gen.effective_until is None or point < parse_ts(gen.effective_until))
        ]
        if not matches:
            return None
        matches.sort(key=lambda gen: parse_ts(gen.effective_from), reverse=True)
        return matches[0]

    def get_active_generation(self, view_family: str) -> FeatureViewGeneration | None:
        pointer = self.repo.get_active_pointer(view_family)
        if pointer is None:
            return None
        generation = self.repo.get_generation(pointer["active_generation_id"])
        if generation is None:
            return None
        return generation.with_runtime(
            generation_hash=pointer["generation_hash"],
            optimistic_ver=int(pointer["optimistic_ver"]),
        )

    # ------------------------------------------------------------------- switches
    def switch_generation(
        self,
        view_family: str,
        target_generation_id: str,
        expected_version: int,
    ) -> SwitchReceipt:
        target = self.repo.get_generation(target_generation_id)
        if target is None or target.view_family != view_family:
            raise KeyError(f"Unknown generation {target_generation_id} for family {view_family}")
        return self.repo.switch_active(view_family, target, expected_version)

    def rollback_generation(
        self,
        view_family: str,
        target_generation_id: str,
        expected_version: int,
    ) -> SwitchReceipt:
        """Rollback is an optimistic switch to an earlier registered generation."""
        return self.switch_generation(view_family, target_generation_id, expected_version)

    # -------------------------------------------------------------------- bridge
    def bridge_record(
        self,
        source_generation: FeatureViewGeneration,
        target_generation: FeatureViewGeneration,
        raw_values: dict[str, Any],
    ) -> BridgeResult:
        """Project a raw record onto target slots via bridge rules plus defaults."""
        values: dict[str, float] = {}
        missing: list[str] = []
        applied: list[str] = []
        rules_by_target = {rule.target_slot: rule for rule in target_generation.bridge_rules}
        rules_by_source = {rule.source_slot: rule for rule in target_generation.bridge_rules}
        # Rules defined on the source generation itself also apply (v1 -> v2 case).
        for rule in source_generation.bridge_rules:
            rules_by_target.setdefault(rule.target_slot, rule)
            rules_by_source.setdefault(rule.source_slot, rule)

        for slot in target_generation.slots:
            rule = rules_by_target.get(slot.name)
            if rule is None:
                if slot.name in raw_values:
                    values[slot.name] = float(raw_values[slot.name])
                    applied.append(slot.name)
                else:
                    values[slot.name] = float(slot.default_value)
                    missing.append(slot.name)
                continue

            if rule.source_slot not in raw_values:
                raise BridgeSlotError(
                    f"Bridge source slot {rule.source_slot} missing for target {slot.name}",
                )
            values[slot.name] = float(rule.apply(float(raw_values[rule.source_slot])))
            applied.append(slot.name)

        return BridgeResult(
            target_generation_id=target_generation.generation_id,
            values=values,
            missing_slots=tuple(missing),
            applied_rules=tuple(applied),
        )

"""Data contracts for the feature-view generation vault."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from cowork_desk_feats.core.hub_sqlite import CODE_VERSION, canonical_json, generation_fingerprint

_VALID_TRANSFORMS = ("affine", "log1p_scale", "clip_ratio")


@dataclass(frozen=True)
class FeatureSlotSpec:
    """One numeric feature slot inside a view generation."""

    name: str
    default_value: float = 0.0
    unit: str = ""
    dtype: str = "float64"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureSlotSpec":
        return cls(
            name=str(payload["name"]),
            default_value=float(payload.get("default_value", 0.0)),
            unit=str(payload.get("unit", "")),
            dtype=str(payload.get("dtype", "float64")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default_value": self.default_value,
            "unit": self.unit,
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class BridgeTransformRule:
    """Cross-generation transform mapping a source slot onto a target slot."""

    source_slot: str
    target_slot: str
    transform: str
    scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self) -> None:
        if self.transform not in _VALID_TRANSFORMS:
            raise ValueError(f"Unsupported bridge transform: {self.transform}")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BridgeTransformRule":
        return cls(
            source_slot=str(payload["source_slot"]),
            target_slot=str(payload["target_slot"]),
            transform=str(payload["transform"]),
            scale=float(payload.get("scale", 1.0)),
            offset=float(payload.get("offset", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_slot": self.source_slot,
            "target_slot": self.target_slot,
            "transform": self.transform,
            "scale": self.scale,
            "offset": self.offset,
        }

    def apply(self, value: float) -> float:
        import math

        if self.transform == "affine":
            return self.scale * value + self.offset
        if self.transform == "log1p_scale":
            return self.scale * math.log1p(max(0.0, value)) + self.offset
        return min(1.0, max(0.0, self.scale * value + self.offset))


@dataclass(frozen=True)
class FeatureViewGeneration:
    """A registered generation of a feature view with half-open effective window."""

    generation_id: str
    view_family: str
    schema_version: int
    effective_from: str
    effective_until: str | None
    slots: tuple[FeatureSlotSpec, ...] = field(default_factory=tuple)
    bridge_rules: tuple[BridgeTransformRule, ...] = field(default_factory=tuple)
    parent_generation_id: str | None = None
    generation_hash: str | None = None
    optimistic_ver: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureViewGeneration":
        return cls(
            generation_id=str(payload["generation_id"]),
            view_family=str(payload["view_family"]),
            schema_version=int(payload["schema_version"]),
            effective_from=str(payload["effective_from"]),
            effective_until=payload.get("effective_until"),
            slots=tuple(FeatureSlotSpec.from_dict(s) for s in payload.get("slots", ())),
            bridge_rules=tuple(
                BridgeTransformRule.from_dict(r) for r in payload.get("bridge_rules", ())
            ),
            parent_generation_id=payload.get("parent_generation_id"),
            generation_hash=payload.get("generation_hash"),
            optimistic_ver=payload.get("optimistic_ver"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "generation_id": self.generation_id,
            "view_family": self.view_family,
            "schema_version": self.schema_version,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "slots": [s.to_dict() for s in self.slots],
            "bridge_rules": [r.to_dict() for r in self.bridge_rules],
            "parent_generation_id": self.parent_generation_id,
        }
        if self.generation_hash is not None:
            payload["generation_hash"] = self.generation_hash
        if self.optimistic_ver is not None:
            payload["optimistic_ver"] = self.optimistic_ver
        return payload

    def canonical_payload(self) -> dict[str, Any]:
        """Payload covered by the generation fingerprint (excludes runtime fields)."""
        return {
            "generation_id": self.generation_id,
            "view_family": self.view_family,
            "schema_version": self.schema_version,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "slots": [s.to_dict() for s in self.slots],
            "bridge_rules": [r.to_dict() for r in self.bridge_rules],
            "parent_generation_id": self.parent_generation_id,
        }

    def fingerprint(self, code_version: str = CODE_VERSION) -> str:
        return generation_fingerprint(code_version, self.canonical_payload())

    def resolved_hash(self) -> str:
        return self.generation_hash or self.fingerprint()

    def with_runtime(
        self,
        generation_hash: str | None = None,
        optimistic_ver: int | None = None,
    ) -> "FeatureViewGeneration":
        return replace(
            self,
            generation_hash=generation_hash if generation_hash is not None else self.generation_hash,
            optimistic_ver=optimistic_ver if optimistic_ver is not None else self.optimistic_ver,
        )

    def slot_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)

    def default_for(self, slot_name: str) -> float:
        for slot in self.slots:
            if slot.name == slot_name:
                return float(slot.default_value)
        raise KeyError(slot_name)


@dataclass(frozen=True)
class SwitchReceipt:
    """Result of an optimistic view-generation switch."""

    view_family: str
    active_generation_id: str
    generation_hash: str
    previous_generation_id: str | None
    optimistic_ver: int
    invalidated_cache_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_family": self.view_family,
            "active_generation_id": self.active_generation_id,
            "generation_hash": self.generation_hash,
            "previous_generation_id": self.previous_generation_id,
            "optimistic_ver": self.optimistic_ver,
            "invalidated_cache_count": self.invalidated_cache_count,
        }


@dataclass(frozen=True)
class BridgeResult:
    """Outcome of bridging a raw record onto a target generation's slots."""

    target_generation_id: str
    values: dict[str, float]
    missing_slots: tuple[str, ...]
    applied_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_generation_id": self.target_generation_id,
            "values": dict(self.values),
            "missing_slots": list(self.missing_slots),
            "applied_rules": list(self.applied_rules),
        }


def canonical_generation_json(generation: FeatureViewGeneration) -> str:
    """Expose canonical JSON for tests and auditors."""
    return canonical_json(generation.canonical_payload())

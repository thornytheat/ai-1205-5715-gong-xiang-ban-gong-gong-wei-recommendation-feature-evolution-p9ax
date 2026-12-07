"""Batch-invariant vector packing contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class DeskFeatureInputRow:
    """One desk candidate row with numeric slots and variable amenity tags."""

    row_id: str
    park_id: str
    numeric_features: tuple[float, ...]
    amenity_tags: tuple[str, ...]
    slot_mask: tuple[int, ...]
    oof_conv_prior: float = 0.0
    cold_park_ctr: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DeskFeatureInputRow":
        numeric = tuple(float(v) for v in payload.get("numeric_features", ()))
        mask = payload.get("slot_mask")
        if mask is None:
            mask = tuple(1 for _ in numeric)
        return cls(
            row_id=str(payload["row_id"]),
            park_id=str(payload["park_id"]),
            numeric_features=numeric,
            amenity_tags=tuple(str(tag) for tag in payload.get("amenity_tags", ())),
            slot_mask=tuple(int(m) for m in mask),
            oof_conv_prior=float(payload.get("oof_conv_prior", 0.0)),
            cold_park_ctr=float(payload.get("cold_park_ctr", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "park_id": self.park_id,
            "numeric_features": list(self.numeric_features),
            "amenity_tags": list(self.amenity_tags),
            "slot_mask": list(self.slot_mask),
            "oof_conv_prior": self.oof_conv_prior,
            "cold_park_ctr": self.cold_park_ctr,
        }


@dataclass(frozen=True)
class AssembledVectorRow:
    """One assembled dense vector with mask metadata."""

    row_id: str
    park_id: str
    dense_vector: tuple[float, ...]
    slot_mask: tuple[int, ...]
    seq_mask: tuple[int, ...]
    valid_seq_len: int
    masked_numeric_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "park_id": self.park_id,
            "dense_vector": list(self.dense_vector),
            "slot_mask": list(self.slot_mask),
            "seq_mask": list(self.seq_mask),
            "valid_seq_len": self.valid_seq_len,
            "masked_numeric_mean": self.masked_numeric_mean,
        }


@dataclass(frozen=True)
class VectorPacket:
    """A packed batch of dense vectors."""

    generation_id: str
    generation_hash: str
    rows: tuple[AssembledVectorRow, ...]
    batch_size: int
    padded_seq_len: int
    output_dim: int
    embedding_dim: int
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "rows": [r.to_dict() for r in self.rows],
            "batch_size": self.batch_size,
            "padded_seq_len": self.padded_seq_len,
            "output_dim": self.output_dim,
            "embedding_dim": self.embedding_dim,
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class BatchParityReport:
    """Result of comparing singleton and padded-batch assembly."""

    passed: bool
    batch_size: int
    max_abs_diff: float
    tolerance: float
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "batch_size": self.batch_size,
            "max_abs_diff": self.max_abs_diff,
            "tolerance": self.tolerance,
            "reason_code": self.reason_code,
        }

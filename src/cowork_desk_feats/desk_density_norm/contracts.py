"""Contracts for desk density normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cowork_desk_feats.desk_density_norm.density_scaler import FinalizedStats


@dataclass(frozen=True)
class OccupancyObservation:
    """One raw occupancy/density observation for a park metric."""

    park_id: str
    metric_name: str
    value: float
    desk_type: str = "hot_desk"
    observed_ts: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OccupancyObservation":
        return cls(
            park_id=str(payload["park_id"]),
            metric_name=str(payload["metric_name"]),
            value=float(payload["value"]),
            desk_type=str(payload.get("desk_type", "hot_desk")),
            observed_ts=payload.get("observed_ts"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "desk_type": self.desk_type,
            "observed_ts": self.observed_ts,
        }


@dataclass(frozen=True)
class NormalizedRow:
    """Standardized observation row."""

    park_id: str
    metric_name: str
    raw_value: float
    z_score: float
    reason_code: str
    desk_type: str = "hot_desk"
    observed_ts: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "metric_name": self.metric_name,
            "raw_value": self.raw_value,
            "z_score": self.z_score,
            "reason_code": self.reason_code,
            "desk_type": self.desk_type,
            "observed_ts": self.observed_ts,
        }


@dataclass(frozen=True)
class DensityNormalizationReport:
    """Full normalization output with per-metric stats and cache metadata."""

    generation_id: str
    generation_hash: str
    stats_by_metric: dict[str, FinalizedStats]
    normalized_rows: tuple[NormalizedRow, ...]
    collapsed_metrics: tuple[str, ...]
    cache_hit: bool
    fit_sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "stats_by_metric": {k: v.to_dict() for k, v in self.stats_by_metric.items()},
            "normalized_rows": [r.to_dict() for r in self.normalized_rows],
            "collapsed_metrics": list(self.collapsed_metrics),
            "cache_hit": self.cache_hit,
            "fit_sample_count": self.fit_sample_count,
        }

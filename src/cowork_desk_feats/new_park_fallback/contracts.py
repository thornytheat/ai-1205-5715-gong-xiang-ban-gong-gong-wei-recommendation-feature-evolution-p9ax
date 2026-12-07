"""Cold-park fallback contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_FEATURE_FIELDS = (
    "cbd_tier",
    "metro_walk_min",
    "total_desks",
    "hot_desk_occupancy_ratio",
    "phone_booth_density",
    "monitor_4k_ratio",
    "fiber_bandwidth_log_score",
    "private_suite_ratio",
)


@dataclass(frozen=True)
class CampusAmenityProfile:
    """Campus amenity and historical booking profile."""

    park_id: str
    city: str
    cbd_tier: float
    metro_walk_min: float
    total_desks: float
    warm_bookings: int
    historical_ctr: float
    hot_desk_occupancy_ratio: float
    phone_booth_density: float
    monitor_4k_ratio: float
    fiber_bandwidth_log_score: float
    private_suite_ratio: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CampusAmenityProfile":
        return cls(
            park_id=str(payload["park_id"]),
            city=str(payload.get("city", "")),
            cbd_tier=float(payload["cbd_tier"]),
            metro_walk_min=float(payload["metro_walk_min"]),
            total_desks=float(payload["total_desks"]),
            warm_bookings=int(payload["warm_bookings"]),
            historical_ctr=float(payload.get("historical_ctr", 0.0)),
            hot_desk_occupancy_ratio=float(payload["hot_desk_occupancy_ratio"]),
            phone_booth_density=float(payload["phone_booth_density"]),
            monitor_4k_ratio=float(payload["monitor_4k_ratio"]),
            fiber_bandwidth_log_score=float(payload["fiber_bandwidth_log_score"]),
            private_suite_ratio=float(payload["private_suite_ratio"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "city": self.city,
            "cbd_tier": self.cbd_tier,
            "metro_walk_min": self.metro_walk_min,
            "total_desks": self.total_desks,
            "warm_bookings": self.warm_bookings,
            "historical_ctr": self.historical_ctr,
            "hot_desk_occupancy_ratio": self.hot_desk_occupancy_ratio,
            "phone_booth_density": self.phone_booth_density,
            "monitor_4k_ratio": self.monitor_4k_ratio,
            "fiber_bandwidth_log_score": self.fiber_bandwidth_log_score,
            "private_suite_ratio": self.private_suite_ratio,
        }

    def feature_vector(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in _FEATURE_FIELDS)


@dataclass(frozen=True)
class AnchorMatch:
    """One similarity anchor contributing to the bridged CTR estimate."""

    park_id: str
    cosine_similarity: float
    softmax_weight: float
    historical_ctr: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "cosine_similarity": self.cosine_similarity,
            "softmax_weight": self.softmax_weight,
            "historical_ctr": self.historical_ctr,
        }


@dataclass(frozen=True)
class ColdParkDecision:
    """Calibrated cold-park CTR decision with OOD metadata."""

    park_id: str
    fallback_tier: str
    reason_code: str
    estimated_ctr: float
    calibrated_confidence: float
    ood_distance: float
    is_ood: bool
    anchors: tuple[AnchorMatch, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "fallback_tier": self.fallback_tier,
            "reason_code": self.reason_code,
            "estimated_ctr": self.estimated_ctr,
            "calibrated_confidence": self.calibrated_confidence,
            "ood_distance": self.ood_distance,
            "is_ood": self.is_ood,
            "anchors": [a.to_dict() for a in self.anchors],
        }


@dataclass(frozen=True)
class AnchorIndex:
    """Standardized mature-park index used for similarity bridging."""

    generation_id: str
    generation_hash: str
    global_prior_ctr: float
    means: tuple[float, ...]
    stds: tuple[float, ...]
    cache_hit: bool
    anchor_park_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "global_prior_ctr": self.global_prior_ctr,
            "means": list(self.means),
            "stds": list(self.stds),
            "cache_hit": self.cache_hit,
            "anchor_park_ids": list(self.anchor_park_ids),
        }


FEATURE_FIELD_NAMES = _FEATURE_FIELDS

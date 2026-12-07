"""Out-of-fold time-safe conversion-rate encoding contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BookingEventRecord:
    """One booking event with split label and event timestamp."""

    booking_id: str
    team_id: str
    park_id: str
    desk_type: str
    seat_count: int
    event_ts: str
    split: str
    converted: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BookingEventRecord":
        return cls(
            booking_id=str(payload["booking_id"]),
            team_id=str(payload["team_id"]),
            park_id=str(payload["park_id"]),
            desk_type=str(payload.get("desk_type", "hot_desk")),
            seat_count=int(payload.get("seat_count", 0)),
            event_ts=str(payload["event_ts"]),
            split=str(payload.get("split", "train")),
            converted=int(payload.get("converted", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "booking_id": self.booking_id,
            "team_id": self.team_id,
            "park_id": self.park_id,
            "desk_type": self.desk_type,
            "seat_count": self.seat_count,
            "event_ts": self.event_ts,
            "split": self.split,
            "converted": self.converted,
        }


@dataclass(frozen=True)
class EncodedSample:
    """One encoded booking row carrying OOF rates and leakage metadata."""

    booking_id: str
    team_id: str
    park_id: str
    split: str
    fold_id: int
    team_oof_conv_rate: float
    park_oof_conv_rate: float
    leakage_blocked: bool
    reason_code: str
    event_ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "booking_id": self.booking_id,
            "team_id": self.team_id,
            "park_id": self.park_id,
            "split": self.split,
            "fold_id": self.fold_id,
            "team_oof_conv_rate": self.team_oof_conv_rate,
            "park_oof_conv_rate": self.park_oof_conv_rate,
            "leakage_blocked": self.leakage_blocked,
            "reason_code": self.reason_code,
            "event_ts": self.event_ts,
        }


@dataclass(frozen=True)
class OOFEncodingReport:
    """Aggregate output of the OOF shield."""

    encoded_samples: tuple[EncodedSample, ...]
    fit_sample_count: int
    blocked_count: int
    global_train_prior: float
    violations: tuple[EncodedSample, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoded_samples": [s.to_dict() for s in self.encoded_samples],
            "fit_sample_count": self.fit_sample_count,
            "blocked_count": self.blocked_count,
            "global_train_prior": self.global_train_prior,
            "violations": [v.to_dict() for v in self.violations],
        }

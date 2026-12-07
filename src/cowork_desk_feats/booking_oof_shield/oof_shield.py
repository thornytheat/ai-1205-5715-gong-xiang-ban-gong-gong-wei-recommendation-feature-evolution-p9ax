"""Deterministic grouped out-of-fold encoding with temporal leakage protection."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.hub_sqlite import (
    LeakageGuardError,
    ReasonCode,
)
from cowork_desk_feats.booking_oof_shield.contracts import (
    BookingEventRecord,
    EncodedSample,
    OOFEncodingReport,
)


def parse_ts_utc(value: str) -> datetime:
    """Parse RFC3339 (Z or offset) into an aware UTC datetime."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def deterministic_fold(seed: int, team_id: str, num_folds: int) -> int:
    """f(team_id) = int(SHA256(seed || team_id)[:12], 16) mod K."""
    digest = hashlib.sha256(f"{seed}||{team_id}".encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) % num_folds


class _GroupStat:
    __slots__ = ("positive", "total")

    def __init__(self) -> None:
        self.positive = 0
        self.total = 0


class _FoldAggregate:
    """Per-fold totals used to compute the out-of-fold prior."""

    __slots__ = ("positive", "total")

    def __init__(self) -> None:
        self.positive = 0
        self.total = 0


class BookingOOFShieldService:
    """Stateless OOF encoder; all hashing is seeded and deterministic."""

    def __init__(
        self,
        num_folds: int = 5,
        smoothing_weight: float = 8.0,
        seed: int = 5715,
    ) -> None:
        if num_folds < 2:
            raise ValueError("num_folds must be >= 2")
        self.num_folds = num_folds
        self.smoothing_weight = float(smoothing_weight)
        self.seed = int(seed)

    def encode_bookings(
        self,
        records: Sequence[BookingEventRecord] | Sequence[dict[str, Any]],
        cutoff_ts: str,
        strict_reject_contaminated_fit: bool = False,
    ) -> OOFEncodingReport:
        rows = [
            r if isinstance(r, BookingEventRecord) else BookingEventRecord.from_dict(r)
            for r in records
        ]
        cutoff = parse_ts_utc(cutoff_ts)

        fit_rows: list[BookingEventRecord] = []
        violations: list[EncodedSample] = []
        # The fit window is defined by split=train AND event_ts < cutoff; every
        # row outside that window is blocked from contributing any statistic.
        for row in rows:
            if row.split == "train" and parse_ts_utc(row.event_ts) >= cutoff:
                sample = self._blocked_sample(row)
                violations.append(sample)
                if strict_reject_contaminated_fit:
                    raise LeakageGuardError(
                        f"Contaminated fit row {row.booking_id} at {row.event_ts}",
                    )
                continue
            if row.split == "train":
                fit_rows.append(row)

        fold_of_team: dict[str, int] = {
            row.team_id: deterministic_fold(self.seed, row.team_id, self.num_folds)
            for row in rows
        }

        # Fold-level priors over the clean fit set.
        fold_agg = {fold: _FoldAggregate() for fold in range(self.num_folds)}
        # (group_key, fold) -> stats over fit rows in that fold.
        team_stats: dict[tuple[str, int], _GroupStat] = defaultdict(_GroupStat)
        park_stats: dict[tuple[str, int], _GroupStat] = defaultdict(_GroupStat)
        total_positive = 0
        for row in fit_rows:
            fold = fold_of_team[row.team_id]
            label = max(0, min(1, int(row.converted)))
            total_positive += label
            fold_agg[fold].positive += label
            fold_agg[fold].total += 1
            team_stats[(row.team_id, fold)].positive += label
            team_stats[(row.team_id, fold)].total += 1
            park_stats[(row.park_id, fold)].positive += label
            park_stats[(row.park_id, fold)].total += 1

        global_prior = (total_positive / len(fit_rows)) if fit_rows else 0.0

        def oof_rate(
            stats: dict[tuple[str, int], _GroupStat],
            group_key: str,
            own_fold: int,
        ) -> float:
            positive = 0
            total = 0
            fold_positive = 0
            fold_total = 0
            for fold in range(self.num_folds):
                if fold == own_fold:
                    continue
                stat = stats.get((group_key, fold))
                if stat is not None:
                    positive += stat.positive
                    total += stat.total
                fold_positive += fold_agg[fold].positive
                fold_total += fold_agg[fold].total
            prior = (fold_positive / fold_total) if fold_total > 0 else global_prior
            m = self.smoothing_weight
            return (positive + m * prior) / (total + m)

        samples: list[EncodedSample] = []
        blocked_by_id = {v.booking_id: v for v in violations}
        for row in rows:
            if row.booking_id in blocked_by_id:
                samples.append(blocked_by_id[row.booking_id])
                continue
            fold = fold_of_team[row.team_id]
            if row.split == "train":
                team_rate = oof_rate(team_stats, row.team_id, fold)
                park_rate = oof_rate(park_stats, row.park_id, fold)
                reason = ReasonCode.OK
            else:
                # Non-train rows never contribute to any fit statistic.
                team_rate = oof_rate(team_stats, row.team_id, fold)
                park_rate = oof_rate(park_stats, row.park_id, fold)
                reason = ReasonCode.TEST_SPLIT_CONTAMINATION
            samples.append(
                EncodedSample(
                    booking_id=row.booking_id,
                    team_id=row.team_id,
                    park_id=row.park_id,
                    split=row.split,
                    fold_id=fold,
                    team_oof_conv_rate=team_rate,
                    park_oof_conv_rate=park_rate,
                    leakage_blocked=False,
                    reason_code=reason,
                    event_ts=row.event_ts,
                )
            )

        # Any row that cannot enter the fit window (future train OR non-train
        # split) counts as blocked from the training statistics.
        blocked_count = len(rows) - len(fit_rows)
        return OOFEncodingReport(
            encoded_samples=tuple(samples),
            fit_sample_count=len(fit_rows),
            blocked_count=blocked_count,
            global_train_prior=global_prior,
            violations=tuple(violations),
        )

    def _blocked_sample(self, row: BookingEventRecord) -> EncodedSample:
        fold = deterministic_fold(self.seed, row.team_id, self.num_folds)
        return EncodedSample(
            booking_id=row.booking_id,
            team_id=row.team_id,
            park_id=row.park_id,
            split=row.split,
            fold_id=fold,
            team_oof_conv_rate=0.0,
            park_oof_conv_rate=0.0,
            leakage_blocked=True,
            reason_code=ReasonCode.FUTURE_BOOKING_LEAKAGE,
            event_ts=row.event_ts,
        )

    def audit_leakage(
        self,
        records: Sequence[BookingEventRecord] | Sequence[dict[str, Any]],
        cutoff_ts: str,
    ) -> dict[str, Any]:
        """Lightweight audit returning fit and blocked sample counts."""
        report = self.encode_bookings(records, cutoff_ts=cutoff_ts)
        return {
            "fit_sample_count": report.fit_sample_count,
            "blocked_count": report.blocked_count,
            "reason_codes": [v.reason_code for v in report.violations],
        }

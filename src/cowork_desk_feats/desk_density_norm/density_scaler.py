"""Numerically stable Welford/Chan standardization and Decimal reference stats."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Sequence


def naive_one_pass_variance(values: Sequence[float]) -> float:
    """Intentionally naive E[x^2] - E[x]^2 (suffers catastrophic cancellation)."""
    if len(values) < 2:
        return 0.0
    n = len(values)
    mean = sum(values) / n
    mean_sq = sum(v * v for v in values) / n
    return mean_sq - mean * mean


def decimal_reference_stats(
    values: Sequence[float],
    eps: float = 1e-8,
) -> tuple[float, float, float]:
    """High-precision Decimal reference mean, population variance, and safe std."""
    decimals = [Decimal(str(v)) for v in values]
    n = Decimal(len(decimals))
    mean = sum(decimals) / n
    variance = sum((d - mean) ** 2 for d in decimals) / n
    std_safe = (variance + Decimal(str(eps))).sqrt()
    return float(mean), float(variance), float(std_safe)


@dataclass
class FinalizedStats:
    """Finalized statistics for one metric."""

    metric_name: str
    count: int
    mean: float
    variance: float
    std_safe: float
    is_zero_variance: bool
    reason_code: str
    eps: float
    zero_var_threshold: float

    def to_dict(self) -> dict:
        return {
            "metric_name": self.metric_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_safe": self.std_safe,
            "is_zero_variance": self.is_zero_variance,
            "reason_code": self.reason_code,
            "eps": self.eps,
            "zero_var_threshold": self.zero_var_threshold,
        }


class WelfordAccumulator:
    """Online Welford accumulator supporting Chan parallel merge."""

    def __init__(
        self,
        metric_name: str,
        eps: float = 1e-8,
        zero_var_threshold: float = 1e-12,
    ) -> None:
        self.metric_name = metric_name
        self.eps = eps
        self.zero_var_threshold = zero_var_threshold
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> "WelfordAccumulator":
        for value in values:
            self.update(float(value))
        return self

    def merge(self, other: "WelfordAccumulator") -> "WelfordAccumulator":
        """Chan's parallel combine; returns a new accumulator without mutation."""
        if other.count == 0:
            return WelfordAccumulator._copy(self)
        if self.count == 0:
            return WelfordAccumulator._copy(other)
        n_a, n_b = self.count, other.count
        n_total = n_a + n_b
        delta = other.mean - self.mean
        merged_mean = self.mean + delta * n_b / n_total
        merged_m2 = self.m2 + other.m2 + delta * delta * n_a * n_b / n_total
        merged = WelfordAccumulator(self.metric_name, self.eps, self.zero_var_threshold)
        merged.count = n_total
        merged.mean = merged_mean
        merged.m2 = merged_m2
        return merged

    @staticmethod
    def _copy(source: "WelfordAccumulator") -> "WelfordAccumulator":
        clone = WelfordAccumulator(source.metric_name, source.eps, source.zero_var_threshold)
        clone.count = source.count
        clone.mean = source.mean
        clone.m2 = source.m2
        return clone

    def finalize(self) -> FinalizedStats:
        if self.count == 0:
            return FinalizedStats(
                metric_name=self.metric_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std_safe=math.sqrt(self.eps),
                is_zero_variance=True,
                reason_code="ZERO_VARIANCE_COLLAPSED",
                eps=self.eps,
                zero_var_threshold=self.zero_var_threshold,
            )
        variance = max(0.0, self.m2 / self.count)
        collapsed = self.count < 2 or variance <= self.zero_var_threshold
        from cowork_desk_feats.core.hub_sqlite import ReasonCode

        return FinalizedStats(
            metric_name=self.metric_name,
            count=self.count,
            mean=self.mean,
            variance=0.0 if collapsed else variance,
            std_safe=math.sqrt(variance + self.eps),
            is_zero_variance=collapsed,
            reason_code=ReasonCode.ZERO_VARIANCE_COLLAPSED if collapsed else ReasonCode.OK,
            eps=self.eps,
            zero_var_threshold=self.zero_var_threshold,
        )

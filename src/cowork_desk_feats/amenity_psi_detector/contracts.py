"""PSI / JS divergence and safe slice evaluation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PSIResult:
    """Distribution drift result for one feature."""

    feature_name: str
    psi_score: float
    js_divergence: float
    alert_level: str
    is_degenerate: bool
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "psi_score": self.psi_score,
            "js_divergence": self.js_divergence,
            "alert_level": self.alert_level,
            "is_degenerate": self.is_degenerate,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class SliceEvaluation:
    """Safe classification metrics for one query slice."""

    slice_name: str
    total_samples: int
    positive_count: int
    negative_count: int
    raw_accuracy: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    is_degenerate: bool
    reason_code: str
    threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_name": self.slice_name,
            "total_samples": self.total_samples,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "raw_accuracy": self.raw_accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "pr_auc": self.pr_auc,
            "is_degenerate": self.is_degenerate,
            "reason_code": self.reason_code,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class DriftSummary:
    """Aggregated drift and slice report."""

    feature_results: tuple[PSIResult, ...]
    slice_reports: tuple[SliceEvaluation, ...]
    alert_features: tuple[str, ...]
    empty_slice_count: int
    all_negative_bucket_count: int
    single_class_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_results": [r.to_dict() for r in self.feature_results],
            "slice_reports": [r.to_dict() for r in self.slice_reports],
            "alert_features": list(self.alert_features),
            "empty_slice_count": self.empty_slice_count,
            "all_negative_bucket_count": self.all_negative_bucket_count,
            "single_class_count": self.single_class_count,
        }

"""PSI/JS drift detection and degenerate-safe slice evaluation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from cowork_desk_feats.core.hub_sqlite import ReasonCode
from cowork_desk_feats.amenity_psi_detector.contracts import (
    DriftSummary,
    PSIResult,
    SliceEvaluation,
)


def _safe_distribution(buckets: Sequence[float], eps_floor: float) -> list[float] | None:
    """Floor-clip and renormalize; return None for empty/all-zero distributions."""
    if not buckets or sum(float(b) for b in buckets) <= 0.0:
        return None
    floored = [max(float(b), eps_floor) for b in buckets]
    total = sum(floored)
    return [b / total for b in floored]


def psi_score(baseline: Sequence[float], current: Sequence[float], eps_floor: float) -> float:
    p = _safe_distribution(baseline, eps_floor)
    q = _safe_distribution(current, eps_floor)
    if p is None or q is None:
        return 0.0
    return sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))


def js_divergence(baseline: Sequence[float], current: Sequence[float], eps_floor: float) -> float:
    p = _safe_distribution(baseline, eps_floor)
    q = _safe_distribution(current, eps_floor)
    if p is None or q is None:
        return 0.0
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]

    def kl(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(ai * math.log(ai / bi) for ai, bi in zip(a, b) if ai > 0.0)

    return 0.5 * (kl(p, m) + kl(q, m))


def average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Stepwise average precision over score-ranked samples."""
    pairs = sorted(
        ((float(score), int(label)) for label, score in zip(y_true, y_score)),
        key=lambda item: item[0],
        reverse=True,
    )
    positives = sum(label for _, label in pairs)
    if positives == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


class AmenityPSIDetectorService:
    """Stateless PSI/JS drift detector and safe slice evaluator."""

    def __init__(
        self,
        eps_floor: float = 1e-6,
        warn_threshold: float = 0.15,
        alert_threshold: float = 0.25,
    ) -> None:
        self.eps_floor = float(eps_floor)
        self.warn_threshold = float(warn_threshold)
        self.alert_threshold = float(alert_threshold)

    def check_feature_psi(
        self,
        feature_name: str,
        baseline_buckets: Sequence[float],
        current_buckets: Sequence[float],
    ) -> PSIResult:
        if (
            not baseline_buckets
            or not current_buckets
            or sum(float(b) for b in baseline_buckets) <= 0.0
            or sum(float(b) for b in current_buckets) <= 0.0
        ):
            return PSIResult(
                feature_name=feature_name,
                psi_score=0.0,
                js_divergence=0.0,
                alert_level="degenerate",
                is_degenerate=True,
                reason_code=ReasonCode.EMPTY_SLICE,
            )
        psi = psi_score(baseline_buckets, current_buckets, self.eps_floor)
        js = js_divergence(baseline_buckets, current_buckets, self.eps_floor)
        if psi >= self.alert_threshold:
            level = "alert"
        elif psi >= self.warn_threshold:
            level = "warn"
        else:
            level = "ok"
        return PSIResult(
            feature_name=feature_name,
            psi_score=psi,
            js_divergence=js,
            alert_level=level,
            is_degenerate=False,
            reason_code=ReasonCode.OK,
        )

    def evaluate_slice(
        self,
        slice_name: str,
        y_true: Sequence[int],
        y_score: Sequence[float] | None = None,
        threshold: float = 0.5,
    ) -> SliceEvaluation:
        scores = list(y_score) if y_score is not None else []
        labels = [int(v) for v in y_true]
        n = len(labels)
        if n == 0:
            return SliceEvaluation(
                slice_name=slice_name,
                total_samples=0,
                positive_count=0,
                negative_count=0,
                raw_accuracy=0.0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                pr_auc=0.0,
                is_degenerate=True,
                reason_code=ReasonCode.EMPTY_SLICE,
                threshold=threshold,
            )
        positives = sum(1 for label in labels if label == 1)
        negatives = n - positives
        if negatives == 0:
            return SliceEvaluation(
                slice_name=slice_name,
                total_samples=n,
                positive_count=positives,
                negative_count=0,
                raw_accuracy=positives / n,
                precision=1.0 if positives else 0.0,
                recall=1.0 if positives else 0.0,
                f1=1.0 if positives else 0.0,
                pr_auc=1.0 if positives else 0.0,
                is_degenerate=True,
                reason_code=ReasonCode.SINGLE_CLASS_DEGENERATE,
                threshold=threshold,
            )
        if positives == 0:
            correct = sum(1 for score in scores if float(score) < threshold)
            return SliceEvaluation(
                slice_name=slice_name,
                total_samples=n,
                positive_count=0,
                negative_count=negatives,
                raw_accuracy=correct / n,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                pr_auc=0.0,
                is_degenerate=True,
                reason_code=ReasonCode.ALL_NEGATIVE_BUCKET,
                threshold=threshold,
            )

        predictions = [1 if float(score) >= threshold else 0 for score in scores]
        tp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 1)
        tn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 0)
        fp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 0)
        fn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 1)
        accuracy = (tp + tn) / n
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        pr_auc = average_precision(labels, scores)
        return SliceEvaluation(
            slice_name=slice_name,
            total_samples=n,
            positive_count=positives,
            negative_count=negatives,
            raw_accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            pr_auc=pr_auc,
            is_degenerate=False,
            reason_code=ReasonCode.OK,
            threshold=threshold,
        )

    def evaluate_drift_and_slices(
        self,
        baseline_buckets: Mapping[str, Sequence[float]],
        current_buckets: Mapping[str, Sequence[float]],
        slices: Mapping[str, Mapping[str, Any]] | None = None,
        threshold: float = 0.5,
    ) -> DriftSummary:
        feature_results: list[PSIResult] = []
        alert_features: list[str] = []
        for feature_name in sorted(set(baseline_buckets) | set(current_buckets)):
            result = self.check_feature_psi(
                feature_name,
                baseline_buckets.get(feature_name, ()),
                current_buckets.get(feature_name, ()),
            )
            feature_results.append(result)
            if result.alert_level == "alert":
                alert_features.append(feature_name)

        slice_reports: list[SliceEvaluation] = []
        empty_count = 0
        all_negative_count = 0
        single_class_count = 0
        for slice_name in sorted((slices or {}).keys()):
            spec = slices[slice_name]
            report = self.evaluate_slice(
                slice_name,
                y_true=spec.get("y_true", []),
                y_score=spec.get("y_score", []),
                threshold=float(spec.get("threshold", threshold)),
            )
            slice_reports.append(report)
            if report.reason_code == ReasonCode.EMPTY_SLICE:
                empty_count += 1
            elif report.reason_code == ReasonCode.ALL_NEGATIVE_BUCKET:
                all_negative_count += 1
            elif report.reason_code == ReasonCode.SINGLE_CLASS_DEGENERATE:
                single_class_count += 1

        return DriftSummary(
            feature_results=tuple(feature_results),
            slice_reports=tuple(slice_reports),
            alert_features=tuple(alert_features),
            empty_slice_count=empty_count,
            all_negative_bucket_count=all_negative_count,
            single_class_count=single_class_count,
        )

"""Welford density normalization service with generation-scoped caching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from cowork_desk_feats.core.hub_sqlite import (
    ReasonCode,
    cache_get,
    cache_list_entries,
    cache_mark_stale,
    cache_put,
    canonical_json,
    connect_wal,
    ensure_core_schema,
)
from cowork_desk_feats.desk_density_norm.contracts import (
    DensityNormalizationReport,
    NormalizedRow,
    OccupancyObservation,
)
from cowork_desk_feats.desk_density_norm.density_scaler import (
    FinalizedStats,
    WelfordAccumulator,
)
from cowork_desk_feats.hub_schema_vault.contracts import FeatureViewGeneration

_STAGE = "desk_density_norm"


class DeskDensityNormService:
    """Fit Welford statistics per metric and emit z-scores with cache support."""

    def __init__(
        self,
        db_path: str | Path,
        eps: float = 1e-8,
        zero_var_threshold: float = 1e-12,
    ) -> None:
        self.db_path = Path(db_path)
        self.eps = eps
        self.zero_var_threshold = zero_var_threshold
        with connect_wal(self.db_path) as conn:
            ensure_core_schema(conn)

    @staticmethod
    def _generation_parts(
        generation: FeatureViewGeneration | None,
        generation_id: str | None,
        generation_hash: str | None,
    ) -> tuple[str, str]:
        if generation is not None:
            return generation.generation_id, generation.resolved_hash()
        return generation_id or "unscoped", generation_hash or "unscoped"

    def _cache_key(
        self,
        observations: Sequence[OccupancyObservation],
        generation_hash: str,
    ) -> str:
        from cowork_desk_feats.core.hub_sqlite import sha256_text

        payload = {
            "observations": [o.to_dict() for o in observations],
            "eps": self.eps,
            "zero_var_threshold": self.zero_var_threshold,
            "generation_hash": generation_hash,
        }
        return sha256_text(canonical_json(payload))

    def fit_and_normalize(
        self,
        observations: Iterable[OccupancyObservation] | Sequence[dict[str, Any]],
        generation: FeatureViewGeneration | None = None,
        generation_id: str | None = None,
        generation_hash: str | None = None,
        use_cache: bool = False,
    ) -> DensityNormalizationReport:
        obs_list = [
            o if isinstance(o, OccupancyObservation) else OccupancyObservation.from_dict(o)
            for o in observations
        ]
        gen_id, gen_hash = self._generation_parts(generation, generation_id, generation_hash)
        cache_key = self._cache_key(obs_list, gen_hash)
        config_hash = canonical_json(
            {"eps": self.eps, "zero_var_threshold": self.zero_var_threshold}
        )

        if use_cache:
            with connect_wal(self.db_path) as conn:
                cached = cache_get(conn, _STAGE, cache_key)
            if cached is not None and cached["status"] == "valid":
                return _report_from_payload(json.loads(cached["payload_json"]))

        report = self._compute(obs_list, gen_id, gen_hash)
        if use_cache:
            with connect_wal(self.db_path) as conn:
                cache_put(
                    conn,
                    _STAGE,
                    cache_key,
                    gen_id,
                    gen_hash,
                    config_hash,
                    json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
                )
        return report

    def _compute(
        self,
        observations: Sequence[OccupancyObservation],
        generation_id: str,
        generation_hash: str,
    ) -> DensityNormalizationReport:
        accumulators: dict[str, WelfordAccumulator] = {}
        grouped: dict[str, list[OccupancyObservation]] = {}
        for obs in observations:
            acc = accumulators.setdefault(
                obs.metric_name,
                WelfordAccumulator(obs.metric_name, self.eps, self.zero_var_threshold),
            )
            acc.update(obs.value)
            grouped.setdefault(obs.metric_name, []).append(obs)

        stats: dict[str, FinalizedStats] = {
            name: acc.finalize() for name, acc in accumulators.items()
        }
        rows: list[NormalizedRow] = []
        for metric_name, metric_obs in grouped.items():
            stat = stats[metric_name]
            for obs in metric_obs:
                if stat.is_zero_variance:
                    z_score = 0.0
                    reason = ReasonCode.ZERO_VARIANCE_COLLAPSED
                else:
                    z_score = (obs.value - stat.mean) / stat.std_safe
                    reason = ReasonCode.OK
                rows.append(
                    NormalizedRow(
                        park_id=obs.park_id,
                        metric_name=metric_name,
                        raw_value=obs.value,
                        z_score=z_score,
                        reason_code=reason,
                        desk_type=obs.desk_type,
                        observed_ts=obs.observed_ts,
                    )
                )
        collapsed = tuple(name for name, stat in stats.items() if stat.is_zero_variance)
        return DensityNormalizationReport(
            generation_id=generation_id,
            generation_hash=generation_hash,
            stats_by_metric=stats,
            normalized_rows=tuple(rows),
            collapsed_metrics=collapsed,
            cache_hit=False,
            fit_sample_count=len(observations),
        )

    def invalidate_cache(self, active_generation_hash: str) -> int:
        with connect_wal(self.db_path) as conn:
            return cache_mark_stale(conn, active_generation_hash)

    def get_cache_entries(self) -> list[dict[str, Any]]:
        with connect_wal(self.db_path) as conn:
            return cache_list_entries(conn, _STAGE)


def _report_from_payload(payload: dict[str, Any]) -> DensityNormalizationReport:
    stats = {
        name: FinalizedStats(
            metric_name=item["metric_name"],
            count=int(item["count"]),
            mean=float(item["mean"]),
            variance=float(item["variance"]),
            std_safe=float(item["std_safe"]),
            is_zero_variance=bool(item["is_zero_variance"]),
            reason_code=item["reason_code"],
            eps=float(item["eps"]),
            zero_var_threshold=float(item["zero_var_threshold"]),
        )
        for name, item in payload["stats_by_metric"].items()
    }
    rows = tuple(
        NormalizedRow(
            park_id=item["park_id"],
            metric_name=item["metric_name"],
            raw_value=float(item["raw_value"]),
            z_score=float(item["z_score"]),
            reason_code=item["reason_code"],
            desk_type=item.get("desk_type", "hot_desk"),
            observed_ts=item.get("observed_ts"),
        )
        for item in payload["normalized_rows"]
    )
    return DensityNormalizationReport(
        generation_id=payload["generation_id"],
        generation_hash=payload["generation_hash"],
        stats_by_metric=stats,
        normalized_rows=rows,
        collapsed_metrics=tuple(payload["collapsed_metrics"]),
        cache_hit=True,
        fit_sample_count=int(payload.get("fit_sample_count", len(rows))),
    )

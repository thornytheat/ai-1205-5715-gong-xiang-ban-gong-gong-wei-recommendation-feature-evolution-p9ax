"""Temperature-calibrated cold-park bridge with OOD rejection gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.hub_sqlite import (
    ReasonCode,
    cache_get,
    cache_mark_stale,
    cache_put,
    canonical_json,
    connect_wal,
    ensure_core_schema,
    sha256_text,
)
from cowork_desk_feats.hub_schema_vault.contracts import FeatureViewGeneration
from cowork_desk_feats.new_park_fallback.contracts import (
    AnchorIndex,
    AnchorMatch,
    CampusAmenityProfile,
    ColdParkDecision,
    FEATURE_FIELD_NAMES,
)

_STAGE = "new_park_fallback"
_STD_FLOOR = 1e-8


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_term = math.exp(-value)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(value)
    return exp_term / (1.0 + exp_term)


@dataclass
class _ResolvedAnchor:
    profile: CampusAmenityProfile
    z_vector: tuple[float, ...]


class _RuntimeIndex:
    """In-memory standardized anchor index plus persistence metadata."""

    def __init__(
        self,
        anchor: AnchorIndex,
        anchors: list[_ResolvedAnchor],
        temperature: float,
        ood_z_threshold: float,
        min_confidence: float,
        top_k: int,
    ) -> None:
        self.anchor = anchor
        self.anchors = anchors
        self.temperature = temperature
        self.ood_z_threshold = ood_z_threshold
        self.min_confidence = min_confidence
        self.top_k = top_k

    @property
    def global_prior_ctr(self) -> float:
        return self.anchor.global_prior_ctr

    @property
    def cache_hit(self) -> bool:
        return self.anchor.cache_hit


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class NewParkFallbackService:
    """Build mature-park anchor indexes and resolve calibrated cold-park CTR."""

    def __init__(
        self,
        db_path: str | Path,
        min_warm_bookings: int = 12,
        temperature: float = 1.65,
        ood_z_threshold: float = 4.25,
        min_calibrated_confidence: float = 0.35,
        top_k_anchors: int = 3,
    ) -> None:
        self.db_path = Path(db_path)
        self.min_warm_bookings = int(min_warm_bookings)
        self.temperature = float(temperature)
        self.ood_z_threshold = float(ood_z_threshold)
        self.min_calibrated_confidence = float(min_calibrated_confidence)
        self.top_k_anchors = int(top_k_anchors)
        with connect_wal(self.db_path) as conn:
            ensure_core_schema(conn)

    # ------------------------------------------------------------- index build
    def build_index(
        self,
        profiles: Sequence[CampusAmenityProfile] | Sequence[dict[str, Any]],
        generation: FeatureViewGeneration | None = None,
        generation_id: str | None = None,
        generation_hash: str | None = None,
        use_cache: bool = False,
    ) -> _RuntimeIndex:
        parks = [
            p if isinstance(p, CampusAmenityProfile) else CampusAmenityProfile.from_dict(p)
            for p in profiles
        ]
        gen_id, gen_hash = self._generation_parts(generation, generation_id, generation_hash)
        cache_key = sha256_text(
            canonical_json(
                {
                    "profiles": [p.to_dict() for p in parks],
                    "min_warm_bookings": self.min_warm_bookings,
                    "generation_hash": gen_hash,
                }
            )
        )
        config_hash = canonical_json(
            {
                "temperature": self.temperature,
                "ood_z_threshold": self.ood_z_threshold,
                "min_calibrated_confidence": self.min_calibrated_confidence,
                "top_k_anchors": self.top_k_anchors,
            }
        )
        if use_cache:
            with connect_wal(self.db_path) as conn:
                cached = cache_get(conn, _STAGE, cache_key)
            if cached is not None and cached["status"] == "valid":
                return self._runtime_from_payload(
                    json.loads(cached["payload_json"]), cache_hit=True, parks=parks
                )

        mature = [p for p in parks if p.warm_bookings >= self.min_warm_bookings]
        dim = len(FEATURE_FIELD_NAMES)
        matrix = [p.feature_vector() for p in mature]
        means = tuple(
            sum(row[d] for row in matrix) / len(matrix) if matrix else 0.0
            for d in range(dim)
        )
        stds_list: list[float] = []
        for d in range(dim):
            if len(matrix) >= 2:
                variance = sum((row[d] - means[d]) ** 2 for row in matrix) / len(matrix)
                stds_list.append(max(math.sqrt(max(0.0, variance)), _STD_FLOOR))
            else:
                stds_list.append(1.0)
        stds = tuple(stds_list)
        global_prior = (
            sum(p.historical_ctr for p in mature) / len(mature) if mature else 0.0
        )
        anchor_meta = AnchorIndex(
            generation_id=gen_id,
            generation_hash=gen_hash,
            global_prior_ctr=global_prior,
            means=means,
            stds=stds,
            cache_hit=False,
            anchor_park_ids=tuple(p.park_id for p in mature),
        )
        resolved_anchors = [
            _ResolvedAnchor(profile=p, z_vector=self._standardize(p.feature_vector(), means, stds))
            for p in mature
        ]
        runtime = _RuntimeIndex(
            anchor=anchor_meta,
            anchors=resolved_anchors,
            temperature=self.temperature,
            ood_z_threshold=self.ood_z_threshold,
            min_confidence=self.min_calibrated_confidence,
            top_k=self.top_k_anchors,
        )
        if use_cache:
            payload = self._cache_payload(runtime)
            with connect_wal(self.db_path) as conn:
                cache_put(conn, _STAGE, cache_key, gen_id, gen_hash, config_hash, payload)
        return runtime

    @staticmethod
    def _standardize(
        values: Sequence[float],
        means: Sequence[float],
        stds: Sequence[float],
    ) -> tuple[float, ...]:
        return tuple((v - m) / s for v, m, s in zip(values, means, stds))

    # ------------------------------------------------------------- cold resolve
    def resolve_cold_park(
        self,
        profile: CampusAmenityProfile | dict[str, Any],
        index: _RuntimeIndex,
    ) -> ColdParkDecision:
        park = (
            profile
            if isinstance(profile, CampusAmenityProfile)
            else CampusAmenityProfile.from_dict(profile)
        )
        if park.warm_bookings >= self.min_warm_bookings:
            return ColdParkDecision(
                park_id=park.park_id,
                fallback_tier="WARM_PARK_DIRECT",
                reason_code=ReasonCode.WARM_PARK_DIRECT,
                estimated_ctr=float(park.historical_ctr),
                calibrated_confidence=1.0,
                ood_distance=0.0,
                is_ood=False,
                anchors=(),
            )

        z = self._standardize(park.feature_vector(), index.anchor.means, index.anchor.stds)
        ood_distance = math.sqrt(sum(zi * zi for zi in z) / len(z))

        similarities = sorted(
            (
                (_cosine(z, anchor.z_vector), anchor)
                for anchor in index.anchors
            ),
            key=lambda item: item[0],
            reverse=True,
        )[: index.top_k]
        logits = [4.0 * sim for sim, _ in similarities]
        exp_terms = [math.exp(logit / index.temperature) for logit in logits]
        denom = sum(exp_terms) or 1.0
        weights = [term / denom for term in exp_terms]
        anchor_matches = tuple(
            AnchorMatch(
                park_id=anchor.profile.park_id,
                cosine_similarity=sim,
                softmax_weight=weight,
                historical_ctr=float(anchor.profile.historical_ctr),
            )
            for (sim, anchor), weight in zip(similarities, weights)
        )
        calibrated_confidence = (
            sum(weight * _sigmoid(logit) for weight, logit in zip(weights, logits))
        ) * math.exp(-0.35 * max(0.0, ood_distance - 1.5))
        bridged_ctr = sum(
            weight * anchor.profile.historical_ctr
            for (_, anchor), weight in zip(similarities, weights)
        )

        rejected = (
            ood_distance > index.ood_z_threshold
            or calibrated_confidence < index.min_confidence
        )
        if rejected:
            return ColdParkDecision(
                park_id=park.park_id,
                fallback_tier="GLOBAL_PRIOR_FALLBACK",
                reason_code=ReasonCode.OOD_CAMPUS_REJECTED,
                estimated_ctr=float(index.global_prior_ctr),
                calibrated_confidence=calibrated_confidence,
                ood_distance=ood_distance,
                is_ood=True,
                anchors=anchor_matches,
            )
        return ColdParkDecision(
            park_id=park.park_id,
            fallback_tier="ANCHOR_PARK_BRIDGED",
            reason_code=ReasonCode.COLD_PARK_BRIDGED,
            estimated_ctr=float(bridged_ctr),
            calibrated_confidence=calibrated_confidence,
            ood_distance=ood_distance,
            is_ood=False,
            anchors=anchor_matches,
        )

    # --------------------------------------------------------- temperature ECE
    def calibrate_temperature(
        self,
        logits: Sequence[float],
        labels: Sequence[int],
        grid: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Grid-search a temperature T minimizing NLL; report ECE before/after."""
        if grid is None:
            grid = [1.0 + 0.05 * i for i in range(1, 61)]
        probs_before = [_sigmoid(logit) for logit in logits]

        def nll(temperature: float) -> float:
            total = 0.0
            for logit, label in zip(logits, labels):
                prob = _sigmoid(logit / temperature)
                prob = min(max(prob, 1e-12), 1.0 - 1e-12)
                total += -(label * math.log(prob) + (1 - label) * math.log(1.0 - prob))
            return total / len(logits)

        best_temperature = min(grid, key=nll)
        probs_after = [_sigmoid(logit / best_temperature) for logit in logits]
        ece_before = self._expected_calibration_error(labels, probs_before)
        ece_after = self._expected_calibration_error(labels, probs_after)
        return {
            "best_temperature": float(best_temperature),
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
            "nll_before": float(nll(1.0)),
            "nll_after": float(nll(best_temperature)),
        }

    @staticmethod
    def _expected_calibration_error(
        labels: Sequence[int],
        probs: Sequence[float],
        bins: int = 10,
    ) -> float:
        if not labels:
            return 0.0
        total = len(labels)
        ece = 0.0
        for bin_idx in range(bins):
            lower = bin_idx / bins
            upper = (bin_idx + 1) / bins
            members = [
                (label, prob)
                for label, prob in zip(labels, probs)
                if (prob >= lower and (prob < upper or bin_idx == bins - 1))
            ]
            if not members:
                continue
            bin_conf = sum(prob for _, prob in members) / len(members)
            bin_acc = sum(label for label, _ in members) / len(members)
            ece += (len(members) / total) * abs(bin_acc - bin_conf)
        return ece

    # --------------------------------------------------------------- cache ops
    def invalidate_cache(self, active_generation_hash: str) -> int:
        with connect_wal(self.db_path) as conn:
            return cache_mark_stale(conn, active_generation_hash)

    @staticmethod
    def _generation_parts(
        generation: FeatureViewGeneration | None,
        generation_id: str | None,
        generation_hash: str | None = None,
    ) -> tuple[str, str]:
        if generation is not None:
            return generation.generation_id, generation.resolved_hash()
        return generation_id or "unscoped", generation_hash or "unscoped"

    def _cache_payload(self, runtime: _RuntimeIndex) -> str:
        payload = {
            "anchor": runtime.anchor.to_dict(),
            "anchors": [
                {"profile": a.profile.to_dict(), "z_vector": list(a.z_vector)}
                for a in runtime.anchors
            ],
            "temperature": runtime.temperature,
            "ood_z_threshold": runtime.ood_z_threshold,
            "min_calibrated_confidence": runtime.min_confidence,
            "top_k_anchors": runtime.top_k,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _runtime_from_payload(
        self,
        payload: dict[str, Any],
        cache_hit: bool,
        parks: Sequence[CampusAmenityProfile],
    ) -> _RuntimeIndex:
        anchor_data = payload["anchor"]
        anchor = AnchorIndex(
            generation_id=anchor_data["generation_id"],
            generation_hash=anchor_data["generation_hash"],
            global_prior_ctr=float(anchor_data["global_prior_ctr"]),
            means=tuple(anchor_data["means"]),
            stds=tuple(anchor_data["stds"]),
            cache_hit=cache_hit,
            anchor_park_ids=tuple(anchor_data["anchor_park_ids"]),
        )
        anchors = [
            _ResolvedAnchor(
                profile=CampusAmenityProfile.from_dict(item["profile"]),
                z_vector=tuple(item["z_vector"]),
            )
            for item in payload["anchors"]
        ]
        return _RuntimeIndex(
            anchor=anchor,
            anchors=anchors,
            temperature=float(payload["temperature"]),
            ood_z_threshold=float(payload["ood_z_threshold"]),
            min_confidence=float(payload["min_calibrated_confidence"]),
            top_k=int(payload["top_k_anchors"]),
        )

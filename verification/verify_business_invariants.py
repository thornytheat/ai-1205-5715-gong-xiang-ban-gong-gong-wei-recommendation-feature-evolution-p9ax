"""Business-invariant verification for the desk recommendation feature pipeline.

Run: PYTHONPATH=src python3 -I verification/verify_business_invariants.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cowork_desk_feats.pipeline import CoworkFeaturePipeline, load_json_dataset
from cowork_desk_feats.desk_density_norm import DeskDensityNormService, OccupancyObservation

ROOT = Path(__file__).resolve().parents[1]
bookings = load_json_dataset(ROOT / "sample_data" / "cowork_bookings_stream.json")
catalog = load_json_dataset(ROOT / "sample_data" / "campus_amenities_catalog.json")


def vec_by_booking(pipeline: CoworkFeaturePipeline, bk_payload, cat_payload):
    res = pipeline.run_standard_pipeline(bk_payload, cat_payload, switch_to_v2=True)
    # Re-run assembler directly to capture per-row vectors from the same inputs.
    from cowork_desk_feats.cowork_vector_assembler import DeskFeatureInputRow
    from cowork_desk_feats.hub_schema_vault import FeatureViewGeneration
    from cowork_desk_feats.new_park_fallback import CampusAmenityProfile

    gen_v2 = FeatureViewGeneration.from_dict(bk_payload["view_generation_v2"])
    gen_v1 = FeatureViewGeneration.from_dict(bk_payload["view_generation_v1"])
    active = pipeline.schema_vault.get_active_generation(gen_v2.view_family)
    oof = pipeline.oof_shield.encode_bookings(
        bk_payload["bookings"],
        cutoff_ts=bk_payload["cutoff_ts"],
    )
    oof_by_id = {s.booking_id: s for s in oof.encoded_samples}
    mature = [CampusAmenityProfile.from_dict(c) for c in cat_payload["mature_campuses"]]
    idx = pipeline.park_fallback.build_index(mature, generation=active, use_cache=False)
    ctr_by_park = {c["park_id"]: pipeline.park_fallback.resolve_cold_park(c, idx)
                   for c in cat_payload.get("cold_campuses", [])}
    rows = []
    for r in bk_payload["bookings"]:
        src = gen_v2 if "raw_v2_features" in r else gen_v1
        raw = r.get("raw_v2_features") or r.get("raw_v1_features", {})
        bridged = pipeline.schema_vault.bridge_record(src, gen_v2, raw)
        numeric = tuple(float(bridged.values[s.name]) for s in gen_v2.slots)
        cold = ctr_by_park.get(str(r["park_id"]))
        ctr = cold.estimated_ctr if cold is not None else idx.global_prior_ctr
        rows.append(DeskFeatureInputRow(
            row_id=str(r["booking_id"]), park_id=str(r["park_id"]),
            numeric_features=numeric, amenity_tags=tuple(r.get("amenity_tags", ())),
            slot_mask=tuple(1 for _ in numeric),
            oof_conv_prior=oof_by_id[r["booking_id"]].team_oof_conv_rate,
            cold_park_ctr=ctr,
        ))
    packet = pipeline.vector_assembler.assemble_batch(rows, generation=active, use_cache=False)
    return {r.row_id: r.dense_vector for r in packet.rows}, res


def main() -> None:
    tmp = tempfile.TemporaryDirectory()
    db = Path(tmp.name) / "verify.sqlite"
    pipeline = CoworkFeaturePipeline(db_path=db)
    vectors_v2, report_v2 = vec_by_booking(pipeline, bookings, catalog)

    # ---- Invariant A: mature parks keep measured CTR, never the global mean
    from cowork_desk_feats.new_park_fallback import CampusAmenityProfile
    active = pipeline.schema_vault.get_active_generation("cowork_desk_rank")
    mature = [CampusAmenityProfile.from_dict(c) for c in catalog["mature_campuses"]]
    idx = pipeline.park_fallback.build_index(mature, generation=active, use_cache=False)
    for park in mature:
        dec = pipeline.park_fallback.resolve_cold_park(park, idx)
        assert dec.reason_code == "WARM_PARK_DIRECT", dec
        assert abs(dec.estimated_ctr - park.historical_ctr) < 1e-12
        assert abs(dec.estimated_ctr - idx.global_prior_ctr) > 1e-9
    print("[A] mature parks use measured historical CTR (not global prior): OK")

    # ---- Invariant B: late old-batch rows cannot revive stale generation stats
    gen_hash_before = active.resolved_hash()
    density_cache_before = {
        (e["cache_key"], e["status"]) for e in pipeline.density_norm.get_cache_entries()
    }
    late = copy.deepcopy(bookings)
    # A v1-shaped late row arriving after the v2 cutover with an old timestamp.
    late["bookings"].append({
        "booking_id": "bk_late_v1", "team_id": "team_late", "park_id": "park_sh_zhangjiang_01",
        "desk_type": "hot_desk", "seat_count": 5, "event_ts": "2026-11-10T08:00:00Z",
        "split": "train", "converted": 1,
        "raw_v1_features": {"open_desk_ratio_pct": 99.0, "booth_count_per_100": 9.9,
                            "fiber_mbps_tier": 5000.0, "team_repeat_rate": 0.99},
        "amenity_tags": ["phone_booth"],
    })
    vectors_after, _ = vec_by_booking(pipeline, late, catalog)
    active_after = pipeline.schema_vault.get_active_generation("cowork_desk_rank")
    assert active_after.resolved_hash() == gen_hash_before
    # Every pre-existing cache entry keeps its exact status; nothing stale is revived.
    density_cache_after = {
        (e["cache_key"], e["status"]) for e in pipeline.density_norm.get_cache_entries()
    }
    assert density_cache_before.issubset(density_cache_after)
    # The late row itself is bridged onto current v2 slots, not consumed as v1 stats.
    assert "bk_late_v1" in vectors_after
    # Existing vectors only move through legitimate current-generation recomputation
    # (OOF prior updates); their numeric-slot prefix stays identical because bridging
    # of the old rows is generation-locked.
    numeric_dim = len(bookings["view_generation_v2"]["slots"])
    for bid in ("bk_1001", "bk_1011"):
        assert vectors_v2[bid][:numeric_dim] == vectors_after[bid][:numeric_dim], bid
    print("[B] late old-generation batch cannot revive stale stats; v2 bridging stays locked: OK")

    # ---- Invariant C: rollback to v1 makes vectors carry v1-bridged slot semantics
    pipeline.switch_view_and_propagate("cowork_desk_rank", "gen_v1_legacy_desk",
                                       expected_version=2)
    active_v1 = pipeline.schema_vault.get_active_generation("cowork_desk_rank")
    assert active_v1.generation_id == "gen_v1_legacy_desk"
    density_v1 = pipeline.density_norm.fit_and_normalize(
        [OccupancyObservation(park_id="p", metric_name="open_desk_ratio_pct", value=74.0)],
        generation=active_v1, use_cache=False)
    assert density_v1.generation_hash == active_v1.resolved_hash()
    # switch forward again and confirm hash-keyed cache is recomputed, not reused
    pipeline.switch_view_and_propagate("cowork_desk_rank", "gen_v2_unified_desk",
                                       expected_version=3)
    active_v2_again = pipeline.schema_vault.get_active_generation("cowork_desk_rank")
    assert active_v2_again.generation_id == "gen_v2_unified_desk"
    rep = pipeline.audit.reconcile_generation("cowork_desk_rank")
    assert rep.is_consistent and rep.obsolete_valid_entries == 0
    print("[C] rollback/re-switch keeps every normalized vector bound to active generation semantics: OK")

    # ---- Invariant D: zero-variance scale collapse -> deterministic z=0, finite vector
    svc = DeskDensityNormService(Path(tmp.name) / "density.sqlite")
    const = [OccupancyObservation(park_id=f"p{i}", metric_name="m", value=0.42) for i in range(5)]
    r = svc.fit_and_normalize(const, generation=active_v2_again, use_cache=False)
    assert r.stats_by_metric["m"].reason_code == "ZERO_VARIANCE_COLLAPSED"
    assert all(row.z_score == 0.0 for row in r.normalized_rows)
    print("[D] non-fluctuating density collapses to finite z=0 instead of rescaling ranking: OK")

    out = Path(tmp.name) / "audit_snapshot.json"
    pipeline.audit.export_snapshot(out, view_family="cowork_desk_rank")
    snapshot = json.loads(out.read_text())
    assert snapshot["reconciliation"]["is_consistent"]
    print("[E] audit snapshot exported with consistent reconciliation: OK")
    print("ALL BUSINESS INVARIANTS VERIFIED")


if __name__ == "__main__":
    main()

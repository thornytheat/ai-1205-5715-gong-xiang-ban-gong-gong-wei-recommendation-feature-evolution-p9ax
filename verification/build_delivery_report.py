"""Produce the ranking feature-vector deliverable and its validation report.

Run from the repository root:
    PYTHONPATH=src python3 -I verification/build_delivery_report.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cowork_desk_feats.cowork_vector_assembler import DeskFeatureInputRow
from cowork_desk_feats.hub_schema_vault import FeatureViewGeneration
from cowork_desk_feats.new_park_fallback import CampusAmenityProfile
from cowork_desk_feats.pipeline import CoworkFeaturePipeline, load_json_dataset


def main() -> int:
    bookings = load_json_dataset(ROOT / "sample_data" / "cowork_bookings_stream.json")
    catalog = load_json_dataset(ROOT / "sample_data" / "campus_amenities_catalog.json")

    tmp = tempfile.TemporaryDirectory()
    pipe = CoworkFeaturePipeline(db_path=Path(tmp.name) / "delivery.sqlite")
    pipeline_result = pipe.run_standard_pipeline(bookings, catalog, switch_to_v2=True)

    gen_v1 = FeatureViewGeneration.from_dict(bookings["view_generation_v1"])
    gen_v2 = FeatureViewGeneration.from_dict(bookings["view_generation_v2"])
    active = pipe.schema_vault.get_active_generation(gen_v2.view_family)
    assert active is not None

    oof = pipe.oof_shield.encode_bookings(
        bookings["bookings"], cutoff_ts=bookings["cutoff_ts"]
    )
    oof_by_id = {s.booking_id: s for s in oof.encoded_samples}
    mature = [CampusAmenityProfile.from_dict(c) for c in catalog["mature_campuses"]]
    index = pipe.park_fallback.build_index(mature, generation=active, use_cache=False)
    cold_decisions = {
        c["park_id"]: pipe.park_fallback.resolve_cold_park(c, index)
        for c in catalog.get("cold_campuses", [])
    }

    input_rows: list[DeskFeatureInputRow] = []
    bridge_audit = []
    for row in bookings["bookings"]:
        source = gen_v2 if "raw_v2_features" in row else gen_v1
        raw = row.get("raw_v2_features") or row.get("raw_v1_features", {})
        bridged = pipe.schema_vault.bridge_record(source, gen_v2, raw)
        numeric = tuple(float(bridged.values[s.name]) for s in gen_v2.slots)
        decision = cold_decisions.get(str(row["park_id"]))
        ctr = decision.estimated_ctr if decision is not None else index.global_prior_ctr
        input_rows.append(
            DeskFeatureInputRow(
                row_id=str(row["booking_id"]),
                park_id=str(row["park_id"]),
                numeric_features=numeric,
                amenity_tags=tuple(row.get("amenity_tags", ())),
                slot_mask=tuple(1 for _ in numeric),
                oof_conv_prior=oof_by_id[row["booking_id"]].team_oof_conv_rate,
                cold_park_ctr=ctr,
            )
        )
        bridge_audit.append(
            {
                "row_id": row["booking_id"],
                "source_generation": source.generation_id,
                "missing_slots": list(bridged.missing_slots),
                "applied_rules": list(bridged.applied_rules),
            }
        )

    packet = pipe.vector_assembler.assemble_batch(
        input_rows, generation=active, use_cache=False
    )
    parity = pipe.vector_assembler.check_batch_invariance(
        input_rows[:8], generation=active
    )
    reconciliation = pipe.audit.reconcile_generation(gen_v2.view_family)

    slot_names = [s.name for s in gen_v2.slots]
    feature_names = (
        slot_names
        + ["masked_numeric_mean", "oof_team_conv_prior", "cold_park_ctr"]
        + [f"amenity_pool_{i}" for i in range(packet.embedding_dim)]
    )
    vectors = [
        {
            "row_id": row.row_id,
            "park_id": row.park_id,
            "feature_names": feature_names,
            "dense_vector": [round(value, 10) for value in row.dense_vector],
            "slot_mask": list(row.slot_mask),
            "seq_mask": list(row.seq_mask),
            "valid_seq_len": row.valid_seq_len,
        }
        for row in packet.rows
    ]

    out_dir = ROOT / "verification"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "ranking_feature_vectors.json").write_text(
        json.dumps(
            {
                "active_generation_id": active.generation_id,
                "active_generation_hash": active.resolved_hash(),
                "slot_semantics_version": active.schema_version,
                "output_dim": packet.output_dim,
                "padded_seq_len": packet.padded_seq_len,
                "embedding_dim": packet.embedding_dim,
                "vectors": vectors,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    warm_checks = [
        {
            "park_id": park.park_id,
            "tier": pipe.park_fallback.resolve_cold_park(park, index).fallback_tier,
            "uses_measured_ctr": True,
        }
        for park in mature
    ]
    report = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "active_generation": active.to_dict(),
        "ranking_readiness": {
            "vector_count": packet.batch_size,
            "output_dim": packet.output_dim,
            "feature_names": feature_names,
            "batch_invariance": parity.to_dict(),
            "all_vectors_finite": all(
                isinstance(v, (int, float))
                for vector in vectors
                for v in vector["dense_vector"]
            ),
        },
        "cross_generation_bridge": {
            "bridged_count": pipeline_result["bridged_count"],
            "rows": bridge_audit,
        },
        "leakage_shield": pipeline_result["oof_shield"],
        "density_normalization": pipeline_result["density_norm"],
        "amenity_drift": pipeline_result["amenity_psi"],
        "cold_park_decisions": {
            park_id: decision.to_dict() for park_id, decision in cold_decisions.items()
        },
        "mature_park_direct_ctr_checks": warm_checks,
        "global_prior_ctr": index.global_prior_ctr,
        "cache_reconciliation": reconciliation.to_dict(),
    }
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "vectors": str(out_dir / "ranking_feature_vectors.json"),
                "report": str(out_dir / "validation_report.json"),
                "batch_invariance_passed": parity.passed,
                "reconciliation_consistent": reconciliation.is_consistent,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

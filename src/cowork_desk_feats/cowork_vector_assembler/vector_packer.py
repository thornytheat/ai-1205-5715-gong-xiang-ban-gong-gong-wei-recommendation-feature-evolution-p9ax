"""Deterministic amenity embeddings and mask-locked batch packing."""

from __future__ import annotations

import hashlib
import json
import math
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
from cowork_desk_feats.cowork_vector_assembler.contracts import (
    AssembledVectorRow,
    BatchParityReport,
    DeskFeatureInputRow,
    VectorPacket,
)
from cowork_desk_feats.hub_schema_vault.contracts import FeatureViewGeneration

_STAGE = "cowork_vector_assembler"


def deterministic_amenity_embedding(tag: str, embedding_dim: int, seed: int) -> tuple[float, ...]:
    """Project an amenity tag into a fixed-dimensional deterministic unit vector.

    Each dimension consumes 8 hex characters of SHA256(seed || tag || dim),
    mapped into [-1, 1]; the resulting vector is L2-normalized.
    """
    raw: list[float] = []
    for dim in range(embedding_dim):
        digest = hashlib.sha256(f"{seed}||{tag}||{dim}".encode("utf-8")).hexdigest()[:8]
        mapped = int(digest, 16) / 0xFFFFFFFF
        raw.append(2.0 * mapped - 1.0)
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return tuple(v / norm for v in raw)


class CoworkVectorAssemblerService:
    """Assemble mask-locked dense vectors invariant to batch composition."""

    def __init__(
        self,
        db_path: str | Path,
        max_amenity_seq_len: int = 8,
        embedding_dim: int = 6,
        seed: int = 5715,
        batch_parity_tol: float = 1e-6,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_amenity_seq_len = int(max_amenity_seq_len)
        self.embedding_dim = int(embedding_dim)
        self.seed = int(seed)
        self.batch_parity_tol = float(batch_parity_tol)
        with connect_wal(self.db_path) as conn:
            ensure_core_schema(conn)

    def _embed_tag(self, tag: str) -> tuple[float, ...]:
        return deterministic_amenity_embedding(tag, self.embedding_dim, self.seed)

    def _assemble_rows(
        self,
        rows: Sequence[DeskFeatureInputRow],
        padded_seq_len: int,
    ) -> tuple[AssembledVectorRow, ...]:
        assembled: list[AssembledVectorRow] = []
        for row in rows:
            masked_numeric = tuple(
                float(value) if mask else 0.0
                for value, mask in zip(row.numeric_features, row.slot_mask)
            )
            active_masks = [m for m in row.slot_mask if m]
            masked_mean = (
                sum(v for v, m in zip(row.numeric_features, row.slot_mask) if m)
                / len(active_masks)
                if active_masks
                else 0.0
            )

            effective_tags = row.amenity_tags[: self.max_amenity_seq_len]
            valid_len = len(effective_tags)
            pooled = [0.0] * self.embedding_dim
            for tag in effective_tags:
                embedding = self._embed_tag(tag)
                for dim, value in enumerate(embedding):
                    pooled[dim] += value
            if valid_len > 0:
                pooled = [value / valid_len for value in pooled]

            seq_mask = tuple(1 if i < valid_len else 0 for i in range(padded_seq_len))
            dense = (
                masked_numeric
                + (masked_mean, row.oof_conv_prior, row.cold_park_ctr)
                + tuple(pooled)
            )
            assembled.append(
                AssembledVectorRow(
                    row_id=row.row_id,
                    park_id=row.park_id,
                    dense_vector=dense,
                    slot_mask=tuple(row.slot_mask),
                    seq_mask=seq_mask,
                    valid_seq_len=valid_len,
                    masked_numeric_mean=masked_mean,
                )
            )
        return tuple(assembled)

    @staticmethod
    def _padded_len(rows: Sequence[DeskFeatureInputRow], max_seq_len: int) -> int:
        if not rows:
            return 0
        return min(
            max_seq_len,
            max(min(len(row.amenity_tags), max_seq_len) for row in rows),
        )

    def _generation_parts(
        self,
        generation: FeatureViewGeneration | None,
        generation_id: str | None,
        generation_hash: str | None,
    ) -> tuple[str, str]:
        if generation is not None:
            return generation.generation_id, generation.resolved_hash()
        return generation_id or "unscoped", generation_hash or "unscoped"

    def _cache_key(
        self,
        rows: Sequence[DeskFeatureInputRow],
        generation_hash: str,
    ) -> str:
        return sha256_text(
            canonical_json(
                {
                    "rows": [r.to_dict() for r in rows],
                    "embedding_dim": self.embedding_dim,
                    "max_amenity_seq_len": self.max_amenity_seq_len,
                    "seed": self.seed,
                    "generation_hash": generation_hash,
                }
            )
        )

    def assemble_batch(
        self,
        rows: Sequence[DeskFeatureInputRow] | Sequence[dict[str, Any]],
        generation: FeatureViewGeneration | None = None,
        generation_id: str | None = None,
        generation_hash: str | None = None,
        use_cache: bool = False,
    ) -> VectorPacket:
        input_rows = [
            r if isinstance(r, DeskFeatureInputRow) else DeskFeatureInputRow.from_dict(r)
            for r in rows
        ]
        gen_id, gen_hash = self._generation_parts(generation, generation_id, generation_hash)
        if not input_rows:
            return VectorPacket(
                generation_id=gen_id,
                generation_hash=gen_hash,
                rows=(),
                batch_size=0,
                padded_seq_len=0,
                output_dim=0,
                embedding_dim=self.embedding_dim,
                cache_hit=False,
            )

        cache_key = self._cache_key(input_rows, gen_hash)
        config_hash = canonical_json(
            {
                "embedding_dim": self.embedding_dim,
                "max_amenity_seq_len": self.max_amenity_seq_len,
                "seed": self.seed,
                "batch_parity_tol": self.batch_parity_tol,
            }
        )
        if use_cache:
            with connect_wal(self.db_path) as conn:
                cached = cache_get(conn, _STAGE, cache_key)
            if cached is not None and cached["status"] == "valid":
                return _packet_from_payload(json.loads(cached["payload_json"]), cache_hit=True)

        padded_len = self._padded_len(input_rows, self.max_amenity_seq_len)
        assembled = self._assemble_rows(input_rows, padded_len)
        numeric_dim = len(input_rows[0].numeric_features)
        output_dim = numeric_dim + 3 + self.embedding_dim
        packet = VectorPacket(
            generation_id=gen_id,
            generation_hash=gen_hash,
            rows=assembled,
            batch_size=len(input_rows),
            padded_seq_len=padded_len,
            output_dim=output_dim,
            embedding_dim=self.embedding_dim,
            cache_hit=False,
        )
        if use_cache:
            with connect_wal(self.db_path) as conn:
                cache_put(
                    conn,
                    _STAGE,
                    cache_key,
                    gen_id,
                    gen_hash,
                    config_hash,
                    json.dumps(packet.to_dict(), ensure_ascii=False, sort_keys=True),
                )
        return packet

    def check_batch_invariance(
        self,
        rows: Sequence[DeskFeatureInputRow] | Sequence[dict[str, Any]],
        generation: FeatureViewGeneration | None = None,
        generation_id: str | None = None,
        generation_hash: str | None = None,
    ) -> BatchParityReport:
        input_rows = [
            r if isinstance(r, DeskFeatureInputRow) else DeskFeatureInputRow.from_dict(r)
            for r in rows
        ]
        if not input_rows:
            return BatchParityReport(
                passed=True,
                batch_size=0,
                max_abs_diff=0.0,
                tolerance=self.batch_parity_tol,
                reason_code=ReasonCode.BATCH_INVARIANCE_VERIFIED,
            )
        singleton_vectors: dict[str, tuple[float, ...]] = {}
        for row in input_rows:
            packet = self.assemble_batch(
                [row],
                generation=generation,
                generation_id=generation_id,
                generation_hash=generation_hash,
                use_cache=False,
            )
            singleton_vectors[row.row_id] = packet.rows[0].dense_vector

        padded_packet = self.assemble_batch(
            input_rows,
            generation=generation,
            generation_id=generation_id,
            generation_hash=generation_hash,
            use_cache=False,
        )
        max_diff = 0.0
        for assembled in padded_packet.rows:
            reference = singleton_vectors[assembled.row_id]
            max_diff = max(
                max_diff,
                max(abs(a - b) for a, b in zip(assembled.dense_vector, reference)),
            )
        passed = max_diff < self.batch_parity_tol
        return BatchParityReport(
            passed=passed,
            batch_size=len(input_rows),
            max_abs_diff=max_diff,
            tolerance=self.batch_parity_tol,
            reason_code=ReasonCode.BATCH_INVARIANCE_VERIFIED if passed else "BATCH_INVARIANCE_FAILED",
        )

    def invalidate_cache(self, active_generation_hash: str) -> int:
        with connect_wal(self.db_path) as conn:
            return cache_mark_stale(conn, active_generation_hash)


def _packet_from_payload(payload: dict[str, Any], cache_hit: bool) -> VectorPacket:
    rows = tuple(
        AssembledVectorRow(
            row_id=item["row_id"],
            park_id=item["park_id"],
            dense_vector=tuple(item["dense_vector"]),
            slot_mask=tuple(item["slot_mask"]),
            seq_mask=tuple(item["seq_mask"]),
            valid_seq_len=int(item["valid_seq_len"]),
            masked_numeric_mean=float(item["masked_numeric_mean"]),
        )
        for item in payload["rows"]
    )
    return VectorPacket(
        generation_id=payload["generation_id"],
        generation_hash=payload["generation_hash"],
        rows=rows,
        batch_size=int(payload["batch_size"]),
        padded_seq_len=int(payload["padded_seq_len"]),
        output_dim=int(payload["output_dim"]),
        embedding_dim=int(payload["embedding_dim"]),
        cache_hit=cache_hit,
    )

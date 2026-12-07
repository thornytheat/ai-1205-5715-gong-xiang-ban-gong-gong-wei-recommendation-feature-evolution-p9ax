"""SQLite WAL primitives, reason codes, errors, canonical hashing, and cache helpers.

This module is the single shared persistence dependency for every feature
subpackage. It deliberately keeps zero third-party runtime dependencies.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

CODE_VERSION = "0.1.0"

_DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "configs" / "cowork_feature_policy.json"


class ReasonCode:
    """Stable string reason codes shared across every guard and stage."""

    OK = "OK"
    EFFECTIVE_WINDOW_OVERLAP = "EFFECTIVE_WINDOW_OVERLAP"
    STALE_VERSION_CONFLICT = "STALE_VERSION_CONFLICT"
    SCHEMA_CYCLE_DETECTED = "SCHEMA_CYCLE_DETECTED"
    BRIDGE_SLOT_MISSING = "BRIDGE_SLOT_MISSING"
    ZERO_VARIANCE_COLLAPSED = "ZERO_VARIANCE_COLLAPSED"
    FUTURE_BOOKING_LEAKAGE = "FUTURE_BOOKING_LEAKAGE"
    TEST_SPLIT_CONTAMINATION = "TEST_SPLIT_CONTAMINATION"
    EMPTY_SLICE = "EMPTY_SLICE"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"
    SINGLE_CLASS_DEGENERATE = "SINGLE_CLASS_DEGENERATE"
    OOD_CAMPUS_REJECTED = "OOD_CAMPUS_REJECTED"
    COLD_PARK_BRIDGED = "COLD_PARK_BRIDGED"
    WARM_PARK_DIRECT = "WARM_PARK_DIRECT"
    STALE_CACHE_INVALIDATED = "STALE_CACHE_INVALIDATED"
    BATCH_INVARIANCE_VERIFIED = "BATCH_INVARIANCE_VERIFIED"
    GENERATION_RECONCILED = "GENERATION_RECONCILED"


class CoworkFeatureError(Exception):
    """Base error carrying a stable reason code."""

    reason_code = ReasonCode.OK

    def __init__(self, message: str, reason_code: str | None = None) -> None:
        super().__init__(message)
        if reason_code is not None:
            self.reason_code = reason_code


class WindowOverlapError(CoworkFeatureError):
    reason_code = ReasonCode.EFFECTIVE_WINDOW_OVERLAP


class StaleGenerationError(CoworkFeatureError):
    reason_code = ReasonCode.STALE_VERSION_CONFLICT


class CycleDependencyError(CoworkFeatureError):
    reason_code = ReasonCode.SCHEMA_CYCLE_DETECTED


class BridgeSlotError(CoworkFeatureError):
    reason_code = ReasonCode.BRIDGE_SLOT_MISSING


class LeakageGuardError(CoworkFeatureError):
    reason_code = ReasonCode.FUTURE_BOOKING_LEAKAGE


def utc_now_iso() -> str:
    """Return an RFC3339 UTC timestamp with second precision and Z suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(payload: Any) -> str:
    """Deterministic JSON encoding used for hashing and cache keys."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(*parts: Any) -> str:
    """SHA256 over the canonical concatenation of the given parts."""
    joined = "||".join(str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def generation_fingerprint(code_version: str, generation_payload: Any) -> str:
    """generation_hash = SHA256(code_version || canonical_json(generation))."""
    return sha256_text(code_version, canonical_json(generation_payload))


def _is_dir_writable(path: Path) -> bool:
    """Probe whether a directory supports creating new files."""
    probe = path / f".cowork_write_probe_{os.getpid()}"
    try:
        probe.write_bytes(b"")
    except OSError:
        return False
    try:
        probe.unlink()
    except OSError:
        pass
    return True


def resolve_writable_db_path(db_path: str | Path | None) -> Path:
    """Resolve a SQLite path, falling back to a temp dir on read-only mounts."""
    if db_path is None:
        db_path = Path(
            os.environ.get("COWORK_DB_PATH")
            or (Path(tempfile.gettempdir()) / "cowork_desk_feats" / "cowork_feats.sqlite")
        )
    path = Path(db_path)
    parent = path.parent if str(path.parent) not in ("", ".") else Path.cwd()
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    if _is_dir_writable(parent):
        return path
    fallback_dir = Path(tempfile.gettempdir()) / "cowork_desk_feats"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return fallback_dir / path.name


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load the feature policy JSON, honoring COWORK_POLICY_PATH as a fallback."""
    candidates: Sequence[Path]
    if policy_path is not None:
        candidates = (Path(policy_path),)
    elif os.environ.get("COWORK_POLICY_PATH"):
        candidates = (Path(os.environ["COWORK_POLICY_PATH"]),)
    else:
        candidates = (_DEFAULT_POLICY_PATH,)
    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def connect_wal(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with WAL journaling and safe pragmas."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextlib.contextmanager
def immediate_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Context manager wrapping BEGIN IMMEDIATE ... COMMIT/ROLLBACK."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write JSON via a sibling temp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target


def ensure_core_schema(conn: sqlite3.Connection) -> None:
    """Create the shared tables used by the vault, stage caches, and audit."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS active_view_pointer (
            view_family TEXT PRIMARY KEY,
            active_generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            optimistic_ver INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS view_generations (
            generation_id TEXT PRIMARY KEY,
            view_family TEXT NOT NULL,
            schema_version INTEGER NOT NULL,
            effective_from TEXT NOT NULL,
            effective_until TEXT,
            parent_generation_id TEXT,
            generation_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stage_cache_entries (
            stage_name TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'valid',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (stage_name, cache_key)
        );

        CREATE TABLE IF NOT EXISTS audit_receipts (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            receipt_id TEXT NOT NULL UNIQUE,
            event_type TEXT NOT NULL,
            view_family TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            reason_code TEXT NOT NULL,
            affected_stages_json TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_audit_family_created
            ON audit_receipts (view_family, seq DESC);
        CREATE INDEX IF NOT EXISTS idx_cache_generation
            ON stage_cache_entries (generation_hash, status);
        CREATE INDEX IF NOT EXISTS idx_generations_family
            ON view_generations (view_family);
        """
    )
    # Migrate pre-sequence audit tables so insertion order stays monotonic.
    columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info(audit_receipts)").fetchall()
    }
    if columns and "seq" not in columns:
        conn.execute("ALTER TABLE audit_receipts RENAME TO audit_receipts_legacy")
        conn.executescript(
            """
            CREATE TABLE audit_receipts (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id TEXT NOT NULL UNIQUE,
                event_type TEXT NOT NULL,
                view_family TEXT NOT NULL,
                generation_id TEXT NOT NULL,
                generation_hash TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                affected_stages_json TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO audit_receipts
                (receipt_id, event_type, view_family, generation_id,
                 generation_hash, reason_code, affected_stages_json,
                 details_json, created_at)
            SELECT receipt_id, event_type, view_family, generation_id,
                   generation_hash, reason_code, affected_stages_json,
                   details_json, created_at
            FROM audit_receipts_legacy;
            DROP TABLE audit_receipts_legacy;
            CREATE INDEX IF NOT EXISTS idx_audit_family_created
                ON audit_receipts (view_family, seq DESC);
            """
        )


def cache_get(
    conn: sqlite3.Connection,
    stage_name: str,
    cache_key: str,
) -> dict[str, Any] | None:
    """Return a valid cached payload row or None."""
    row = conn.execute(
        """
        SELECT generation_id, generation_hash, config_hash, payload_json, status, updated_at
        FROM stage_cache_entries
        WHERE stage_name = ? AND cache_key = ?
        """,
        (stage_name, cache_key),
    ).fetchone()
    if row is None:
        return None
    return {
        "generation_id": row["generation_id"],
        "generation_hash": row["generation_hash"],
        "config_hash": row["config_hash"],
        "payload_json": row["payload_json"],
        "status": row["status"],
        "updated_at": row["updated_at"],
    }


def cache_put(
    conn: sqlite3.Connection,
    stage_name: str,
    cache_key: str,
    generation_id: str,
    generation_hash: str,
    config_hash: str,
    payload_json: str,
) -> None:
    """Upsert a valid cache entry."""
    conn.execute(
        """
        INSERT INTO stage_cache_entries
            (stage_name, cache_key, generation_id, generation_hash,
             config_hash, payload_json, status, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, 'valid', ?)
        ON CONFLICT(stage_name, cache_key) DO UPDATE SET
            generation_id = excluded.generation_id,
            generation_hash = excluded.generation_hash,
            config_hash = excluded.config_hash,
            payload_json = excluded.payload_json,
            status = 'valid',
            updated_at = excluded.updated_at
        """,
        (
            stage_name,
            cache_key,
            generation_id,
            generation_hash,
            config_hash,
            payload_json,
            utc_now_iso(),
        ),
    )


def cache_mark_stale(conn: sqlite3.Connection, active_generation_hash: str) -> int:
    """Mark every valid entry whose generation_hash differs from the active one stale."""
    cur = conn.execute(
        """
        UPDATE stage_cache_entries
        SET status = 'stale', updated_at = ?
        WHERE status = 'valid' AND generation_hash != ?
        """,
        (utc_now_iso(), active_generation_hash),
    )
    return int(cur.rowcount or 0)


def cache_list_entries(conn: sqlite3.Connection, stage_name: str | None = None) -> list[dict[str, Any]]:
    """List cache entries (optionally restricted to one stage)."""
    if stage_name is None:
        rows = conn.execute(
            """
            SELECT stage_name, cache_key, generation_id, generation_hash,
                   config_hash, payload_json, status, updated_at
            FROM stage_cache_entries
            ORDER BY stage_name, updated_at DESC
            """
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT stage_name, cache_key, generation_id, generation_hash,
                   config_hash, payload_json, status, updated_at
            FROM stage_cache_entries
            WHERE stage_name = ?
            ORDER BY updated_at DESC
            """,
            (stage_name,),
        ).fetchall()
    return [dict(row) for row in rows]

"""SQLite WAL persistent operation store with idempotency and cross-org isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .models import IdentityContext, OperationRecord, OperationState, PhotoCraftError, QueueState


def canonical_params_hash(tool_name: str, params: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool_name, "params": params}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class OperationStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS operations (
                    operation_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    organization_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    queue_state TEXT NOT NULL,
                    queue_position INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    result_json TEXT,
                    error_json TEXT,
                    provenance_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_ops_idempotency
                ON operations (organization_id, user_id, project_id, tool_name, idempotency_key)
                """
            )

    def lookup(self, identity, project, tool, key, params):
        with self._connect() as conn:
            row = conn.execute("""SELECT * FROM operations WHERE organization_id=? AND user_id=?
                AND project_id=? AND tool_name=? AND idempotency_key=?""",
                (identity.organization_id, identity.user_id, project, tool, key)).fetchone()
        if row is None:
            return None
        if row["params_hash"] != canonical_params_hash(tool, params):
            raise PhotoCraftError("IDEMPOTENCY_CONFLICT", "Operation parameters changed", 409)
        return self._row_to_record(row)

    def requeue(self, operation_id):
        with self._lock, self._connect() as conn:
            return conn.execute("""UPDATE operations SET state='running', queue_state='queued',
                finished_at=NULL, error_json=NULL WHERE operation_id=? AND state IN ('running','retryable')""",
                (operation_id,)).rowcount == 1

    def create_or_get(
        self,
        identity: IdentityContext,
        project_id: str,
        tool_name: str,
        idempotency_key: str,
        params: dict[str, Any],
    ) -> tuple[OperationRecord, bool]:
        if not idempotency_key or not idempotency_key.strip():
            raise PhotoCraftError("INVALID_ARGUMENT", "idempotency_key is required for async tools", 400)
        p_hash = canonical_params_hash(tool_name, params)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM operations
                WHERE organization_id=? AND user_id=? AND project_id=? AND tool_name=? AND idempotency_key=?
                """,
                (identity.organization_id, identity.user_id, project_id, tool_name, idempotency_key),
            ).fetchone()
            if row is not None:
                if row["params_hash"] != p_hash:
                    raise PhotoCraftError(
                        "IDEMPOTENCY_CONFLICT",
                        "Same idempotency_key was already used with different parameters",
                        409,
                        {"operation_id": row["operation_id"]},
                    )
                return self._row_to_record(row), False

            active_count = conn.execute(
                "SELECT COUNT(*) FROM operations WHERE state = ?",
                (OperationState.RUNNING.value,),
            ).fetchone()[0]
            op_id = f"pcop_{uuid.uuid4().hex}"
            now = time.time()
            rec = OperationRecord(
                operation_id=op_id,
                tool_name=tool_name,
                user_id=identity.user_id,
                organization_id=identity.organization_id,
                project_id=project_id,
                idempotency_key=idempotency_key,
                params_hash=p_hash,
                state=OperationState.RUNNING,
                queue_state=QueueState.QUEUED,
                queue_position=int(active_count) + 1,
                created_at=now,
            )
            conn.execute(
                """
                INSERT INTO operations (
                    operation_id, tool_name, user_id, organization_id, project_id,
                    idempotency_key, params_hash, state, queue_state, queue_position,
                    created_at, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.operation_id,
                    rec.tool_name,
                    rec.user_id,
                    rec.organization_id,
                    rec.project_id,
                    rec.idempotency_key,
                    rec.params_hash,
                    rec.state.value,
                    rec.queue_state.value,
                    rec.queue_position,
                    rec.created_at,
                    json.dumps(rec.provenance, ensure_ascii=False),
                ),
            )
            return rec, True

    def mark_executing(self, operation_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE operations
                SET queue_state=?, queue_position=0, started_at=?
                WHERE operation_id=?
                """,
                (QueueState.EXECUTING.value, time.time(), operation_id),
            )

    def mark_completed(self, operation_id: str, result: dict[str, Any], provenance: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE operations
                SET state=?, queue_state=?, queue_position=0, finished_at=?, result_json=?, provenance_json=?
                WHERE operation_id=?
                """,
                (
                    OperationState.COMPLETED.value,
                    QueueState.DONE.value,
                    time.time(),
                    json.dumps(result, ensure_ascii=False),
                    json.dumps(provenance, ensure_ascii=False),
                    operation_id,
                ),
            )

    def mark_failed(
        self,
        operation_id: str,
        error: dict[str, Any],
        state: OperationState = OperationState.FAILED,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE operations
                SET state=?, queue_state=?, queue_position=0, finished_at=?, error_json=?
                WHERE operation_id=?
                """,
                (
                    state.value,
                    QueueState.DONE.value,
                    time.time(),
                    json.dumps(error, ensure_ascii=False),
                    operation_id,
                ),
            )

    def get_for_identity(self, identity: IdentityContext, operation_id: str) -> OperationRecord:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM operations WHERE operation_id=?", (operation_id,)).fetchone()
        if row is None:
            raise PhotoCraftError("OPERATION_NOT_FOUND", "Operation not found", 404)
        if row["organization_id"] != identity.organization_id or row["user_id"] != identity.user_id:
            # Strict cross-org and per-user isolation: never leak operation metadata to unauthorized callers
            raise PhotoCraftError("PERMISSION_DENIED", "Access denied for target operation", 403)
        return self._row_to_record(row)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> OperationRecord:
        return OperationRecord(
            operation_id=row["operation_id"],
            tool_name=row["tool_name"],
            user_id=row["user_id"],
            organization_id=row["organization_id"],
            project_id=row["project_id"],
            idempotency_key=row["idempotency_key"],
            params_hash=row["params_hash"],
            state=OperationState(row["state"]),
            queue_state=QueueState(row["queue_state"]),
            queue_position=int(row["queue_position"]),
            created_at=float(row["created_at"]),
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=json.loads(row["error_json"]) if row["error_json"] else None,
            provenance=json.loads(row["provenance_json"]) if row["provenance_json"] else {},
        )

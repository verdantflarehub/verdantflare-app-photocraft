"""Crash-safe PhotoCraft edit batches. No network request holds a SQLite lock."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .models import PhotoCraftError


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EditJournal:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS edit_batches (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, commit_id TEXT NOT NULL UNIQUE,
                revision_id TEXT, metadata TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS edit_outputs (
                batch TEXT NOT NULL, slot TEXT NOT NULL, write_id TEXT NOT NULL UNIQUE,
                raw BLOB, upload TEXT, receipt TEXT, PRIMARY KEY(batch,slot))""")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    @staticmethod
    def key(identity, project, operation):
        scope = [identity.organization_id, identity.user_id, project, operation]
        return hashlib.sha256(canonical(scope).encode()).hexdigest()

    def stage(self, key, request, commit_id, outputs, metadata, new_id):
        with self.transaction() as db:
            existing = db.execute("SELECT request FROM edit_batches WHERE id=?", (key,)).fetchone()
            if existing:
                if existing["request"] != canonical(request):
                    raise PhotoCraftError("IDEMPOTENCY_CONFLICT", "Edit batch changed", 409)
                return
            db.execute("INSERT INTO edit_batches VALUES (?,?,?,NULL,?)",
                       (key, canonical(request), commit_id, canonical(metadata)))
            for slot, path in outputs.items():
                spec = request["slots"][slot]
                raw = None if spec.get("reuse") else path.read_bytes()
                if raw is not None and hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise PhotoCraftError("OUTPUT_CHANGED", "Output changed during staging", 409)
                db.execute("INSERT INTO edit_outputs VALUES (?,?,?,?,NULL,NULL)",
                           (key, slot, new_id(), raw))

    def batch(self, key):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM edit_batches WHERE id=?", (key,)).fetchone()
            if row is None:
                return None
            batch = dict(row)
            for field in ("request", "metadata"):
                batch[field] = json.loads(row[field])
            batch["outputs"] = {r["slot"]: dict(r) for r in db.execute(
                "SELECT slot, write_id, upload, receipt FROM edit_outputs WHERE batch=? ORDER BY rowid", (key,))}
            return batch

    def content(self, key, slot, sha):
        with self.transaction() as db:
            raw = db.execute("SELECT raw FROM edit_outputs WHERE batch=? AND slot=?", (key, slot)).fetchone()[0]
        if not raw or hashlib.sha256(raw).hexdigest() != sha:
            raise PhotoCraftError("OUTPUT_CHANGED", "Staged content unavailable or invalid", 409)
        return raw

    def record(self, key, slot, *, upload=None, receipt=None):
        with self.transaction() as db:
            if upload is not None:
                cur = db.execute("""UPDATE edit_outputs SET upload=? WHERE batch=? AND slot=?
                                    AND (upload IS NULL OR upload=?)""",
                                 (canonical(upload), key, slot, canonical(upload)))
            else:
                cur = db.execute("""UPDATE edit_outputs SET receipt=?, raw=NULL WHERE batch=? AND slot=?
                                    AND (receipt IS NULL OR receipt=?)""",
                                 (canonical(receipt), key, slot, canonical(receipt)))
            if cur.rowcount != 1:
                raise PhotoCraftError("RECEIPT_CONFLICT", "Output receipt changed", 409)

    def finish(self, key, revision):
        with self.transaction() as db:
            cur = db.execute("""UPDATE edit_batches SET revision_id=? WHERE id=?
                                AND (revision_id IS NULL OR revision_id=?)""", (revision, key, revision))
            if cur.rowcount != 1:
                raise PhotoCraftError("RECEIPT_CONFLICT", "Project revision changed", 409)

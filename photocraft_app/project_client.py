"""Studio Project & Artifact double-anchored I/O client with permission verification."""

from __future__ import annotations

import hashlib
import shutil
import time
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .models import IdentityContext, PhotoCraftError, SourceRef


def _uuid7_str() -> str:
    """Generate RFC 9562 UUIDv7 string using stdlib only."""
    ts_ms = int(time.time() * 1000) & ((1 << 48) - 1)
    rand_a = int.from_bytes(os.urandom(2), "big") & 0x0FFF
    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    val = (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b
    return str(uuid.UUID(int=val))


@dataclass(frozen=True)
class PulledArtifact:
    local_path: Path
    sha256: str
    size_bytes: int
    revision_id: str
    artifact_id: str


@dataclass(frozen=True)
class CommittedRevision:
    project_id: str
    revision_id: str
    artifacts: dict[str, dict[str, Any]]


class ProjectStorageClient(Protocol):
    def authorize(self, identity, project, revision, write=False): ...
    def authorize_quote(self, identity, project, revision): ...
    def source_metadata(self, identity, ref, *, write) -> dict: ...
    def pull_source(self, identity: IdentityContext, ref: SourceRef, dest_path: Path) -> PulledArtifact: ...

    def commit_outputs(
        self,
        identity: IdentityContext,
        project_id: str,
        expected_revision_id: str,
        commit_id: str,
        outputs: dict[str, Path],
        provenance: dict[str, Any],
        *, metadata: dict[str, Any] | None = None,
    ) -> CommittedRevision: ...


class LocalMockProjectClient:
    """Deterministic in-memory / local-disk Project client for unit and offline integration testing."""

    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        # (org_id, user_id, project_id) -> {"read": bool, "write": bool}
        self.acl: dict[tuple[str, str, str], dict[str, bool]] = {}
        # (project_id, revision_id, file_or_artifact_id) -> Path
        self.assets: dict[tuple[str, str, str], Path] = {}
        # project_id -> head_revision_id
        self.heads: dict[str, str] = {}
        self.commits: dict[str, CommittedRevision] = {}

    def grant(self, org_id: str, user_id: str, project_id: str, read: bool = True, write: bool = True) -> None:
        self.acl[(org_id, user_id, project_id)] = {"read": read, "write": write}

    def register_asset(self, project_id: str, revision_id: str, file_id: str, local_file: Path) -> None:
        self.assets[(project_id, revision_id, file_id)] = local_file
        self.heads[project_id] = revision_id

    def authorize(self, identity, project, revision, write=False):
        perm = self.acl.get((identity.organization_id, identity.user_id, project))
        if not perm or not perm.get("read") or write and not perm.get("write"):
            raise PhotoCraftError("PERMISSION_DENIED", "Project access denied", 403)

    def authorize_quote(self, identity, project, revision):
        self.authorize(identity, project, revision)

    def source_metadata(self, identity, ref, *, write):
        ref.validate()
        self.authorize(identity, ref.project_id, ref.source_revision_id, write)
        src = self.assets.get((ref.project_id, ref.source_revision_id, ref.source_artifact_id))
        if src is None or not src.is_file():
            raise PhotoCraftError("ASSET_NOT_FOUND", "Referenced project artifact revision not found", 404)
        return {"size": src.stat().st_size}

    def pull_source(self, identity: IdentityContext, ref: SourceRef, dest_path: Path) -> PulledArtifact:
        ref.validate()
        perm = self.acl.get((identity.organization_id, identity.user_id, ref.project_id))
        if not perm or not perm.get("read"):
            raise PhotoCraftError("PERMISSION_DENIED", "Read permission denied for target project", 403)
        key_id = ref.source_artifact_id or ""
        src = self.assets.get((ref.project_id, ref.source_revision_id, key_id))
        if src is None or not src.is_file():
            raise PhotoCraftError("ASSET_NOT_FOUND", "Referenced project artifact revision not found", 404)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_path)
        raw = dest_path.read_bytes()
        return PulledArtifact(
            local_path=dest_path,
            sha256=hashlib.sha256(raw).hexdigest(),
            size_bytes=len(raw),
            revision_id=ref.source_revision_id,
            artifact_id=key_id,
        )

    def commit_outputs(
        self,
        identity: IdentityContext,
        project_id: str,
        expected_revision_id: str,
        commit_id: str,
        outputs: dict[str, Path],
        provenance: dict[str, Any],
        *, metadata: dict[str, Any] | None = None,
    ) -> CommittedRevision:
        perm = self.acl.get((identity.organization_id, identity.user_id, project_id))
        if not perm or not perm.get("write"):
            raise PhotoCraftError("PERMISSION_DENIED", "Write permission denied for target project", 403)
        if commit_id in self.commits:
            return self.commits[commit_id]
        current_head = self.heads.get(project_id)
        if current_head and current_head != expected_revision_id:
            raise PhotoCraftError(
                "REVISION_CONFLICT",
                f"Expected revision {expected_revision_id}, current head is {current_head}",
                409,
            )
        new_rev = f"rev_{uuid.uuid4().hex[:12]}"
        rev_dir = self.root_dir / project_id / new_rev
        rev_dir.mkdir(parents=True, exist_ok=True)
        stored: dict[str, dict[str, Any]] = {}
        for name, path in outputs.items():
            dst = rev_dir / path.name
            shutil.copy2(path, dst)
            raw = dst.read_bytes()
            art_id = "vfa1_" + _uuid7_str()
            self.assets[(project_id, new_rev, art_id)] = dst
            stored[name] = {
                "artifact_id": art_id,
                "filename": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
        self.heads[project_id] = new_rev
        committed = CommittedRevision(project_id=project_id, revision_id=new_rev, artifacts=stored)
        self.commits[commit_id] = committed
        return committed

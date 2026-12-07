"""Real HTTP/HTTPS client for Studio Project (8095) and Artifact (8094) services."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx

from .models import IdentityContext, PhotoCraftError, SourceRef
from .project_client import CommittedRevision, PulledArtifact


class StudioProjectClient:
    """Production client enforcing double-anchored Project/Artifact I/O with identity forwarding."""

    def __init__(
        self,
        project_url: str,
        artifact_url: str,
        internal_token: str = "",
        verify_tls: bool = False,
        timeout_seconds: float = 60.0,
    ):
        self.project_url = project_url.rstrip("/")
        self.artifact_url = artifact_url.rstrip("/")
        self.internal_token = internal_token
        self.verify_tls = verify_tls
        self.timeout_seconds = timeout_seconds

    def _headers(self, identity: IdentityContext) -> dict[str, str]:
        token = self.internal_token or identity.bearer_token
        h = {
            "X-User-Id": identity.user_id,
            "X-Organization-Id": identity.organization_id,
        }
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def pull_source(self, identity: IdentityContext, ref: SourceRef, dest_path: Path) -> PulledArtifact:
        ref.validate()
        headers = self._headers(identity)
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds) as client:
            # 1. Verify read permission & resolve artifact metadata via Project content.open
            open_resp = client.post(
                f"{self.project_url}/internal/content/open",
                headers=headers,
                json={
                    "project_id": ref.project_id,
                    "revision_id": ref.source_revision_id,
                    "file_id": ref.source_file_id,
                    "artifact_id": ref.source_artifact_id,
                },
            )
            if open_resp.status_code in (401, 403):
                raise PhotoCraftError("PERMISSION_DENIED", "Read permission denied for target project revision", 403)
            if open_resp.status_code == 404:
                raise PhotoCraftError("ASSET_NOT_FOUND", "Referenced project artifact revision not found", 404)
            if open_resp.status_code >= 400:
                raise PhotoCraftError("PROJECT_OPEN_FAILED", f"Project open failed ({open_resp.status_code})", 502)
            meta = open_resp.json()
            art_id = str(meta.get("artifact_id") or ref.source_artifact_id or ref.source_file_id)
            expected_sha = str(meta.get("sha256", "")).lower().removeprefix("sha256:")

            # 2. Download immutable bytes from Station Artifact service (TCP 8094)
            dl_url = meta.get("download_url") or f"{self.artifact_url}/v1/artifacts/{art_id}/content"
            dl_resp = client.get(dl_url, headers=headers)
            if dl_resp.status_code >= 400:
                raise PhotoCraftError("ARTIFACT_DOWNLOAD_FAILED", f"Artifact download failed ({dl_resp.status_code})", 502)
            raw = dl_resp.content
            actual_sha = hashlib.sha256(raw).hexdigest()
            if expected_sha and actual_sha != expected_sha:
                raise PhotoCraftError("SOURCE_INTEGRITY_FAILED", "Downloaded artifact SHA-256 mismatch", 502)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(raw)
            return PulledArtifact(
                local_path=dest_path,
                sha256=actual_sha,
                size_bytes=len(raw),
                revision_id=ref.source_revision_id,
                artifact_id=art_id,
            )

    def commit_outputs(
        self,
        identity: IdentityContext,
        project_id: str,
        expected_revision_id: str,
        commit_id: str,
        outputs: dict[str, Path],
        provenance: dict[str, Any],
    ) -> CommittedRevision:
        headers = self._headers(identity)
        stored: dict[str, dict[str, Any]] = {}
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds) as client:
            for name, path in outputs.items():
                raw = path.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                up = client.post(
                    f"{self.artifact_url}/v1/artifacts",
                    headers={**headers, "X-Artifact-Filename": path.name, "X-Artifact-Sha256": sha},
                    content=raw,
                )
                if up.status_code in (401, 403):
                    raise PhotoCraftError("PERMISSION_DENIED", "Artifact write permission denied", 403)
                if up.status_code >= 400:
                    raise PhotoCraftError("ARTIFACT_WRITE_FAILED", f"Artifact write failed ({up.status_code})", 502)
                up_data = up.json()
                stored[name] = {
                    "artifact_id": up_data.get("artifact_id", ""),
                    "filename": path.name,
                    "sha256": sha,
                    "bytes": len(raw),
                }

            commit_resp = client.post(
                f"{self.project_url}/internal/project/commit",
                headers=headers,
                json={
                    "project_id": project_id,
                    "expected_revision_id": expected_revision_id,
                    "commit_id": commit_id,
                    "artifacts": stored,
                    "provenance": provenance,
                },
            )
            if commit_resp.status_code in (401, 403):
                raise PhotoCraftError("PERMISSION_DENIED", "Project write permission denied", 403)
            if commit_resp.status_code == 409:
                raise PhotoCraftError("REVISION_CONFLICT", "Expected revision conflict on project commit", 409)
            if commit_resp.status_code >= 400:
                raise PhotoCraftError("PROJECT_COMMIT_FAILED", f"Project commit failed ({commit_resp.status_code})", 502)
            cdata = commit_resp.json()
            return CommittedRevision(
                project_id=project_id,
                revision_id=str(cdata.get("revision_id", "")),
                artifacts=stored,
            )

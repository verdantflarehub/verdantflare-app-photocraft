"""Real HTTP/HTTPS client for app-project (8443) and Station Artifact v2 (8094) services."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .models import IdentityContext, PhotoCraftError, SourceRef
from .project_client import CommittedRevision, PulledArtifact


def _uuid7_str() -> str:
    """Generate RFC 9562 UUIDv7 string using stdlib only."""
    ts_ms = int(time.time() * 1000) & ((1 << 48) - 1)
    rand_a = int.from_bytes(os.urandom(2), "big") & 0x0FFF
    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    val = (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b
    return str(uuid.UUID(int=val))


def _guess_mime(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".psd":
        return "image/vnd.adobe.photoshop"
    if suf == ".png":
        return "image/png"
    if suf == ".json":
        return "application/json"
    if suf in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suf == ".webp":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


class StudioProjectClient:
    """Production client aligned with app-project (/internal/v1/project/open + /mcp project.commit) and Artifact v2."""

    def __init__(
        self,
        project_url: str,
        artifact_url: str,
        internal_token: str = "",
        project_token: str = "",
        artifact_token: str = "",
        verify_tls: bool = False,
        timeout_seconds: float = 60.0,
    ):
        self.project_url = project_url.rstrip("/")
        self.artifact_url = artifact_url.rstrip("/")
        self.internal_token = internal_token
        self.project_token = project_token or internal_token
        self.artifact_token = artifact_token or internal_token
        self.verify_tls = verify_tls
        self.timeout_seconds = timeout_seconds

    def _headers(self, identity: IdentityContext, *, service: str = "project", request_id: str | None = None) -> dict[str, str]:
        if service == "artifact":
            token = self.artifact_token or self.internal_token or identity.bearer_token
        else:
            token = self.project_token or self.internal_token or identity.bearer_token
        h = {
            "X-User-Id": identity.user_id,
            "X-Organization-Id": identity.organization_id,
            "X-Request-Id": request_id or _uuid7_str(),
        }
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def pull_source(self, identity: IdentityContext, ref: SourceRef, dest_path: Path) -> PulledArtifact:
        ref.validate()
        req_id = _uuid7_str()
        proj_headers = self._headers(identity, service="project", request_id=req_id)
        art_headers = self._headers(identity, service="artifact", request_id=req_id)

        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds) as client:
            # 1. Open project snapshot via app-project /internal/v1/project/open
            open_resp = client.post(
                f"{self.project_url}/internal/v1/project/open",
                headers={**proj_headers, "Content-Type": "application/json", "Accept-Encoding": "identity"},
                json={"project_id": ref.project_id, "require_write": False},
            )
            if open_resp.status_code in (401, 403):
                raise PhotoCraftError("PERMISSION_DENIED", "Read permission denied for target project", 403)
            if open_resp.status_code == 404:
                raise PhotoCraftError("ASSET_NOT_FOUND", "Target project not found", 404)
            if open_resp.status_code >= 400:
                raise PhotoCraftError("PROJECT_OPEN_FAILED", f"Project open failed ({open_resp.status_code})", 502)

            snap = open_resp.json()
            manifest = snap.get("manifest") or {}
            files = manifest.get("files") or []
            matched: dict[str, Any] | None = None
            for f in files:
                if ref.source_file_id and (f.get("file_id") == ref.source_file_id or f.get("path") == ref.source_file_id):
                    matched = f
                    break
                content = f.get("content_ref") or f.get("content") or {}
                if ref.source_artifact_id and content.get("artifact_id") == ref.source_artifact_id:
                    matched = f
                    break
            if matched is None:
                raise PhotoCraftError("ASSET_NOT_FOUND", "Referenced project file or artifact not found in manifest", 404)

            content_ref = matched.get("content_ref") or matched.get("content") or {}
            store_id = str(content_ref.get("store_id") or "")
            art_id = str(content_ref.get("artifact_id") or "")
            ver_id = str(content_ref.get("version_id") or "")
            if not (store_id and art_id and ver_id):
                raise PhotoCraftError("ASSET_NOT_FOUND", "Project file missing content_ref", 404)

            # 2. Fetch metadata & download immutable bytes from Artifact v2
            q = urlencode({"store_id": store_id, "artifact_id": art_id})
            meta_resp = client.get(f"{self.artifact_url}/v2/artifacts/{ver_id}?{q}", headers=art_headers)
            expected_sha = ""
            if meta_resp.status_code == 200:
                expected_sha = str(meta_resp.json().get("sha256", "")).lower().removeprefix("sha256:")

            dl_resp = client.get(f"{self.artifact_url}/v2/artifacts/{ver_id}/content?{q}", headers=art_headers)
            if dl_resp.status_code in (401, 403):
                raise PhotoCraftError("PERMISSION_DENIED", "Artifact read permission denied", 403)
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
                revision_id=str(snap.get("revision_id") or ref.source_revision_id),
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
        req_id = _uuid7_str()
        proj_headers = self._headers(identity, service="project", request_id=req_id)
        art_headers = self._headers(identity, service="artifact", request_id=req_id)
        stored: dict[str, dict[str, Any]] = {}
        upsert_files: list[dict[str, Any]] = []
        op_tag = str(provenance.get("operation_id") or commit_id)[:24]

        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds) as client:
            for name, path in outputs.items():
                raw = path.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                mime = _guess_mime(path)
                write_id = _uuid7_str()

                # Step 1: Prepare Artifact v2 upload
                prep = client.post(
                    f"{self.artifact_url}/v2/artifacts/uploads",
                    headers={**art_headers, "Content-Type": "application/json"},
                    json={
                        "write_id": write_id,
                        "source": {"kind": "user_edit", "project_id": project_id},
                        "sha256": sha,
                        "size": len(raw),
                        "mime": mime,
                    },
                )
                if prep.status_code in (401, 403):
                    raise PhotoCraftError("PERMISSION_DENIED", "Artifact upload prepare denied", 403)
                if prep.status_code >= 400:
                    raise PhotoCraftError("ARTIFACT_WRITE_FAILED", f"Artifact prepare failed ({prep.status_code}): {prep.text[:200]}", 502)
                prep_data = prep.json()
                upload_id = str(prep_data["upload_id"])

                # Step 2: PUT raw content
                put_resp = client.put(
                    f"{self.artifact_url}/v2/artifacts/uploads/{upload_id}/content",
                    headers={**art_headers, "Content-Type": "application/octet-stream"},
                    content=raw,
                )
                if put_resp.status_code >= 400:
                    raise PhotoCraftError("ARTIFACT_WRITE_FAILED", f"Artifact content put failed ({put_resp.status_code})", 502)

                # Step 3: Commit upload
                c_resp = client.post(
                    f"{self.artifact_url}/v2/artifacts/uploads/{upload_id}/commit",
                    headers={**art_headers, "Content-Type": "application/json"},
                )
                if c_resp.status_code >= 400:
                    raise PhotoCraftError("ARTIFACT_WRITE_FAILED", f"Artifact upload commit failed ({c_resp.status_code})", 502)
                ver = c_resp.json()
                cref = {
                    "store_id": str(ver["store_id"]),
                    "artifact_id": str(ver["artifact_id"]),
                    "version_id": str(ver["version_id"]),
                }
                stored[name] = {
                    "store_id": cref["store_id"],
                    "artifact_id": cref["artifact_id"],
                    "version_id": cref["version_id"],
                    "filename": path.name,
                    "sha256": sha,
                    "bytes": len(raw),
                    "mime": mime,
                }
                role = "document" if path.suffix.lower() == ".json" else "asset"
                upsert_files.append(
                    {
                        "path": f"photocraft/{op_tag}/{path.name}",
                        "role": role,
                        "content_ref": cref,
                    }
                )

            # Step 4: Commit new revision via app-project :8444/mcp project.commit
            project_mcp_url = os.getenv("PHOTOCRAFT_PROJECT_MCP_URL", "").strip()
            if not project_mcp_url:
                project_mcp_url = f"{self.project_url.replace(':8443', ':8444')}/mcp"
            commit_uuid = commit_id if _is_uuid7(commit_id) else _uuid7_str()
            rpc_body = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {
                    "name": "project.commit",
                    "arguments": {
                        "project_id": project_id,
                        "expected_revision_id": expected_revision_id,
                        "commit_id": commit_uuid,
                        "changes": {"upsert_files": upsert_files},
                    },
                },
            }
            commit_resp = client.post(
                project_mcp_url,
                headers={**proj_headers, "Content-Type": "application/json", "Accept": "application/json"},
                json=rpc_body,
            )
            if commit_resp.status_code in (401, 403):
                raise PhotoCraftError("PERMISSION_DENIED", "Project write permission denied", 403)
            if commit_resp.status_code == 409:
                raise PhotoCraftError("REVISION_CONFLICT", "Expected revision conflict on project commit", 409)
            if commit_resp.status_code >= 400:
                raise PhotoCraftError("PROJECT_COMMIT_FAILED", f"Project commit failed ({commit_resp.status_code}): {commit_resp.text[:200]}", 502)

            cdata = commit_resp.json()
            if cdata.get("error"):
                msg = str(cdata["error"])
                if "conflict" in msg.lower() or "revision" in msg.lower():
                    raise PhotoCraftError("REVISION_CONFLICT", msg, 409)
                raise PhotoCraftError("PROJECT_COMMIT_FAILED", msg, 502)

            res = cdata.get("result") or {}
            if res.get("isError"):
                msg = str(res)
                if "conflict" in msg.lower() or "revision" in msg.lower():
                    raise PhotoCraftError("REVISION_CONFLICT", msg, 409)
                if "permission" in msg.lower() or "denied" in msg.lower():
                    raise PhotoCraftError("PERMISSION_DENIED", msg, 403)
                raise PhotoCraftError("PROJECT_COMMIT_FAILED", msg, 502)

            structured = res.get("structuredContent") or res
            new_rev = str(structured.get("revision_id") or structured.get("head_revision_id") or "")
            return CommittedRevision(
                project_id=project_id,
                revision_id=new_rev,
                artifacts=stored,
            )


def _is_uuid7(val: str) -> bool:
    try:
        u = uuid.UUID(val)
        return u.version == 7
    except Exception:
        return False

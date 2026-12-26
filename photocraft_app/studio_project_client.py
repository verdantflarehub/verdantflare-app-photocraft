"""Real HTTP/HTTPS client for app-project (8443) and Station Artifact v2 (8094) services."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .edit_journal import EditJournal
from .models import IdentityContext, PhotoCraftError, SourceRef
from .project_client import CommittedRevision, PulledArtifact, _uuid7_str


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
        journal_path: Path | None = None,
    ):
        self.journal = EditJournal(journal_path) if journal_path else None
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

    def _send(self, client, identity, method, path, *, project=False, body=None, data=None, project_id=None):
        origin = self.project_url if project else self.artifact_url
        headers = self._headers(identity, service="project" if project else "artifact")
        headers["Accept-Encoding"] = "identity"
        if project_id is not None:
            headers["X-Project-Id"] = project_id
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
        try:
            response = client.request(method, origin + path, headers=headers, json=body, content=data)
        except httpx.TransportError as exc:
            raise PhotoCraftError("TRANSFER_INTERRUPTED", "Upstream response unavailable", 503) from exc
        if response.status_code in (401, 403):
            raise PhotoCraftError("PERMISSION_DENIED", "Access denied", 403)
        return response

    @staticmethod
    def _json(response):
        if not response.is_success:
            raise PhotoCraftError("UPSTREAM_ERROR", "Upstream request failed", 502)
        try:
            value = response.json()
        except ValueError:
            value = None
        if not isinstance(value, dict):
            raise PhotoCraftError("INVALID_RECEIPT", "Invalid upstream response", 502)
        return value

    def _project(self, client, identity, action, args):
        return self._send(client, identity, "POST", "/internal/v1/project/" + action, project=True, body=args)

    def _open(self, client, identity, project, revision, write):
        args = {"project_id": project}
        if revision:
            args["revision_id"] = revision
        if write:
            args["require_write"] = True
        opened = self._json(self._project(client, identity, "open", args))
        if opened.get("project_id") != project or (revision and opened.get("revision_id") != revision):
            raise PhotoCraftError("REVISION_MISMATCH", "Project revision mismatch", 409)
        if write and opened.get("can_write") is not True:
            raise PhotoCraftError("PERMISSION_DENIED", "Project is read-only", 403)
        return opened

    @staticmethod
    def _reference(opened, fixed):
        matches = [f["content_ref"] for f in opened["manifest"]["files"] if f.get("content_ref")
                   and "vfa1_" + f["content_ref"].get("version_id", "") == fixed]
        if not matches or any(ref != matches[0] for ref in matches):
            raise PhotoCraftError("ASSET_NOT_FOUND", "Expected a unique fixed project version", 404)
        return _content_ref(matches[0])

    def _metadata(self, client, identity, opened, fixed):
        ref = self._reference(opened, fixed)
        query = urlencode(dict(store_id=ref["store_id"], artifact_id=ref["artifact_id"],
                               project_id=opened["project_id"], project_revision_id=opened["revision_id"]))
        path = "/v2/artifacts/" + ref["version_id"]
        metadata = self._json(self._send(client, identity, "GET", path + "?" + query))
        if _content_ref(metadata) != ref or not metadata.get("sha256"):
            raise PhotoCraftError("SOURCE_INTEGRITY_FAILED", "Source version mismatch", 502)
        return metadata, path + "/content?" + query

    def authorize(self, identity, project, revision, write=False):
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds, trust_env=False) as client:
            self._open(client, identity, project, revision, write)

    def _quote_source(self, client, identity, project, revision, write, fixed=None):
        args = {"project_id": _id(project), "revision_id": _id(revision), "require_write": write}
        if fixed:
            args["artifact_id"] = fixed
        opened = self._json(self._project(client, identity, "budget_source", args))
        if opened.get("project_id") != project or opened.get("revision_id") != revision:
            raise PhotoCraftError("REVISION_MISMATCH", "Project revision mismatch", 409)
        if write and opened.get("can_write") is not True:
            raise PhotoCraftError("PERMISSION_DENIED", "Project is read-only", 403)
        if fixed:
            manifest = opened.get("manifest")
            files = manifest.get("files") if isinstance(manifest, dict) else None
            if (not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict)
                    or not isinstance(files[0].get("content_ref"), dict)):
                raise PhotoCraftError("INVALID_RECEIPT", "Invalid source response", 502)
            content = _content_ref(files[0]["content_ref"])
            if "vfa1_" + content["version_id"] != fixed:
                raise PhotoCraftError("ASSET_NOT_FOUND", "Fixed version mismatch", 404)
            return content

    def authorize_quote(self, identity, project, revision):
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds, trust_env=False) as client:
            self._quote_source(client, identity, project, revision, False)

    def source_metadata(self, identity, ref, *, write):
        ref.validate()
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds, trust_env=False) as client:
            content = self._quote_source(client, identity, ref.project_id, ref.source_revision_id,
                                         write, ref.source_artifact_id)
            rid = _uuid7_str()
            lookup = {"mode": "metadata", "content_ref": content,
                      "access": {"project_id": ref.project_id, "project_revision_id": ref.source_revision_id}}
            body = {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                    "params": {"name": "artifact.budget", "arguments": {
                        "tool": "artifact.read", "arguments": lookup}}}
            reply = self._json(self._send(client, identity, "POST", "/mcp", body=body,
                                          project_id=ref.project_id))
            return self._quote_size(reply, rid)

    @staticmethod
    def _quote_size(reply, rid):
        invalid = PhotoCraftError("INVALID_RECEIPT", "Invalid Artifact quote", 502)
        result = reply.get("result")
        if (reply.get("jsonrpc") != "2.0" or reply.get("id") != rid or "error" in reply
                or not isinstance(result, dict) or not isinstance(result.get("structuredContent"), dict)):
            raise invalid
        quote = result["structuredContent"]
        if result.get("isError") is True:
            if quote.get("code") == "PERMISSION_DENIED":
                raise PhotoCraftError("PERMISSION_DENIED", "Access denied", 403)
            if quote.get("code") == "NOT_FOUND":
                raise PhotoCraftError("ASSET_NOT_FOUND", "Unknown source", 404)
            raise invalid
        basis = quote.get("basis")
        if (result.get("isError") is not False or quote.get("tool") != "artifact.read"
                or quote.get("status") != "free" or quote.get("items") != []
                or quote.get("points", False) is not None or quote.get("reason", False) is not None
                or not isinstance(basis, dict) or basis.get("operation") != "read"
                or basis.get("mode") != "metadata" or type(basis.get("count")) is not int
                or basis["count"] != 1 or type(basis.get("size_bytes")) is not int or basis["size_bytes"] < 0):
            raise invalid
        return {"size": basis["size_bytes"]}

    def staged(self, identity, project, operation):
        return self.journal and self.journal.batch(self.journal.key(identity, project, operation)) is not None

    def pull_source(self, identity: IdentityContext, ref: SourceRef, dest_path: Path) -> PulledArtifact:
        ref.validate()
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds, trust_env=False) as client:
            opened = self._open(client, identity, ref.project_id, ref.source_revision_id, False)
            meta, path = self._metadata(client, identity, opened, ref.source_artifact_id)
            response = self._send(client, identity, "GET", path)
            raw = response.content
            sha = hashlib.sha256(raw).hexdigest()
            if not response.is_success or sha != meta["sha256"] or len(raw) != meta.get("size"):
                raise PhotoCraftError("SOURCE_INTEGRITY_FAILED", "Source bytes mismatch", 502)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(raw)
            return PulledArtifact(dest_path, sha, len(raw), ref.source_revision_id, ref.source_artifact_id)

    def _upload(self, client, identity, key, project, slot, spec, record):
        source = {"kind": "user_edit", "project_id": project}
        declaration = dict(source=source, sha256=spec["sha256"], size=spec["bytes"], mime=spec["mime"])
        if record["upload"]:
            upload = json.loads(record["upload"])
        else:
            prepared = self._json(self._send(client, identity, "POST", "/v2/artifacts/uploads",
                                             body=dict(declaration, write_id=record["write_id"])))
            upload = {k: _id(prepared.get(k)) for k in ("upload_id", "artifact_id", "version_id")}
            self.journal.record(key, slot, upload=upload)
        path = "/v2/artifacts/uploads/" + upload["upload_id"]
        # A lost PUT or commit reply must be probed before sending any more bytes.
        response = self._send(client, identity, "POST", path + "/commit")
        if response.status_code == 409 and _error_code(response) == "CONTENT_NOT_READY":
            raw = self.journal.content(key, slot, spec["sha256"])
            self._json(self._send(client, identity, "PUT", path + "/content", data=raw))
            response = self._send(client, identity, "POST", path + "/commit")
        version = self._json(response)
        ref = _content_ref(version)
        expected = dict(declaration, organization_id=identity.organization_id, created_by=identity.user_id,
                        artifact_id=upload["artifact_id"], version_id=upload["version_id"])
        if any(version.get(k) != v for k, v in expected.items()):
            raise PhotoCraftError("INVALID_RECEIPT", "Artifact receipt mismatch", 502)
        return ref

    def commit_outputs(self, identity, project_id, expected_revision_id, commit_id, outputs, provenance,
                       *, metadata=None) -> CommittedRevision:
        if not self.journal:
            raise PhotoCraftError("STORAGE_UNAVAILABLE", "Durable edit journal required", 503)
        key = self.journal.key(identity, project_id, commit_id)
        slots = {}
        for name, path in outputs.items():
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            slots[name] = dict(filename=path.name, sha256=sha, bytes=path.stat().st_size, mime=_guess_mime(path))
            if name == "png" and sha == provenance.get("source_sha256"):
                slots[name]["reuse"] = provenance["source_artifact_id"]
        request = dict(project_id=project_id, revision=expected_revision_id, slots=slots, provenance=provenance)
        self.journal.stage(key, request, commit_id if _is_uuid7(commit_id) else _uuid7_str(),
                           outputs, metadata or {}, _uuid7_str)
        return self._finish(identity, key, self.journal.batch(key))

    def resume(self, identity, project, commit_id):
        key = self.journal.key(identity, project, commit_id)
        batch = self.journal.batch(key)
        if not batch:
            return None
        committed = self._finish(identity, key, batch)
        return committed, batch["metadata"], batch["request"]["provenance"]

    def _finish(self, identity, key, batch):
        request = batch["request"]
        project, revision = request["project_id"], request["revision"]
        commit_id = batch["commit_id"]
        stored, files = {}, []
        with httpx.Client(verify=self.verify_tls, timeout=self.timeout_seconds, trust_env=False) as client:
            opened = self._open(client, identity, project, revision, True)
            for name, record in batch["outputs"].items():
                spec = request["slots"][name]
                if record["receipt"]:
                    ref = json.loads(record["receipt"])
                else:
                    if spec.get("reuse"):
                        meta, _ = self._metadata(client, identity, opened, spec["reuse"])
                        if (meta["sha256"], meta["size"], meta["mime"]) != (spec["sha256"], spec["bytes"], spec["mime"]):
                            raise PhotoCraftError("SOURCE_INTEGRITY_FAILED", "Unchanged source mismatch", 502)
                        ref = _content_ref(meta)
                    else:
                        ref = self._upload(client, identity, key, project, name, spec, record)
                    self.journal.record(key, name, receipt=ref)
                stored[name] = {k: spec[k] for k in ("filename", "sha256", "bytes", "mime")}
                stored[name]["artifact_id"] = "vfa1_" + ref["version_id"]
                files.append(dict(path=f"photocraft/{commit_id}/{spec['filename']}", role="asset", content_ref=ref))

            if batch["revision_id"]:
                return CommittedRevision(project, batch["revision_id"], stored)
            args = dict(project_id=project, commit_id=commit_id)
            response = self._project(client, identity, "commit_status", args)
            status = {"state": "absent"} if response.status_code == 404 and _error_code(response) == "NOT_FOUND" else self._json(response)
            if status.get("state") == "committed":
                result = status["result"]
            elif status.get("state") in ("absent", "preparing", "prepared"):
                response = self._project(client, identity, "commit",
                                         dict(args, expected_revision_id=revision, changes={"upsert_files": files}))
                if response.status_code == 409:
                    raise PhotoCraftError("REVISION_CONFLICT", "Expected revision changed", 409)
                result = self._json(response)
            else:
                raise PhotoCraftError("REVISION_CONFLICT", "Commit did not complete", 409)
            if result.get("project_id") != project:
                raise PhotoCraftError("INVALID_RECEIPT", "Project mismatch", 502)
            for file in files:
                matches = [f for f in result["manifest"]["files"] if f["path"] == file["path"]]
                if len(matches) != 1 or any(matches[0].get(k) != v for k, v in file.items()):
                    raise PhotoCraftError("INVALID_RECEIPT", "Committed file mismatch", 502)
            new_revision = _id(result.get("revision_id"))
            self.journal.finish(key, new_revision)
            return CommittedRevision(project, new_revision, stored)


def _error_code(response):
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


def _id(value):
    if not isinstance(value, str) or not _is_uuid7(value):
        raise PhotoCraftError("INVALID_RECEIPT", "Invalid upstream identifier", 502)
    return value


def _content_ref(value):
    return {k: _id(value.get(k)) for k in ("store_id", "artifact_id", "version_id")}


def _is_uuid7(val: str) -> bool:
    try:
        u = uuid.UUID(val)
        return u.version == 7 and str(u) == val
    except Exception:
        return False

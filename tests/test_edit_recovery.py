"""Exercise the real HTTP client, replacing only remote storage and Project."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from photocraft_app.models import IdentityContext, PhotoCraftError, SourceRef
from photocraft_app.studio_project_client import StudioProjectClient, _uuid7_str as uid


class EditRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.identity = IdentityContext(uid(), uid())
        self.project, self.revision, self.store = uid(), uid(), uid()
        self.outputs = {}
        for slot, name in [("png", "result.png"), ("psd", "result.psd"), ("comparison_ab", "comparison.png")]:
            self.outputs[slot] = self.root / name
            self.outputs[slot].write_bytes(slot.encode())
        self.source = dict(store_id=self.store, artifact_id=uid(), version_id=uid())
        self.provenance = dict(source_artifact_id="vfa1_" + self.source["version_id"], source_sha256=self.sha(b"raw"))
        self.uploads, self.puts, self.writes, self.commits = {}, [], {}, []
        self.fail = self.saved = None
        self.conflict = self.denied = self.wrong = False
        self.original = httpx.Client
        mock = patch("photocraft_app.studio_project_client.httpx.Client",
                     side_effect=lambda **kw: self.original(transport=httpx.MockTransport(self.handle), **kw))
        mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def sha(data):
        return hashlib.sha256(data).hexdigest()

    def client(self):
        return StudioProjectClient("https://project", "https://station", journal_path=self.root / "db")

    def run_edit(self):
        return self.client().commit_outputs(self.identity, self.project, self.revision, "edit",
                                            self.outputs, self.provenance)

    def test_quote_source_never_opens_or_downloads(self):
        ref = SourceRef(self.project, self.revision, self.provenance["source_artifact_id"])
        client = StudioProjectClient("https://project", "https://station", "test")
        calls = []

        def handle(req):
            calls.append(req.url.path)
            self.assertEqual(req.method, "POST")
            self.assertEqual(req.headers["X-User-Id"], self.identity.user_id)
            self.assertEqual(req.headers["X-Organization-Id"], self.identity.organization_id)
            self.assertEqual(req.headers["Authorization"], "Bearer test")
            body = json.loads(req.content)
            if req.url.host == "project":
                self.assertEqual(req.url.path, "/internal/v1/project/budget_source")
                self.assertEqual(body["project_id"], self.project)
                self.assertEqual(body["revision_id"], self.revision)
                self.assertEqual(body["require_write"], "artifact_id" in body)
                if self.denied:
                    return httpx.Response(403)
                return httpx.Response(200, json=dict(project_id=self.project, revision_id=self.revision,
                    can_write=True, manifest=dict(files=[dict(content_ref=self.source)])))
            self.assertEqual(req.url.path, "/mcp")
            self.assertEqual(req.headers["X-Project-Id"], self.project)
            self.assertEqual(body["params"], dict(name="artifact.budget", arguments=dict(
                tool="artifact.read", arguments=dict(mode="metadata", content_ref=self.source,
                    access=dict(project_id=self.project, project_revision_id=self.revision)))))
            basis = dict(size_bytes=3, operation="read", mode="metadata", count=1)
            quote = dict(tool="artifact.read", status="free", items=[], reason=None, points=None, basis=basis)
            result = dict(isError=False, structuredContent=quote)
            reply = dict(jsonrpc="2.0", id=body["id"], result=result)
            mutate(reply, result, basis)
            return httpx.Response(200, json=reply)

        self.handle = handle
        client.authorize_quote(self.identity, self.project, self.revision)
        self.assertEqual(len(calls), 1)
        mutate = lambda *args: None
        self.assertEqual(client.source_metadata(self.identity, ref, write=True), {"size": 3})
        for mutate, code in [
            (lambda e, r, b: e.update(id=uid()), "INVALID_RECEIPT"),
            (lambda e, r, b: b.update(size_bytes=True), "INVALID_RECEIPT"),
            (lambda e, r, b: b.update(mode="download"), "INVALID_RECEIPT"),
            (lambda e, r, b: r.pop("isError"), "INVALID_RECEIPT"),
            (lambda e, r, b: r.update(isError=True, structuredContent=dict(code="PERMISSION_DENIED")), "PERMISSION_DENIED"),
            (lambda e, r, b: r.update(isError=True, structuredContent=dict(code="NOT_FOUND")), "ASSET_NOT_FOUND"),
        ]:
            calls.clear()
            with self.assertRaises(PhotoCraftError) as exc:
                client.source_metadata(self.identity, ref, write=True)
            self.assertEqual(exc.exception.code, code)
            self.assertEqual(calls, ["/internal/v1/project/budget_source", "/mcp"])
        self.denied = True
        calls.clear()
        with self.assertRaises(PhotoCraftError):
            client.source_metadata(self.identity, ref, write=True)
        self.assertEqual(calls, ["/internal/v1/project/budget_source"])

    def interrupt(self, phase):
        if phase == self.fail:
            self.fail = None
            raise httpx.ReadTimeout("simulated lost response")

    def handle(self, req):
        path = req.url.path
        if req.url.host == "project":
            body = json.loads(req.content)
            self.assertEqual(body["project_id"], self.project)
            if path.endswith("/open"):
                if self.denied:
                    return httpx.Response(403)
                return httpx.Response(200, json=dict(project_id=self.project, revision_id=self.revision,
                    can_write=True, manifest=dict(files=[dict(content_ref=self.source)])))
            if path.endswith("/commit_status"):
                return (httpx.Response(200, json=dict(state="committed", result=self.saved)) if self.saved
                        else httpx.Response(404, json={"code": "NOT_FOUND"}))
            self.assertEqual(path, "/internal/v1/project/commit")
            self.assertEqual(self.revision, body["expected_revision_id"])
            self.commits.append(body)
            if self.conflict:
                return httpx.Response(409)
            self.saved = dict(project_id=self.project, revision_id=uid(),
                              manifest=dict(files=body["changes"]["upsert_files"]))
            self.interrupt("project")
            return httpx.Response(200, json=self.saved)
        if path.endswith(self.source["version_id"]):
            return httpx.Response(200, json=dict(self.source, size=3, mime="image/png", sha256=self.sha(b"png")))
        if path.endswith("/uploads"):
            decl = json.loads(req.content)
            handle = self.writes.setdefault(decl["write_id"], uid())
            upload = self.uploads.setdefault(handle, dict(decl=decl, version_id=uid(), artifact_id=uid()))
            self.assertEqual(decl, upload["decl"])
            self.interrupt("prepare")
            return httpx.Response(200, json=dict(upload_id=handle, version_id=upload["version_id"],
                                                  artifact_id=upload["artifact_id"], state="prepared"))
        handle = path.split("/")[-2]
        upload = self.uploads[handle]
        if req.method == "PUT":
            self.assertEqual(self.sha(req.content), upload["decl"]["sha256"])
            upload["body"] = req.content.decode()
            self.puts.append(upload["body"])
            self.interrupt("put:" + upload["body"])
            return httpx.Response(200, json={"upload_id": handle})
        self.assertTrue(path.endswith("/commit"))
        if "body" not in upload:
            return httpx.Response(409, json={"code": "CONTENT_NOT_READY"})
        self.interrupt("commit:" + upload["body"])
        version = dict(upload["decl"], store_id=self.store, artifact_id=upload["artifact_id"],
                       version_id=upload["version_id"], created_by=self.identity.user_id,
                       organization_id=self.identity.organization_id)
        if self.wrong:
            version["version_id"] = uid()
        return httpx.Response(200, json=version)

    def test_each_interruption_recovers_with_no_duplicate_writes(self):
        for phase in ["prepare", "put:png", "commit:png", "put:psd", "commit:psd",
                      "put:comparison_ab", "commit:comparison_ab", "project"]:
            with self.subTest(phase=phase):
                self.fail = phase
                with self.assertRaisesRegex(PhotoCraftError, "response unavailable"):
                    self.run_edit()
                self.assertIsNone(self.fail)
        result = self.run_edit()
        self.assertEqual(self.run_edit(), result)
        self.assertEqual(result.revision_id, self.saved["revision_id"])
        self.assertEqual(len(self.writes), 3)
        self.assertEqual(self.puts, list(self.outputs))
        self.assertEqual(len(self.commits), 1)
        self.assertNotIn("store_id", json.dumps(result.artifacts))
        self.denied = True
        with self.assertRaisesRegex(PhotoCraftError, "Access denied"):
            self.run_edit()

    def test_change_is_not_rebound_and_conflict_cannot_rebase(self):
        self.conflict = True
        with self.assertRaisesRegex(PhotoCraftError, "Expected revision"):
            self.run_edit()
        self.assertEqual(len(self.commits), 1)
        self.outputs["psd"].write_bytes(b"edited")
        with self.assertRaisesRegex(PhotoCraftError, "batch changed"):
            self.run_edit()
        self.assertEqual(self.puts, list(self.outputs))
        self.assertEqual(len(self.commits), 1)

    def test_unchanged_png_reuses_direct_version_but_comparison_and_psd_get_own_receipts(self):
        self.provenance["source_sha256"] = self.sha(b"png")
        result = self.run_edit()
        self.assertEqual(self.puts, ["psd", "comparison_ab"])
        self.assertEqual(result.artifacts["png"]["artifact_id"], self.provenance["source_artifact_id"])
        self.assertEqual(len({v["artifact_id"] for v in result.artifacts.values()}), 3)

    def test_bad_receipt_never_enters_project_and_resume_needs_no_rendered_files(self):
        self.wrong = True
        with self.assertRaisesRegex(PhotoCraftError, "receipt mismatch"):
            self.run_edit()
        self.assertEqual(self.commits, [])
        self.wrong = False
        for path in self.outputs.values():
            path.unlink()
        self.assertIsNone(self.client().resume(IdentityContext(uid(), uid()), self.project, "edit"))
        result, _, _ = self.client().resume(self.identity, self.project, "edit")
        self.assertEqual(self.puts, list(self.outputs))
        self.assertEqual(result.revision_id, self.saved["revision_id"])

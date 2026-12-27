"""Unit and live PhotoCraft v0.24.1 engine integration tests."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from photocraft_app.config import AppConfig, PUBLIC_TOOLS
from photocraft_app.engine_adapter import EngineAdapter
from photocraft_app.models import IdentityContext, OperationState, PhotoCraftError, SourceRef
from photocraft_app.operators import compute_outside_diff
from photocraft_app.project_client import LocalMockProjectClient
from photocraft_app.registry import build_etcd_registration, build_etcd_v3_put_body
from photocraft_app.sandbox import task_sandbox
from photocraft_app.server import create_app
from photocraft_app.studio_project_client import StudioProjectClient

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CLI = REPO_ROOT / ".tmp" / "photocraft-t3-1" / "bin" / "photocraft-cli.exe"


def _make_sample_png(path: Path, size: tuple[int, int] = (256, 256), color: tuple[int, int, int] = (180, 140, 120)) -> Path:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    # Add a green quadrant for color grading checks
    arr[: size[1] // 2, : size[0] // 2] = (40, 170, 60)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


class PhotoCraftAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = AppConfig(
            photocraft_cli=str(LOCAL_CLI) if LOCAL_CLI.is_file() else "photocraft-cli",
            sandbox_root=self.root / "sandbox",
            models_root=self.root / "models",
            assets_root=self.root / "assets",
            db_path=self.root / "ops.db",
        )
        self.project_client = LocalMockProjectClient(self.root / "projects")
        self.project_client.grant("org-a", "user-1", "proj-1", read=True, write=True)
        self.project_client.grant("org-a", "user-ro", "proj-1", read=True, write=False)
        self.sample_img = _make_sample_png(self.root / "sample.png")
        self.patch_img = _make_sample_png(self.root / "patch.png", (128, 128), (190, 150, 130))
        self.project_client.register_asset("proj-1", "rev-0", "vfa1_00000000-0000-7000-8000-000000000001", self.sample_img)
        self.project_client.register_asset("proj-1", "rev-0", "vfa1_00000000-0000-7000-8000-000000000004", self.patch_img)

        self.app = create_app(
            config=self.cfg,
            project_client=self.project_client,
            valid_tokens={"tok-valid"},
        )
        self.client = TestClient(self.app)
        self.headers = {
            "Authorization": "Bearer tok-valid",
            "X-User-Id": "user-1",
            "X-Organization-Id": "org-a",
        }

    def tearDown(self) -> None:
        self.app.state.service.stop()
        self.tmp.cleanup()

    def _rpc(self, method: str, params: dict | None = None, headers: dict | None = None):
        return self.client.post(
            "/mcp",
            headers=headers if headers is not None else self.headers,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        )

    def _wait_terminal(self, op_id: str, timeout: float = 30.0, headers: dict | None = None) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self._rpc("tools/call", {"name": "photocraft.operation.get", "arguments": {"operation_id": op_id}}, headers=headers)
            self.assertEqual(r.status_code, 200)
            data = r.json()["result"]
            if data["state"] in (OperationState.COMPLETED.value, OperationState.FAILED.value):
                return data
            time.sleep(0.1)
        self.fail(f"Operation {op_id} did not reach terminal state within {timeout}s")

    def test_budget_all_business_tools_without_processing(self):
        svc = self.app.state.service
        op, _ = svc.store.create_or_get(IdentityContext("user-1", "org-a"), "proj-1",
                                        "photocraft.color_grade", "existing", {})
        args = {"project_id": "proj-1", "source_revision_id": "rev-0",
                "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001"}
        with (patch.object(svc.store, "create_or_get", side_effect=AssertionError),
              patch.object(self.project_client, "pull_source", side_effect=AssertionError),
              patch.object(self.project_client, "commit_outputs", side_effect=AssertionError),
              patch.object(svc._queue, "put", side_effect=AssertionError)):
            for tool in PUBLIC_TOOLS:
                if tool == "photocraft.budget":
                    continue
                spec = dict(args)
                if tool == "photocraft.operation.get":
                    spec = {"operation_id": op.operation_id}
                if tool == "photocraft.composite_patch":
                    spec.update(roi_box=[10, 20, 80, 90], patch_artifact_id="vfa1_00000000-0000-7000-8000-000000000004")
                result = self._rpc("tools/call", {"name": "photocraft.budget", "arguments": {
                    "tool": tool, "arguments": spec}}).json()["result"]
                self.assertFalse(result["isError"], result)
                quote = result["structuredContent"]
                self.assertEqual(set(quote), {"tool", "estimated_at", "basis", "items", "status", "reason", "points"})
                self.assertEqual((quote["tool"], quote["status"], quote["items"], quote["points"]), (tool, "free", [], None))
                count = 0 if tool in ("photocraft.operation.get", "photocraft.document.inspect") else 3
                self.assertEqual(quote["basis"]["output_count"], count)
                if tool == "photocraft.composite_patch":
                    self.assertEqual(quote["basis"]["roi"], {"width": 70, "height": 70})
                self.assertNotIn("vfa1_", str(quote))
            self.assertEqual(svc.store.get_for_identity(IdentityContext("user-1", "org-a"), op.operation_id), op)

    def test_budget_acl_shape_and_metadata(self):
        svc = self.app.state.service
        args = {"project_id": "proj-1", "source_revision_id": "rev-0",
                "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001"}
        identity = IdentityContext("user-1", "org-a")
        def quote(target, spec, actor=identity):
            return svc.call_tool(actor, "photocraft.budget", {"tool": target, "arguments": spec})
        grade = "photocraft.color_grade"
        with patch.object(self.project_client, "source_metadata", return_value={"width": 1024, "height": 512, "size": 99}):
            q = quote(grade, args | {"crop_box": [0, 0, 32, 64], "curves": {}})
            self.assertEqual(q["basis"]["width"], 1024)
            self.assertEqual(q["basis"]["crop"], {"width": 32, "height": 64})
        for tool, spec, code in (
                ("photocraft.budget", {}, "tool_not_found"),
                ("image.edit", {}, "tool_not_found"),
                (grade, {}, "invalid_argument"),
                (grade, args | {"points": None}, "unsupported_parameter"),
                (grade, args | {"approval_id": None}, "unsupported_parameter"),
                (grade, args | {"crop_box": [1, 1, 1, 1]}, "invalid_argument"),
                (grade, args | {"source_revision_id": "unrelated"}, "ASSET_NOT_FOUND"),
                ("photocraft.composite_patch", args | {"roi_box": [0, 0, 1, 1],
                 "patch_artifact_id": "vfa1_00000000-0000-7000-8000-000000000007"}, "ASSET_NOT_FOUND")):
            with self.assertRaises(PhotoCraftError) as caught:
                quote(tool, spec)
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(PhotoCraftError) as caught:
            quote(grade, args, IdentityContext("user-ro", "org-a"))
        self.assertEqual(caught.exception.http_status, 403)
        for field in ("budget_limit", "approval_id"):
            with self.assertRaises(PhotoCraftError) as caught:
                svc.call_tool(identity, grade, args | {field: None})
            self.assertEqual(caught.exception.code, "unsupported_parameter")
            self.assertEqual(caught.exception.details["field"], field)

    def test_01_tools_list_and_command_batch_hidden(self) -> None:
        r = self._rpc("tools/list")
        self.assertEqual(r.status_code, 200)
        names = tuple(t["name"] for t in r.json()["result"]["tools"])
        self.assertEqual(names, PUBLIC_TOOLS)
        self.assertEqual(len(names), 9)

        reg = build_etcd_registration(self.cfg, installation_id="inst-1")
        self.assertEqual(tuple(t["name"] for t in reg["tools"]), PUBLIC_TOOLS)
        self.assertEqual(reg["domain"], "photocraft")
        self.assertEqual(reg["app_id"], "photocraft")
        self.assertEqual(reg["installation_id"], "inst-1")
        self.assertTrue(reg["endpoint"].endswith("/mcp"))
        self.assertTrue(reg["health_endpoint"].endswith("/healthz"))
        self.assertTrue(reg["updated_at"].endswith("Z"))

        r_models = self.client.get("/internal/models/status")
        self.assertEqual(r_models.status_code, 200)
        self.assertEqual(r_models.json()["required_count"], 7)

        r_bad = self._rpc("tools/call", {"name": "photocraft.command_batch", "arguments": {}})
        self.assertEqual(r_bad.status_code, 200)
        self.assertTrue(r_bad.json()["result"]["isError"])
        self.assertEqual(r_bad.json()["result"]["error"]["code"], "TOOL_NOT_FOUND")
        self.assertEqual(r_bad.json()["result"]["error"]["http_status"], 404)

    def test_fixed_inputs_do_not_accept_embedded_media_or_legacy_paths(self):
        args = dict(project_id="proj-1", source_revision_id="rev-0", idempotency_key="guard",
                    source_artifact_id="vfa1_00000000-0000-7000-8000-000000000001")
        for change in ({"source_file_id": "file-1"}, {"source_artifact_id": "old-id"},
                       {"content_base64": "body"}, {"curves": {"data_url": "data:image/png;base64,body"}}):
            result = self._rpc("tools/call", {"name": "photocraft.color_grade", "arguments": args | change})
            self.assertTrue(result.json()["result"]["isError"])
        self.assertFalse(self.project_client.commits)

    def test_mask_only_affects_the_declared_region(self):
        from photocraft_app.operators import composite_roi_patch_layer
        mask = self.root / "mask.png"
        Image.new("L", (128, 128), 0).save(mask)
        result = composite_roi_patch_layer(self.sample_img, self.patch_img, (16, 16, 144, 144), 4, self.root,
                                           mask_path=mask)
        with Image.open(result["patch_layer"]) as layer:
            self.assertIsNone(layer.getchannel("A").getbbox())

    def test_02_auth_and_source_reference_guardrails(self) -> None:
        self.assertEqual(self._rpc("tools/list", headers={}).status_code, 401)
        bad_h = dict(self.headers, Authorization="Bearer wrong")
        self.assertEqual(self._rpc("tools/list", headers=bad_h).status_code, 401)

        r_url = self._rpc(
            "tools/call",
            {
                "name": "photocraft.color_grade",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "https://evil.example/a.png",
                    "idempotency_key": "k-url",
                },
            },
        )
        self.assertEqual(r_url.status_code, 200)
        self.assertTrue(r_url.json()["result"]["isError"])
        self.assertEqual(r_url.json()["result"]["error"]["code"], "FORBIDDEN_SOURCE_REFERENCE")
        self.assertEqual(r_url.json()["result"]["error"]["http_status"], 400)

        # Invalid roi_box rejected pre-queue (no operation created)
        r_roi = self._rpc(
            "tools/call",
            {
                "name": "photocraft.composite_patch",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "patch_artifact_id": "vfa1_00000000-0000-7000-8000-000000000004",
                    "roi_box": [200, 200, 100, 100],
                    "idempotency_key": "k-bad-roi",
                },
            },
        )
        self.assertEqual(r_roi.status_code, 200)
        self.assertTrue(r_roi.json()["result"]["isError"])
        self.assertEqual(r_roi.json()["result"]["error"]["code"], "INVALID_ARGUMENT")
        self.assertEqual(r_roi.json()["result"]["error"]["http_status"], 400)

    def test_03_sandbox_traversal_and_symlink_escape_denied(self) -> None:
        outside = self.root / "secret.txt"
        outside.write_text("secret", encoding="utf-8")
        with task_sandbox(self.cfg.sandbox_root, "sb-test") as sb:
            with self.assertRaises(PhotoCraftError):
                sb.resolve_read("../secret.txt")
            with self.assertRaises(PhotoCraftError):
                sb.resolve_write(str(outside))
            link_path = sb.read_root / "escape_link.txt"
            try:
                os.symlink(outside, link_path)
            except OSError:
                pass
            else:
                with self.assertRaises(PhotoCraftError) as ctx:
                    sb.resolve_read("escape_link.txt")
                self.assertEqual(ctx.exception.code, "SANDBOX_SYMLINK_ESCAPE_DENIED")

    def test_04_oversized_4k_rejected_before_queue(self) -> None:
        big_path = _make_sample_png(self.root / "big.png", (4000, 2200))
        self.project_client.register_asset("proj-1", "rev-big", "vfa1_00000000-0000-7000-8000-000000000003", big_path)
        r = self._rpc(
            "tools/call",
            {
                "name": "photocraft.color_grade",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-big",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000003",
                    "idempotency_key": "k-big",
                },
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["result"]["isError"])
        self.assertEqual(r.json()["result"]["error"]["code"], "INPUT_DIMENSIONS_EXCEEDED")
        self.assertEqual(r.json()["result"]["error"]["http_status"], 413)

    @unittest.skipUnless(LOCAL_CLI.is_file(), "Local photocraft-cli.exe not present")
    def test_05_live_engine_color_grade_idempotency_and_cross_org(self) -> None:
        args = {
            "project_id": "proj-1",
            "source_revision_id": "rev-0",
            "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
            "idempotency_key": "k-grade-1",
            "greens_saturation": 35,
            "greens_lightness": 5,
        }
        r1 = self._rpc("tools/call", {"name": "photocraft.color_grade", "arguments": args})
        self.assertEqual(r1.status_code, 200)
        op_id = r1.json()["result"]["operation_id"]

        # Same key + same params -> idempotent replay returning identical operation_id
        r_dup = self._rpc("tools/call", {"name": "photocraft.color_grade", "arguments": args})
        self.assertEqual(r_dup.status_code, 200)
        self.assertEqual(r_dup.json()["result"]["operation_id"], op_id)

        # Same key + different params -> 409 IDEMPOTENCY_CONFLICT
        diff_args = dict(args, greens_saturation=80)
        r_conf = self._rpc("tools/call", {"name": "photocraft.color_grade", "arguments": diff_args})
        self.assertEqual(r_conf.status_code, 200)
        self.assertTrue(r_conf.json()["result"]["isError"])
        self.assertEqual(r_conf.json()["result"]["error"]["code"], "IDEMPOTENCY_CONFLICT")
        self.assertEqual(r_conf.json()["result"]["error"]["http_status"], 409)

        # Cross-org query denied
        other_org = dict(self.headers, **{"X-Organization-Id": "org-b"})
        r_cross = self._rpc("tools/call", {"name": "photocraft.operation.get", "arguments": {"operation_id": op_id}}, headers=other_org)
        self.assertEqual(r_cross.status_code, 200)
        self.assertTrue(r_cross.json()["result"]["isError"])
        self.assertEqual(r_cross.json()["result"]["error"]["http_status"], 403)

        # Same-org non-member query denied
        same_org_other = dict(self.headers, **{"X-User-Id": "user-nonmember"})
        r_nonmem = self._rpc("tools/call", {"name": "photocraft.operation.get", "arguments": {"operation_id": op_id}}, headers=same_org_other)
        self.assertEqual(r_nonmem.status_code, 200)
        self.assertTrue(r_nonmem.json()["result"]["isError"])
        self.assertEqual(r_nonmem.json()["result"]["error"]["http_status"], 403)

        # Read-only user write attempt denied (zero partial artifacts)
        ro_headers = dict(self.headers, **{"X-User-Id": "user-ro"})
        r_ro = self._rpc("tools/call", {"name": "photocraft.color_grade", "arguments": dict(args, idempotency_key="k-ro-deny")}, headers=ro_headers)
        self.assertEqual(r_ro.status_code, 200)
        done_ro = self._wait_terminal(r_ro.json()["result"]["operation_id"], headers=ro_headers)
        self.assertEqual(done_ro["state"], "failed")
        self.assertEqual(done_ro["error"]["code"], "PERMISSION_DENIED")

        done = self._wait_terminal(op_id)
        self.assertEqual(done["state"], "completed")
        self.assertEqual(done["provenance"]["reversibility_max_diff"], 0)
        self.assertTrue(done["result"]["source_sha256_unchanged"])

        # Inspect committed PSD via synchronous tool
        new_rev = done["result"]["new_revision_id"]
        psd_art_id = done["result"]["artifacts"]["psd"]["artifact_id"]
        r_ins = self._rpc(
            "tools/call",
            {
                "name": "photocraft.document.inspect",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": new_rev,
                    "source_artifact_id": psd_art_id,
                },
            },
        )
        self.assertEqual(r_ins.status_code, 200)
        layer_names = [l["name"] for l in r_ins.json()["result"]["layers"]]
        self.assertIn("GreenBoost", layer_names)

    @unittest.skipUnless(LOCAL_CLI.is_file(), "Local photocraft-cli.exe not present")
    def test_06_live_portrait_retouch_and_roi_patch_outside_diff_zero(self) -> None:
        # 1. Portrait retouch with pores + local warp
        r_p = self._rpc(
            "tools/call",
            {
                "name": "photocraft.portrait_retouch",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "idempotency_key": "k-retouch-1",
                    "strength": "medium",
                    "add_pores": True,
                    "control_points": [{"x": 160, "y": 160, "dx": 2.0, "dy": -1.5, "radius": 32}],
                },
            },
        )
        self.assertEqual(r_p.status_code, 200)
        done_p = self._wait_terminal(r_p.json()["result"]["operation_id"])
        self.assertEqual(done_p["state"], "completed")
        self.assertEqual(done_p["provenance"]["reversibility_max_diff"], 0)

        # Reset head to rev-0 for independent ROI patch test
        self.project_client.heads["proj-1"] = "rev-0"
        r_roi = self._rpc(
            "tools/call",
            {
                "name": "photocraft.composite_patch",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "patch_artifact_id": "vfa1_00000000-0000-7000-8000-000000000004",
                    "roi_box": [64, 64, 192, 192],
                    "feather_px": 16,
                    "idempotency_key": "k-roi-1",
                },
            },
        )
        self.assertEqual(r_roi.status_code, 200)
        done_roi = self._wait_terminal(r_roi.json()["result"]["operation_id"])
        self.assertEqual(done_roi["state"], "completed")
        self.assertEqual(done_roi["result"]["metrics"]["outside_diff"], 0)
        self.assertEqual(done_roi["provenance"]["reversibility_max_diff"], 0)


    @unittest.skipUnless(LOCAL_CLI.is_file(), "Local photocraft-cli.exe not present")
    def test_07_revision_conflict_and_serial_queue(self) -> None:
        # Advance head revision so rev-0 commit triggers REVISION_CONFLICT
        self.project_client.heads["proj-1"] = "rev-newer"
        r = self._rpc(
            "tools/call",
            {
                "name": "photocraft.color_grade",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "idempotency_key": "k-conflict-1",
                },
            },
        )
        self.assertEqual(r.status_code, 200)
        done = self._wait_terminal(r.json()["result"]["operation_id"])
        self.assertEqual(done["state"], "failed")
        self.assertEqual(done["error"]["code"], "REVISION_CONFLICT")
        self.assertEqual(self.project_client.heads["proj-1"], "rev-newer")

        # Submit 2 concurrent tasks on separate projects -> verify serial non-overlapping intervals AND both completed
        self.project_client.heads["proj-1"] = "rev-0"
        self.project_client.grant("org-a", "user-1", "proj-2", read=True, write=True)
        self.project_client.register_asset("proj-2", "rev-0", "vfa1_00000000-0000-7000-8000-000000000002", self.sample_img)
        r1 = self._rpc(
            "tools/call",
            {
                "name": "photocraft.color_grade",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "idempotency_key": "k-serial-1",
                },
            },
        )
        r2 = self._rpc(
            "tools/call",
            {
                "name": "photocraft.color_grade",
                "arguments": {
                    "project_id": "proj-2",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000002",
                    "idempotency_key": "k-serial-2",
                },
            },
        )
        d1 = self._wait_terminal(r1.json()["result"]["operation_id"])
        d2 = self._wait_terminal(r2.json()["result"]["operation_id"])
        self.assertEqual(d1["state"], "completed")
        self.assertEqual(d2["state"], "completed")
        self.assertIsNotNone(d1["started_at"])
        self.assertIsNotNone(d1["finished_at"])
        self.assertIsNotNone(d2["started_at"])
        # Task 2 started after Task 1 finished (strictly serial concurrency=1)
        self.assertGreaterEqual(d2["started_at"], d1["finished_at"])

    @unittest.skipUnless(LOCAL_CLI.is_file(), "Local photocraft-cli.exe not present")
    def test_08_live_sfx_makeup_and_atmosphere_layers(self) -> None:
        r_sfx = self._rpc(
            "tools/call",
            {
                "name": "photocraft.apply_sfx_makeup",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "idempotency_key": "k-sfx-1",
                    "anchor_region": "cheek",
                    "normalized_length": 0.25,
                },
            },
        )
        self.assertEqual(r_sfx.status_code, 200)
        done_sfx = self._wait_terminal(r_sfx.json()["result"]["operation_id"])
        self.assertEqual(done_sfx["state"], "completed")
        self.assertEqual(done_sfx["provenance"]["reversibility_max_diff"], 0)
        sfx_layers = [l["name"] for l in done_sfx["result"]["layers"]]
        self.assertIn("SFXMakeupOverlay", sfx_layers)

        self.project_client.heads["proj-1"] = "rev-0"
        r_atmo = self._rpc(
            "tools/call",
            {
                "name": "photocraft.add_atmosphere",
                "arguments": {
                    "project_id": "proj-1",
                    "source_revision_id": "rev-0",
                    "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001",
                    "idempotency_key": "k-atmo-1",
                    "midground_opacity": 0.5,
                    "foreground_opacity": 0.2,
                    "tint_rgb": [205, 220, 238],
                },
            },
        )
        self.assertEqual(r_atmo.status_code, 200)
        done_atmo = self._wait_terminal(r_atmo.json()["result"]["operation_id"])
        self.assertEqual(done_atmo["state"], "completed")
        self.assertEqual(done_atmo["provenance"]["reversibility_max_diff"], 0)
        atmo_layers = [l["name"] for l in done_atmo["result"]["layers"]]
        self.assertIn("AtmosphereMidgroundHaze", atmo_layers)
        self.assertIn("AtmosphereForegroundMist", atmo_layers)

    def test_09_etcd_put_body_and_studio_client_headers(self) -> None:
        import base64
        import json

        reg = build_etcd_registration(self.cfg)
        body = build_etcd_v3_put_body("/verdantflare/mcp/services/photocraft", reg, lease_id=999)
        self.assertEqual(base64.b64decode(body["key"]).decode("utf-8"), "/verdantflare/mcp/services/photocraft")
        decoded = json.loads(base64.b64decode(body["value"]).decode("utf-8"))
        self.assertEqual(decoded["domain"], "photocraft")
        self.assertEqual(body["lease"], "999")

        sc = StudioProjectClient("https://studio-project:8095", "https://artifact:8094", internal_token="int-tok")
        hdrs = sc._headers(IdentityContext(user_id="u1", organization_id="o1", bearer_token="user-tok"))
        self.assertEqual(hdrs["Authorization"], "Bearer int-tok")
        self.assertEqual(hdrs["X-User-Id"], "u1")
        self.assertEqual(hdrs["X-Organization-Id"], "o1")

    def test_10_internal_token_strict_enforcement(self) -> None:
        strict_cfg = AppConfig(
            app_version="0.1.3",
            db_path=self.root / "strict.db",
            sandbox_root=self.root / "strict_sandbox",
            assets_root=self.root / "strict_assets",
            models_root=self.root / "strict_models",
            storage_mode="local",
            internal_token="paired-secret-token-12345",
            etcd_enable=False,
        )
        strict_app = create_app(config=strict_cfg, project_client=self.project_client)
        with TestClient(strict_app) as client:
            bad_resp = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                headers={"Authorization": "Bearer wrong-token", "X-User-Id": "u1", "X-Organization-Id": "o1"},
            )
            self.assertEqual(bad_resp.status_code, 401)
            ok_resp = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "photocraft.operation.get", "arguments": {"operation_id": "nonexistent"}}},
                headers={"Authorization": "Bearer paired-secret-token-12345", "X-User-Id": "u1", "X-Organization-Id": "o1"},
            )
            self.assertEqual(ok_resp.status_code, 200)
            self.assertTrue(ok_resp.json()["result"]["isError"])
            self.assertEqual(ok_resp.json()["result"]["error"]["code"], "OPERATION_NOT_FOUND")

    def test_11_listen_host_priority_safe_default_and_etcd_disabled(self) -> None:
        from unittest.mock import patch
        from photocraft_app import entrypoint
        from photocraft_app.registry import start_registrar_from_env

        # 1. Default without env vars binds safely to 127.0.0.1 and keeps etcd disabled
        with patch.dict(os.environ, {}, clear=True):
            cfg_default = AppConfig.from_env()
            self.assertEqual(cfg_default.host, "127.0.0.1")
            self.assertEqual(cfg_default.port, 8444)
            self.assertFalse(cfg_default.etcd_enable)
            self.assertIsNone(start_registrar_from_env(cfg_default))

        # 2. PHOTOCRAFT_LISTEN_HOST takes priority over PHOTOCRAFT_HOST
        with patch.dict(
            os.environ,
            {
                "PHOTOCRAFT_LISTEN_HOST": "127.0.0.1",
                "PHOTOCRAFT_HOST": "0.0.0.0",
                "PHOTOCRAFT_ETCD_ENABLE": "false",
            },
            clear=True,
        ):
            cfg_pri = AppConfig.from_env()
            self.assertEqual(cfg_pri.host, "127.0.0.1")
            self.assertFalse(cfg_pri.etcd_enable)
            self.assertIsNone(start_registrar_from_env(cfg_pri))

            app_loopback = create_app(config=cfg_pri, project_client=self.project_client, valid_tokens={"tok-loop"})
            with TestClient(app_loopback) as client:
                self.assertIsNone(app_loopback.state.registrar)
                hz = client.get("/healthz")
                self.assertEqual(hz.status_code, 200)
                self.assertEqual(hz.json()["status"], "ok")

            with patch("uvicorn.run") as mock_run:
                rc = entrypoint.main()
                self.assertEqual(rc, 0)
                mock_run.assert_called_once_with(
                    "photocraft_app.server:create_app",
                    factory=True,
                    host="127.0.0.1",
                    port=8444,
                )

        # 3. Unset/blank PHOTOCRAFT_LISTEN_HOST falls back to PHOTOCRAFT_HOST
        with patch.dict(
            os.environ,
            {
                "PHOTOCRAFT_LISTEN_HOST": "   ",
                "PHOTOCRAFT_HOST": "127.0.0.1",
                "PHOTOCRAFT_ETCD_ENABLE": "false",
            },
            clear=True,
        ):
            cfg_fb = AppConfig.from_env()
            self.assertEqual(cfg_fb.host, "127.0.0.1")
            self.assertFalse(cfg_fb.etcd_enable)


if __name__ == "__main__":
    unittest.main()

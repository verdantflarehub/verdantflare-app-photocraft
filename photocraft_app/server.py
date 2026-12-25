"""FastAPI + JSON-RPC MCP server for verdantflare-app-photocraft with single-worker serial queue."""

from __future__ import annotations

import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from PIL import Image

from .budget import estimate, reject_limits
from .config import AppConfig, PHOTOCRAFT_VERSION, PUBLIC_TOOLS
from .engine_adapter import AdjustmentSpec, EngineAdapter, LayerOverlaySpec
from .models import IdentityContext, OperationState, PhotoCraftError, SourceRef
from .operators import (
    apply_local_mesh_warp,
    apply_sfx_makeup_overlay,
    composite_roi_patch_layer,
    compute_outside_diff,
    generate_atmosphere_overlays,
    generate_film_grain_overlay,
    generate_makeup_highlight_overlay,
    generate_skin_retouch_overlays,
    inspect_models_volume,
    make_ab_comparison,
    sha256_file,
)
from .project_client import LocalMockProjectClient, ProjectStorageClient
from .registry import build_etcd_registration, build_tool_schemas, start_registrar_from_env
from .sandbox import task_sandbox
from .studio_project_client import StudioProjectClient


class PhotoCraftService:
    """Core service coordinating serial execution (concurrency=1), sandbox isolation, and Project commits."""

    def __init__(
        self,
        config: AppConfig,
        store: Any,
        project_client: ProjectStorageClient,
        engine: EngineAdapter | None = None,
    ):
        self.config = config
        self.store = store
        self.project_client = project_client
        self.engine = engine or EngineAdapter(config.photocraft_cli, config.default_timeout_seconds)
        self._queue: queue.Queue[tuple[str, IdentityContext, dict[str, Any]]] = queue.Queue()
        self._admission = threading.Lock()
        self._active = set()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="photocraft-serial-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(("__STOP__", IdentityContext("", ""), {}))
        self._worker.join(timeout=5.0)

    def list_tools(self) -> list[dict[str, Any]]:
        return build_tool_schemas()

    def call_tool(self, identity: IdentityContext, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in PUBLIC_TOOLS:
            raise PhotoCraftError("TOOL_NOT_FOUND", f"Tool '{name}' is not available on public MCP", 404)
        def embedded(value):
            if isinstance(value, dict):
                return any(k in {"content_ref", "base64", "image_base64", "bytes", "data_url"} or embedded(v)
                           for k, v in value.items())
            if isinstance(value, list):
                return any(embedded(v) for v in value)
            return isinstance(value, str) and (value.lower().startswith("data:") or len(value) > 1024)

        reject_limits(arguments)
        if name == "photocraft.budget":
            return estimate(self, identity, arguments, embedded)
        if embedded(arguments):
            raise PhotoCraftError("INVALID_ARGUMENT", "Media must be supplied by fixed ID", 400)
        schema = next(tool["inputSchema"] for tool in self.list_tools() if tool["name"] == name)
        if not isinstance(arguments, dict) or set(arguments) - schema["properties"].keys():
            raise PhotoCraftError("INVALID_ARGUMENT", "Unknown PhotoCraft argument", 400)
        if any(not isinstance(arguments.get(k), str) or not arguments[k].strip()
               for k in schema["required"] if k != "roi_box"):
            raise PhotoCraftError("INVALID_ARGUMENT", "Missing required argument", 400)
        if name == "photocraft.operation.get":
            op_id = str(arguments.get("operation_id", "")).strip()
            if not op_id:
                raise PhotoCraftError("INVALID_ARGUMENT", "operation_id is required", 400)
            record = self.store.get_for_identity(identity, op_id)
            if isinstance(self.project_client, StudioProjectClient):
                self.project_client.authorize(identity, record.project_id, record.provenance.get("source_revision_id"))
                with self._admission:
                    if (record.state == OperationState.RUNNING and op_id not in self._active
                            and self.project_client.staged(identity, record.project_id, "commit_" + op_id)):
                        return dict(record.to_dict(), state="retryable")
            return record.to_dict()

        if name == "photocraft.document.inspect":
            ref = self._parse_source_ref(arguments)
            with task_sandbox(self.config.sandbox_root, f"inspect_{int(time.time()*1000)}") as sb:
                dst = sb.resolve_read("document.psd")
                pulled = self.project_client.pull_source(identity, ref, dst)
                self._validate_size_limits(pulled.local_path, pulled.size_bytes, check_image=False)
                info = self.engine.inspect_document(pulled.local_path)
                info["source_sha256"] = pulled.sha256
                return info

        # Async tools: validate source ref, tool-specific parameters, idempotency, and admission limits before queuing
        ref = self._parse_source_ref(arguments)
        idempotency_key = str(arguments.get("idempotency_key", "")).strip()
        if not idempotency_key:
            raise PhotoCraftError("INVALID_ARGUMENT", "idempotency_key is required for async tools", 400)
        existing = self.store.lookup(identity, ref.project_id, name, idempotency_key, arguments)
        if existing:
            if isinstance(self.project_client, StudioProjectClient):
                self.project_client.authorize(identity, ref.project_id, ref.source_revision_id, write=True)
                op = existing.operation_id
                with self._admission:
                    if (op not in self._active and existing.state in (OperationState.RUNNING, OperationState.RETRYABLE)
                            and self.project_client.staged(identity, ref.project_id, "commit_" + op)
                            and self.store.requeue(op)):
                        self._active.add(op)
                        self._queue.put((op, identity, {"tool": name, "arguments": arguments}))
                existing = self.store.get_for_identity(identity, op)
            return existing.to_dict()
        if name == "photocraft.composite_patch":
            for field in ("patch_artifact_id", "mask_artifact_id"):
                if field == "patch_artifact_id" or field in arguments:
                    SourceRef(ref.project_id, ref.source_revision_id, arguments.get(field)).validate()
            roi_list = arguments.get("roi_box")
            if not isinstance(roi_list, list) or len(roi_list) != 4:
                raise PhotoCraftError("INVALID_ARGUMENT", "roi_box must be [x1, y1, x2, y2]", 400)
            try:
                x1, y1, x2, y2 = (int(v) for v in roi_list)
            except (TypeError, ValueError) as exc:
                raise PhotoCraftError("INVALID_ARGUMENT", "roi_box coordinates must be integers", 400) from exc
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                raise PhotoCraftError("INVALID_ARGUMENT", f"Invalid roi_box coordinates: {roi_list}", 400)
        # Verify read/write access & image size bounds before accepting into queue
        with task_sandbox(self.config.sandbox_root, f"admit_{int(time.time()*1000)}") as sb:
            probe_path = sb.resolve_read("probe.png")
            pulled = self.project_client.pull_source(identity, ref, probe_path)
            self._validate_size_limits(pulled.local_path, pulled.size_bytes, check_image=True)
            if name == "photocraft.composite_patch":
                with Image.open(pulled.local_path) as im:
                    bw, bh = im.size
                x1, y1, x2, y2 = (int(v) for v in arguments["roi_box"])
                if x2 > bw or y2 > bh:
                    raise PhotoCraftError("INVALID_ARGUMENT", f"roi_box {arguments['roi_box']} exceeds image {bw}x{bh}", 400)

        with self._admission:
            rec, created = self.store.create_or_get(identity, ref.project_id, name, idempotency_key, arguments)
            if created:
                self._active.add(rec.operation_id)
                self._queue.put((rec.operation_id, identity, {"tool": name, "arguments": arguments}))
        return rec.to_dict()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            op_id, identity, job = self._queue.get()
            if op_id == "__STOP__":
                break
            try:
                self.store.mark_executing(op_id)
                print(f"[photocraft-worker] start op_id={op_id} tool={job['tool']}", flush=True)
                result, provenance = self._execute_job(op_id, identity, job["tool"], job["arguments"])
                self.store.mark_completed(op_id, result, provenance)
                print(f"[photocraft-worker] completed op_id={op_id} tool={job['tool']} rev={result.get('new_revision_id')}", flush=True)
            except PhotoCraftError as exc:
                retry = exc.http_status >= 500 and isinstance(self.project_client, StudioProjectClient) and (
                    self.project_client.staged(identity, job["arguments"]["project_id"], "commit_" + op_id))
                self.store.mark_failed(op_id, exc.to_dict(), OperationState.RETRYABLE if retry else OperationState.FAILED)
                print(f"[photocraft-worker] failed op_id={op_id} code={exc.code}", flush=True)
            except Exception:  # pragma: no cover - defensive catch
                self.store.mark_failed(
                    op_id,
                    {"code": "INTERNAL_ERROR", "message": "Operation failed"},
                    OperationState.FAILED,
                )
            finally:
                with self._admission:
                    self._active.discard(op_id)
                self._queue.task_done()

    def _execute_job(
        self,
        op_id: str,
        identity: IdentityContext,
        tool_name: str,
        args: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        ref = self._parse_source_ref(args)
        if isinstance(self.project_client, StudioProjectClient):
            saved = self.project_client.resume(identity, ref.project_id, "commit_" + op_id)
            if saved:
                committed, metadata, provenance = saved
                return self._result(committed, metadata), provenance
        with task_sandbox(self.config.sandbox_root, op_id, cleanup=True) as sb:
            src_local = sb.resolve_read("source.png")
            pulled = self.project_client.pull_source(identity, ref, src_local)
            self._validate_size_limits(pulled.local_path, pulled.size_bytes, check_image=True)

            out_psd = sb.resolve_write("result.psd")
            out_png = sb.resolve_write("result.png")
            out_ab = sb.resolve_write("comparison_ab.png")
            overlays: list[LayerOverlaySpec] = []
            adjustments: list[AdjustmentSpec] = []
            metrics: dict[str, Any] = {}

            if tool_name == "photocraft.portrait_retouch":
                strength = str(args.get("strength", "medium"))
                add_pores = bool(args.get("add_pores", True))
                if strength != "none":
                    skin_info = generate_skin_retouch_overlays(
                        src_local, sb.write_root, strength=strength, add_pores=add_pores, models_root=self.config.models_root
                    )
                    overlays.append(LayerOverlaySpec("SkinMask", skin_info["skin_mask_path"], "Normal", 1.0, visible=False))
                    overlays.append(LayerOverlaySpec("SkinLowFreqEven", skin_info["low_freq_layer"], "Normal", 1.0))
                    if add_pores:
                        overlays.append(LayerOverlaySpec("SkinHighFreqPores", skin_info["pore_layer"], "SoftLight", 0.45))
                    metrics["skin"] = {k: v for k, v in skin_info.items() if not isinstance(v, Path)}
                if args.get("control_points"):
                    warp_info = apply_local_mesh_warp(src_local, sb.write_root, args["control_points"])
                    overlays.append(LayerOverlaySpec("LocalMeshWarp", warp_info["warp_layer"], "Normal", 1.0))
                    metrics["warp"] = {k: v for k, v in warp_info.items() if not isinstance(v, Path)}
                if args.get("highlights"):
                    hl_intensity = float(args.get("highlight_intensity", 0.40))
                    hl_info = generate_makeup_highlight_overlay(
                        src_local, sb.write_root, models_root=self.config.models_root, intensity=hl_intensity
                    )
                    overlays.append(LayerOverlaySpec("MakeupHighlight", hl_info["highlight_layer"], "Screen", 1.0))
                    metrics["highlight"] = {k: v for k, v in hl_info.items() if not isinstance(v, Path)}

            elif tool_name == "photocraft.color_grade":
                has_explicit_other = bool(
                    args.get("lut_preset")
                    or args.get("lut_file")
                    or args.get("curves")
                    or args.get("color_balance")
                    or args.get("grain_amount")
                )
                g_sat = float(args.get("greens_saturation", 0.0 if has_explicit_other else 30.0))
                g_light = float(args.get("greens_lightness", 0.0 if has_explicit_other else 4.0))
                if g_sat != 0.0 or g_light != 0.0:
                    adjustments.append(
                        AdjustmentSpec(
                            "layer.newAdjustmentLayer.hueSaturation",
                            {"name": "GreenBoost", "greens": {"hue": 0, "saturation": g_sat, "lightness": g_light}},
                        )
                    )
                if isinstance(args.get("color_balance"), dict):
                    cb_params = {"name": "ColorBalance", **args["color_balance"]}
                    adjustments.append(AdjustmentSpec("layer.newAdjustmentLayer.colorBalance", cb_params))
                if isinstance(args.get("curves"), dict):
                    cv_params = {"name": "CrossShotCurves", **args["curves"]}
                    adjustments.append(AdjustmentSpec("layer.newAdjustmentLayer.curves", cv_params))
                lut_file = args.get("lut_file")
                lut_preset = args.get("lut_preset")
                lut_opacity = float(max(0.0, min(1.0, float(args.get("lut_opacity", 1.0)))))
                if lut_file:
                    safe_lut = Path(str(lut_file)).name
                    lut_path = self.config.assets_root / "luts" / safe_lut
                    if not lut_path.is_file():
                        raise PhotoCraftError("INVALID_ARGUMENT", f"Managed LUT file not found: {safe_lut}", 400)
                    adjustments.append(
                        AdjustmentSpec(
                            "layer.newAdjustmentLayer.colorLookup",
                            {"name": "FilmLUT", "file": str(lut_path), "opacity": lut_opacity},
                        )
                    )
                    metrics["lut"] = {
                        "file": safe_lut,
                        "sha256": sha256_file(lut_path),
                        "opacity": lut_opacity,
                    }
                elif lut_preset:
                    adjustments.append(
                        AdjustmentSpec(
                            "layer.newAdjustmentLayer.colorLookup",
                            {"name": "FilmLUT", "lut": str(lut_preset), "opacity": lut_opacity},
                        )
                    )
                    metrics["lut"] = {"preset": str(lut_preset), "opacity": lut_opacity}
                grain_amount = float(args.get("grain_amount", 0.0))
                if grain_amount > 0.0:
                    grain_seed = int(args.get("grain_seed", 42))
                    grain_info = generate_film_grain_overlay(
                        src_local, sb.write_root, grain_amount=grain_amount, seed=grain_seed
                    )
                    overlays.append(LayerOverlaySpec("FilmGrain", grain_info["grain_layer"], "SoftLight", 1.0))
                    metrics["film_grain"] = {k: v for k, v in grain_info.items() if not isinstance(v, Path)}

            elif tool_name == "photocraft.composite_patch":
                roi_list = args.get("roi_box")
                if not isinstance(roi_list, list) or len(roi_list) != 4:
                    raise PhotoCraftError("INVALID_ARGUMENT", "roi_box must be [x1, y1, x2, y2]", 400)
                roi_box = tuple(int(v) for v in roi_list)
                patch_ref = SourceRef(
                    project_id=ref.project_id,
                    source_revision_id=ref.source_revision_id,
                    source_artifact_id=args.get("patch_artifact_id"),
                )
                patch_local = sb.resolve_read("patch.png")
                patch = self.project_client.pull_source(identity, patch_ref, patch_local)
                self._validate_size_limits(patch_local, patch.size_bytes)
                mask_local = None
                if "mask_artifact_id" in args:
                    mask_local = sb.resolve_read("mask.png")
                    mask = self.project_client.pull_source(identity, SourceRef(
                        ref.project_id, ref.source_revision_id, args["mask_artifact_id"]), mask_local)
                    self._validate_size_limits(mask_local, mask.size_bytes)
                    with Image.open(mask_local) as im:
                        if im.size != (roi_box[2] - roi_box[0], roi_box[3] - roi_box[1]):
                            raise PhotoCraftError("INVALID_MASK", "Mask must match ROI dimensions", 400)
                feather_px = int(args.get("feather_px", 16))
                comp = composite_roi_patch_layer(src_local, patch_local, roi_box, feather_px, sb.write_root, mask_path=mask_local)
                overlays.append(LayerOverlaySpec("ROIPatchComposite", comp["patch_layer"], "Normal", 1.0))
                metrics["roi"] = {"roi_box": list(roi_box), "feather_px": comp["feather_px"]}

            elif tool_name == "photocraft.apply_sfx_makeup":
                sfx_info = apply_sfx_makeup_overlay(
                    src_local,
                    sb.write_root,
                    self.config.assets_root,
                    asset_name=str(args.get("asset_name", "scar-linear-baseline-512x256.png")),
                    anchor_region=str(args.get("anchor_region", "cheek")),
                    normalized_center=args.get("normalized_center"),
                    normalized_length=float(args.get("normalized_length", 0.22)),
                    angle_deg=float(args.get("angle_deg", -15.0)),
                    models_root=self.config.models_root,
                )
                blend = str(args.get("blend", "Multiply"))
                opacity = float(args.get("opacity", 0.85))
                overlays.append(LayerOverlaySpec("SFXMakeupMask", sfx_info["sfx_mask_path"], "Normal", 1.0, visible=False))
                overlays.append(LayerOverlaySpec("SFXMakeupOverlay", sfx_info["sfx_layer"], blend, opacity))
                metrics["sfx"] = {k: v for k, v in sfx_info.items() if not isinstance(v, Path)}

            elif tool_name == "photocraft.add_atmosphere":
                tint_arg = args.get("tint_rgb")
                tint = tint_arg if isinstance(tint_arg, list) and len(tint_arg) == 3 else (210, 224, 240)
                atmo_info = generate_atmosphere_overlays(
                    src_local,
                    sb.write_root,
                    self.config.assets_root,
                    midground_opacity=float(args.get("midground_opacity", 0.45)),
                    foreground_opacity=float(args.get("foreground_opacity", 0.22)),
                    tint_rgb=tint,
                    models_root=self.config.models_root,
                )
                overlays.append(LayerOverlaySpec("AtmosphereMidgroundHaze", atmo_info["midground_layer"], "Screen", 1.0))
                overlays.append(LayerOverlaySpec("SubjectCutout", atmo_info["subject_cutout_layer"], "Normal", 1.0))
                overlays.append(LayerOverlaySpec("AtmosphereForegroundMist", atmo_info["foreground_layer"], "Screen", 1.0))
                metrics["atmosphere"] = {k: v for k, v in atmo_info.items() if not isinstance(v, Path)}

            elif tool_name == "photocraft.export_review":
                adjustments.append(
                    AdjustmentSpec(
                        "layer.newAdjustmentLayer.curves",
                        {"name": "export_review_adjust", "points": [[0, 0], [128, 128], [255, 255]]},
                    )
                )

            job_timeout = args.get("timeout_seconds")
            if job_timeout is not None:
                job_timeout = max(1, min(self.config.max_timeout_seconds, int(job_timeout)))
            doc_info = self.engine.compose_psd_and_png(
                src_local, out_psd, out_png, overlays=overlays, adjustments=adjustments, timeout_seconds=job_timeout
            )
            restore_diff = self.engine.verify_reversibility(src_local, out_psd, sb.write_root)
            psd_parity = self.engine.verify_psd_tools_parity(out_psd, doc_info)

            if tool_name == "photocraft.composite_patch":
                roi_tuple = tuple(int(v) for v in args["roi_box"])
                metrics["outside_diff"] = compute_outside_diff(src_local, out_png, roi_tuple)

            crop_arg = args.get("crop_box")
            crop_box = tuple(int(v) for v in crop_arg) if isinstance(crop_arg, list) and len(crop_arg) == 4 else None
            make_ab_comparison(src_local, out_png, out_ab, crop_box=crop_box)

            provenance = {
                "operation_id": op_id,
                "source_project_id": ref.project_id,
                "source_revision_id": pulled.revision_id,
                "source_artifact_id": pulled.artifact_id,
                "source_sha256": pulled.sha256,
                **{k: args[k] for k in ("patch_artifact_id", "mask_artifact_id") if k in args},
                "engine_version": PHOTOCRAFT_VERSION,
                "reversibility_max_diff": restore_diff,
                "psd_tools_parity": psd_parity,
            }
            metadata = {"layers": doc_info.get("layers", []), "metrics": metrics,
                        "source_sha256_unchanged": sha256_file(src_local) == pulled.sha256}
            committed = self.project_client.commit_outputs(
                identity=identity,
                project_id=ref.project_id,
                expected_revision_id=ref.source_revision_id,
                commit_id=f"commit_{op_id}",
                outputs={"png": out_png, "psd": out_psd, "comparison_ab": out_ab},
                provenance=provenance,
                metadata=metadata,
            )
            return self._result(committed, metadata), provenance

    @staticmethod
    def _result(committed, metadata):
        return dict(metadata, project_id=committed.project_id, new_revision_id=committed.revision_id,
                    artifacts=committed.artifacts)

    @staticmethod
    def _parse_source_ref(args: dict[str, Any]) -> SourceRef:
        ref = SourceRef(
            project_id=str(args.get("project_id", "")),
            source_revision_id=str(args.get("source_revision_id", "")),
            source_artifact_id=args.get("source_artifact_id"),
        )
        ref.validate()
        return ref

    def _validate_size_limits(self, path: Path, size_bytes: int, check_image: bool = True) -> None:
        if size_bytes > self.config.max_file_bytes:
            raise PhotoCraftError(
                "INPUT_FILE_TOO_LARGE",
                f"File size {size_bytes} exceeds hard limit {self.config.max_file_bytes} bytes",
                413,
            )
        if check_image:
            with Image.open(path) as im:
                w, h = im.size
            if max(w, h) > max(self.config.max_width, self.config.max_height) or (w * h) > (
                self.config.max_width * self.config.max_height
            ):
                raise PhotoCraftError(
                    "INPUT_DIMENSIONS_EXCEEDED",
                    f"Image {w}x{h} exceeds hard 4K limit ({self.config.max_width}x{self.config.max_height})",
                    413,
                )


def create_app(
    config: AppConfig | None = None,
    project_client: ProjectStorageClient | None = None,
    engine: EngineAdapter | None = None,
    valid_tokens: set[str] | None = None,
) -> FastAPI:
    from .store import OperationStore

    cfg = config or AppConfig.from_env()
    effective_valid_tokens = valid_tokens
    if effective_valid_tokens is None and cfg.internal_token:
        effective_valid_tokens = {cfg.internal_token}
    store = OperationStore(cfg.db_path)
    if project_client is not None:
        pclient = project_client
    elif cfg.storage_mode == "studio":
        pclient = StudioProjectClient(
            project_url=cfg.project_service_url,
            artifact_url=cfg.artifact_service_url,
            internal_token=cfg.internal_token,
            project_token=cfg.project_service_token,
            artifact_token=cfg.artifact_service_token,
            journal_path=cfg.db_path,
        )
    else:
        pclient = LocalMockProjectClient(cfg.sandbox_root / "_mock_project_store")
    service = PhotoCraftService(cfg, store, pclient, engine=engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        registrar = start_registrar_from_env(cfg)
        _app.state.registrar = registrar
        try:
            yield
        finally:
            if registrar is not None:
                registrar.stop()
            service.stop()

    app = FastAPI(title="VerdantFlare PhotoCraft MCP", version=cfg.app_version, lifespan=lifespan)
    app.state.service = service
    app.state.config = cfg
    app.state.registrar = None

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": cfg.service_name,
            "version": cfg.app_version,
            "engine_version": PHOTOCRAFT_VERSION,
            "storage_mode": cfg.storage_mode,
        }

    @app.get("/internal/registration")
    def internal_registration() -> dict[str, Any]:
        return build_etcd_registration(cfg, installation_id=cfg.installation_id)

    @app.get("/internal/models/status")
    def internal_models_status(verify_load: bool = False) -> dict[str, Any]:
        return inspect_models_volume(cfg.models_root, verify_load=verify_load)

    @app.post("/mcp")
    async def mcp_endpoint(
        request: Request,
        authorization: str | None = Header(default=None),
        x_user_id: str | None = Header(default=None),
        x_organization_id: str | None = Header(default=None),
    ) -> JSONResponse:
        if not authorization or not authorization.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"error": {"code": "UNAUTHORIZED", "message": "Missing Bearer token"}})
        token = authorization.removeprefix("Bearer ").strip()
        if not token or (effective_valid_tokens is not None and token not in effective_valid_tokens):
            return JSONResponse(status_code=401, content={"error": {"code": "UNAUTHORIZED", "message": "Invalid Bearer token"}})
        if not x_user_id or not x_organization_id:
            return JSONResponse(
                status_code=401,
                content={"error": {"code": "MISSING_IDENTITY", "message": "X-User-Id and X-Organization-Id are required"}},
            )
        identity = IdentityContext(user_id=x_user_id, organization_id=x_organization_id, bearer_token=token)
        body = await request.json()
        req_id = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}

        try:
            if method == "tools/list":
                return JSONResponse(status_code=200, content={"jsonrpc": "2.0", "id": req_id, "result": {"tools": service.list_tools()}})
            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                arguments = params.get("arguments") or {}
                try:
                    res = service.call_tool(identity, tool_name, arguments)
                except PhotoCraftError as exc:
                    err_payload = exc.to_dict()
                    err_payload["http_status"] = exc.http_status
                    return JSONResponse(
                        status_code=200,
                        content={
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "isError": True,
                                "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                                "structuredContent": {"error": err_payload},
                                "error": err_payload,
                            },
                        },
                    )
                wrapped_res = {
                    **res,
                    "isError": False,
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    "structuredContent": res,
                }
                return JSONResponse(status_code=200, content={"jsonrpc": "2.0", "id": req_id, "result": wrapped_res})
            raise PhotoCraftError("METHOD_NOT_FOUND", f"Unsupported MCP method: {method}", 404)
        except PhotoCraftError as exc:
            return JSONResponse(status_code=exc.http_status, content={"jsonrpc": "2.0", "id": req_id, "error": exc.to_dict()})

    return app

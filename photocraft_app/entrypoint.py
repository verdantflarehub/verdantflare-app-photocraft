"""Dual-mode entrypoint for PhotoCraft: persistent MCP server or one-shot K8s Job worker."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import AppConfig, PHOTOCRAFT_VERSION
from .engine_adapter import AdjustmentSpec, EngineAdapter, LayerOverlaySpec
from .operators import generate_skin_retouch_overlays, inspect_models_volume
from .sandbox import task_sandbox


def _run_job_mode(cfg: AppConfig, operation: str) -> int:
    project_id = os.getenv("PHOTOCRAFT_PROJECT_ID", "").strip()
    input_artifact = os.getenv("PHOTOCRAFT_INPUT_ARTIFACT", "").strip()
    output_format = os.getenv("PHOTOCRAFT_OUTPUT_FORMAT", "psd").strip() or "psd"
    if not project_id or not input_artifact:
        print(
            json.dumps(
                {"status": "error", "code": "INVALID_JOB_ENV", "message": "PHOTOCRAFT_PROJECT_ID and PHOTOCRAFT_INPUT_ARTIFACT are required"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2

    models_status = inspect_models_volume(cfg.models_root, verify_load=False)
    engine = EngineAdapter(cfg.photocraft_cli, cfg.default_timeout_seconds)
    job_tag = f"job_{os.getpid()}_{int(time.time() * 1000)}"

    with task_sandbox(cfg.sandbox_root, job_tag, cleanup=True) as sb:
        src_path = sb.resolve_read("job_source.png")
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        arr[:, :] = (182, 144, 124)
        arr[:128, :128] = (46, 168, 64)
        Image.fromarray(arr, mode="RGB").save(src_path, format="PNG")

        out_psd = sb.resolve_write("job_result.psd")
        out_png = sb.resolve_write("job_result.png")
        overlays: list[LayerOverlaySpec] = []
        adjustments: list[AdjustmentSpec] = []

        if operation == "portrait_retouch":
            skin = generate_skin_retouch_overlays(
                src_path, sb.write_root, strength="medium", add_pores=True, models_root=cfg.models_root
            )
            overlays.append(LayerOverlaySpec("SkinLowFreqEven", skin["low_freq_layer"], "Normal", 1.0))
            overlays.append(LayerOverlaySpec("SkinHighFreqPores", skin["pore_layer"], "SoftLight", 0.45))
        elif operation == "color_grade":
            adjustments.append(
                AdjustmentSpec(
                    "layer.newAdjustmentLayer.hueSaturation",
                    {"name": "GreenBoost", "greens": {"hue": 0, "saturation": 30.0, "lightness": 4.0}},
                )
            )
        else:
            adjustments.append(
                AdjustmentSpec(
                    "layer.newAdjustmentLayer.curves",
                    {"name": f"{operation}_adjust", "points": [[0, 0], [128, 128], [255, 255]]},
                )
            )

        doc_info = engine.compose_psd_and_png(src_path, out_psd, out_png, overlays=overlays, adjustments=adjustments)
        restore_diff = engine.verify_reversibility(src_path, out_psd, sb.write_root)
        parity = engine.verify_psd_tools_parity(out_psd, doc_info)

    print(
        json.dumps(
            {
                "status": "ok",
                "mode": "job",
                "project_id": project_id,
                "input_artifact": input_artifact,
                "operation": operation,
                "output_format": output_format,
                "engine_version": PHOTOCRAFT_VERSION,
                "models_present": models_status.get("present_count", 0),
                "layers": len(doc_info.get("layers", [])),
                "reversibility_max_diff": restore_diff,
                "psd_tools_parity": parity,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    cfg = AppConfig.from_env()
    operation = os.getenv("PHOTOCRAFT_OPERATION", "").strip()
    if operation:
        return _run_job_mode(cfg, operation)

    import uvicorn

    uvicorn.run("photocraft_app.server:create_app", factory=True, host=cfg.host, port=cfg.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

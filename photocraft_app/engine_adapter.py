"""Engine Adapter isolating PhotoCraft v0.24.1 headless CLI and psd-tools cross-validation."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import PHOTOCRAFT_VERSION
from .models import PhotoCraftError


@dataclass(frozen=True)
class LayerOverlaySpec:
    name: str
    image_path: Path
    blend: str = "Normal"
    opacity: float = 1.0
    clipped: bool = False
    visible: bool = True


@dataclass(frozen=True)
class AdjustmentSpec:
    command: str
    params: dict[str, Any]


class EngineAdapter:
    """Internal adapter wrapping photocraft-cli --no-gpu; command_batch is never exposed publicly."""

    def __init__(self, cli_path: str = "photocraft-cli", timeout_seconds: int = 120):
        self.cli_path = cli_path
        self.timeout_seconds = timeout_seconds

    def version(self) -> str:
        proc = self._exec([self.cli_path, "--version"])
        return proc.stdout.strip() or f"photocraft-cli {PHOTOCRAFT_VERSION}"

    def inspect_document(self, doc_path: Path) -> dict[str, Any]:
        proc = self._exec([self.cli_path, "info", str(doc_path)])
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise PhotoCraftError("ENGINE_PARSE_ERROR", f"Invalid info JSON from engine: {exc}", 500) from exc
        layers = [
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "kind": item.get("kind"),
                "visible": bool(item.get("visible", True)),
            }
            for item in data.get("layers", [])
        ]
        return {
            "width": data.get("width"),
            "height": data.get("height"),
            "depth": data.get("depth"),
            "mode": data.get("mode"),
            "layers": layers,
        }

    def compose_psd_and_png(
        self,
        base_image: Path,
        out_psd: Path,
        out_png: Path,
        overlays: list[LayerOverlaySpec] | None = None,
        adjustments: list[AdjustmentSpec] | None = None,
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        # Materialize a lossless PNG copy when source bytes are JPEG-encoded (even with .png suffix)
        # so PhotoCraft CLI and Pillow decode bit-identical RGB base pixels (reversibility_max_diff == 0).
        engine_base = base_image
        with Image.open(base_image) as im:
            if im.format != "PNG":
                lossless_base = out_psd.parent / "_base_lossless.png"
                im.convert("RGB").save(lossless_base, format="PNG")
                engine_base = lossless_base

        args: list[str] = [self.cli_path, "run", "--no-gpu", str(engine_base)]
        for ov in overlays or []:
            args.extend(
                [
                    "--cmd",
                    "file.placeEmbedded",
                    "--params",
                    json.dumps({"path": str(ov.image_path), "fit": False, "smartObject": False}),
                    "--cmd",
                    "layer.setProps",
                    "--params",
                    json.dumps(
                        {
                            "name": ov.name,
                            "blend": ov.blend,
                            "opacity": float(max(0.0, min(1.0, ov.opacity))),
                            "clipped": bool(ov.clipped),
                            "visible": bool(ov.visible),
                        }
                    ),
                ]
            )
        for adj in adjustments or []:
            args.extend(["--cmd", adj.command, "--params", json.dumps(adj.params)])
        args.extend(["--out", str(out_psd)])
        self._exec(args, timeout_seconds=timeout_seconds)
        self.convert_to_png(out_psd, out_png, timeout_seconds=timeout_seconds)
        return self.inspect_document(out_psd)

    def convert_to_png(self, src_doc: Path, out_png: Path, timeout_seconds: int | None = None) -> None:
        self._exec([self.cli_path, "convert", "--no-gpu", str(src_doc), str(out_png)], timeout_seconds=timeout_seconds)

    def verify_reversibility(self, base_image: Path, psd_path: Path, scratch_dir: Path) -> int:
        """Hide all non-base layers, export, and verify bit-exact restoration against original."""
        info = self.inspect_document(psd_path)
        layers = info.get("layers", [])
        # Bottom-most pixel layer is the original base
        non_base_ids = [layer["id"] for layer in layers[:-1] if layer.get("id") is not None]
        if not non_base_ids:
            return 0
        hidden_psd = scratch_dir / "_verify_hidden.psd"
        hidden_png = scratch_dir / "_verify_hidden.png"
        self._exec(
            [
                self.cli_path,
                "run",
                "--no-gpu",
                str(psd_path),
                "--cmd",
                "layer.setProps",
                "--params",
                json.dumps({"layers": non_base_ids, "visible": False}),
                "--out",
                str(hidden_psd),
            ]
        )
        self.convert_to_png(hidden_psd, hidden_png)
        orig = np.asarray(Image.open(base_image).convert("RGB"), dtype=np.int16)
        rest = np.asarray(Image.open(hidden_png).convert("RGB"), dtype=np.int16)
        return int(np.abs(orig - rest).max())

    def verify_psd_tools_parity(self, psd_path: Path, engine_info: dict[str, Any]) -> dict[str, Any]:
        """Independent cross-read using psd-tools when available in runtime."""
        try:
            from psd_tools import PSDImage  # type: ignore
        except ImportError:
            return {"checked": False, "reason": "psd_tools_not_installed"}
        psd = PSDImage.open(psd_path)
        parsed = [{"name": layer.name, "visible": bool(layer.is_visible())} for layer in reversed(list(psd))]
        expected = [{"name": l["name"], "visible": bool(l["visible"])} for l in engine_info.get("layers", [])]
        return {
            "checked": True,
            "matched": parsed == expected,
            "psd_tools_layers": parsed,
            "engine_layers": expected,
        }

    def _exec(self, cmd: list[str], timeout_seconds: int | None = None) -> subprocess.CompletedProcess[str]:
        eff_timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise PhotoCraftError("ENGINE_TIMEOUT", f"PhotoCraft timed out after {eff_timeout}s", 504) from exc
        except FileNotFoundError as exc:
            raise PhotoCraftError("ENGINE_UNAVAILABLE", f"PhotoCraft binary not found: {self.cli_path}", 503) from exc
        if proc.returncode != 0:
            raise PhotoCraftError(
                "ENGINE_EXECUTION_FAILED",
                f"PhotoCraft exited with code {proc.returncode}",
                500,
                {"stderr": proc.stderr[:500]},
            )
        return proc

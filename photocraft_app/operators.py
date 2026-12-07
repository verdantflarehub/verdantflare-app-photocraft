"""Pure-CPU commercial-safe auxiliary operators and objective metric evaluators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

APPROVED_CPU_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "depth_anything_v2_vits",
        "filename": "depth_anything_v2_vits_fp16.onnx",
        "license": "Apache-2.0",
        "role": "depth_estimation",
    },
    {
        "id": "birefnet_portrait",
        "filename": "birefnet_portrait_fp16.onnx",
        "license": "MIT",
        "role": "portrait_matting",
    },
    {
        "id": "sam2_1_hiera_tiny_encoder",
        "filename": "sam2.1_hiera_tiny_encoder_fp16.onnx",
        "license": "Apache-2.0",
        "role": "local_segmentation_encoder",
    },
    {
        "id": "mediapipe_selfie_multiclass",
        "filename": "selfie_multiclass_256x256.tflite",
        "license": "Apache-2.0",
        "role": "face_skin_hair_parsing",
    },
    {
        "id": "mediapipe_face_landmarker",
        "filename": "face_landmarker.task",
        "license": "Apache-2.0",
        "role": "face_478_landmarks",
    },
    {
        "id": "mediapipe_pose_landmarker",
        "filename": "pose_landmarker_lite.task",
        "license": "Apache-2.0",
        "role": "pose_33_landmarks",
    },
    {
        "id": "mediapipe_hand_landmarker",
        "filename": "hand_landmarker.task",
        "license": "Apache-2.0",
        "role": "hand_21_landmarks",
    },
)


def inspect_models_volume(models_root: Path, verify_load: bool = False) -> dict[str, Any]:
    """Inspect /models volume for the 7 approved pure-CPU commercial-safe weights and optional ONNX CPU load."""
    import time

    manifest_path = models_root / "models-manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {"error": "invalid_manifest_json"}

    entries: list[dict[str, Any]] = []
    present_count = 0
    total_bytes = 0
    onnx_verified = 0
    ort = None
    if verify_load:
        try:
            import onnxruntime as ort_mod  # type: ignore

            ort = ort_mod
        except Exception:
            ort = None

    for spec in APPROVED_CPU_MODELS:
        fpath = models_root / spec["filename"]
        exists = fpath.is_file()
        size_bytes = fpath.stat().st_size if exists else 0
        if exists:
            present_count += 1
            total_bytes += size_bytes
        item: dict[str, Any] = {
            "id": spec["id"],
            "filename": spec["filename"],
            "license": spec["license"],
            "role": spec["role"],
            "present": exists,
            "bytes": size_bytes,
        }
        if verify_load and exists and spec["filename"].endswith(".onnx"):
            if ort is None:
                item["cpu_load"] = {"ok": False, "error": "onnxruntime_not_installed"}
            else:
                t0 = time.perf_counter()
                try:
                    sess = ort.InferenceSession(str(fpath), providers=["CPUExecutionProvider"])
                    item["cpu_load"] = {
                        "ok": True,
                        "provider": sess.get_providers(),
                        "load_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
                        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
                    }
                    onnx_verified += 1
                except Exception as exc:
                    item["cpu_load"] = {"ok": False, "error": str(exc)[:300]}
        entries.append(item)

    extra_bytes = 0
    for ef in manifest.get("extra_files", []) if isinstance(manifest, dict) else []:
        ep = models_root / str(ef.get("filename", ""))
        if ep.is_file():
            extra_bytes += ep.stat().st_size

    return {
        "models_root": str(models_root),
        "manifest_present": manifest_path.is_file(),
        "manifest_version": manifest.get("version") if isinstance(manifest, dict) else None,
        "present_count": present_count,
        "required_count": len(APPROVED_CPU_MODELS),
        "total_bytes": total_bytes + extra_bytes,
        "total_mib": round((total_bytes + extra_bytes) / (1024 * 1024), 2),
        "all_present": present_count == len(APPROVED_CPU_MODELS),
        "onnx_cpu_verified_count": onnx_verified if verify_load else None,
        "models": entries,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_skin_mask_cpu(rgb: np.ndarray) -> np.ndarray:
    """Deterministic CPU skin probability mask (0..255 uint8) used when MediaPipe bundle is absent."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    lower = np.array([60, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (9, 9), 2.5)
    return mask


def generate_skin_retouch_overlays(
    src_path: Path,
    out_dir: Path,
    strength: str = "medium",
    add_pores: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate non-destructive low-frequency skin-evening layer and high-frequency real pore layer."""
    rgb = np.asarray(Image.open(src_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    skin_mask = build_skin_mask_cpu(rgb)
    alpha = (skin_mask.astype(np.float32) / 255.0)[..., None]

    # Frequency separation: low-frequency smoothing inside skin mask
    sigma = 6.0 if strength == "light" else 10.0
    blend_w = 0.35 if strength == "light" else 0.65
    low_smooth = cv2.bilateralFilter(rgb, d=0, sigmaColor=28 if strength == "light" else 42, sigmaSpace=sigma)

    low_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    low_rgba[..., :3] = low_smooth
    low_rgba[..., 3] = np.clip(skin_mask.astype(np.float32) * blend_w, 0, 255).astype(np.uint8)
    low_path = out_dir / "skin_low_freq_even.png"
    Image.fromarray(low_rgba, mode="RGBA").save(low_path)

    # High-frequency micro-pore texture layer (neutral 128 + fine deterministic grain inside skin)
    rng = np.random.default_rng(seed)
    pore_amp = 4.5 if strength == "light" else 7.5
    noise = rng.normal(0.0, pore_amp, size=(h, w)).astype(np.float32)
    # Band-pass to mimic fine skin pores rather than salt-and-pepper noise
    pore_tex = cv2.GaussianBlur(noise, (3, 3), 0.7) - cv2.GaussianBlur(noise, (9, 9), 2.2)
    pore_gray = np.clip(128.0 + pore_tex * 3.0, 0, 255).astype(np.uint8)
    pore_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    pore_rgba[..., 0] = pore_gray
    pore_rgba[..., 1] = pore_gray
    pore_rgba[..., 2] = pore_gray
    pore_rgba[..., 3] = (skin_mask if add_pores else np.zeros_like(skin_mask))
    pore_path = out_dir / "skin_high_freq_pores.png"
    Image.fromarray(pore_rgba, mode="RGBA").save(pore_path)

    mask_path = out_dir / "skin_mask.png"
    Image.fromarray(skin_mask, mode="L").save(mask_path)

    return {
        "low_freq_layer": low_path,
        "pore_layer": pore_path,
        "skin_mask_path": mask_path,
        "skin_coverage_pct": round(float((skin_mask > 127).mean() * 100.0), 2),
        "strength": strength,
    }


def apply_local_mesh_warp(
    src_path: Path,
    out_dir: Path,
    control_points: list[dict[str, float]],
    radius_px: float = 80.0,
) -> dict[str, Any]:
    """Deterministic bounded local displacement warp for facial/body refinement with zero background bleed."""
    rgb = np.asarray(Image.open(src_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx_total = np.zeros((h, w), dtype=np.float32)
    dy_total = np.zeros((h, w), dtype=np.float32)

    for pt in control_points:
        cx, cy = float(pt["x"]), float(pt["y"])
        vx, vy = float(pt["dx"]), float(pt["dy"])
        r = float(pt.get("radius", radius_px))
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        inside = dist2 < (r * r)
        weight = np.zeros((h, w), dtype=np.float32)
        weight[inside] = ((1.0 - dist2[inside] / (r * r)) ** 2)
        dx_total += weight * vx
        dy_total += weight * vy

    map_x = np.clip(xx - dx_total, 0, w - 1)
    map_y = np.clip(yy - dy_total, 0, h - 1)
    warped = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    disp_mag = np.sqrt(dx_total ** 2 + dy_total ** 2)
    active_alpha = np.clip((disp_mag > 0.05).astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    active_alpha = cv2.GaussianBlur(active_alpha, (7, 7), 1.5)
    rgba = np.dstack([warped, active_alpha])
    out_path = out_dir / "liquify_warp_layer.png"
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    return {
        "warp_layer": out_path,
        "max_displacement_px": round(float(disp_mag.max()), 3),
        "affected_pixels": int((disp_mag > 0.05).sum()),
    }


def composite_roi_patch_layer(
    src_path: Path,
    patch_path: Path,
    roi_box: tuple[int, int, int, int],
    feather_px: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Place a high-res ROI patch onto a full-canvas RGBA layer with soft feathering and zero outside bleed."""
    base = Image.open(src_path).convert("RGB")
    bw, bh = base.size
    x1, y1, x2, y2 = roi_box
    if x1 < 0 or y1 < 0 or x2 > bw or y2 > bh or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid ROI box {roi_box} for image {bw}x{bh}")

    rw, rh = x2 - x1, y2 - y1
    patch_resized = np.asarray(Image.open(patch_path).convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS))
    mask = np.ones((rh, rw), dtype=np.float32)
    f = max(1, min(feather_px, rw // 4, rh // 4))
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    mask[:f, :] *= ramp[:, None]
    mask[-f:, :] *= ramp[::-1, None]
    mask[:, :f] *= ramp[None, :]
    mask[:, -f:] *= ramp[None, ::-1]

    canvas = np.zeros((bh, bw, 4), dtype=np.uint8)
    canvas[y1:y2, x1:x2, :3] = patch_resized
    canvas[y1:y2, x1:x2, 3] = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    out_path = out_dir / "roi_patch_layer.png"
    Image.fromarray(canvas, mode="RGBA").save(out_path)
    return {
        "patch_layer": out_path,
        "roi_box": list(roi_box),
        "feather_px": f,
    }


def compute_outside_diff(orig_path: Path, edited_path: Path, roi_box: tuple[int, int, int, int]) -> int:
    orig = np.asarray(Image.open(orig_path).convert("RGB"), dtype=np.int16)
    edit = np.asarray(Image.open(edited_path).convert("RGB"), dtype=np.int16)
    diff = np.abs(orig - edit)
    x1, y1, x2, y2 = roi_box
    diff[y1:y2, x1:x2, :] = 0
    return int(diff.max())


def make_ab_comparison(orig_path: Path, edited_path: Path, out_path: Path, crop_box: tuple[int, int, int, int] | None = None) -> Path:
    im1 = Image.open(orig_path).convert("RGB")
    im2 = Image.open(edited_path).convert("RGB")
    if crop_box is not None:
        im1 = im1.crop(crop_box)
        im2 = im2.crop(crop_box)
    w, h = im1.size
    board = Image.new("RGB", (w * 2 + 8, h), (20, 20, 20))
    board.paste(im1, (0, 0))
    board.paste(im2, (w + 8, 0))
    board.save(out_path, format="PNG")
    return out_path


def _generate_procedural_scar_rgba(width: int = 512, height: int = 256, seed: int = 42) -> Image.Image:
    """Deterministic fallback linear scar/cut RGBA asset when managed CC0 SFX PNG is absent."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    cy = height // 2
    pts = []
    for i in range(9):
        px = int(width * (0.12 + 0.76 * i / 8.0))
        py = int(cy + rng.integers(-6, 7))
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(canvas, pts[i], pts[i + 1], (95, 22, 26, 210), thickness=6, lineType=cv2.LINE_AA)
        cv2.line(canvas, pts[i], pts[i + 1], (155, 38, 42, 240), thickness=2, lineType=cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
    return Image.fromarray(canvas, mode="RGBA")


def apply_sfx_makeup_overlay(
    src_path: Path,
    out_dir: Path,
    assets_root: Path,
    asset_name: str = "scar-linear-baseline-512x256.png",
    anchor_region: str = "cheek",
    normalized_center: list[float] | None = None,
    normalized_length: float = 0.22,
    angle_deg: float = -15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Place a deterministic landmark/region-anchored scar or cut SFX overlay onto a full-canvas RGBA layer."""
    base = Image.open(src_path).convert("RGB")
    bw, bh = base.size

    default_centers = {
        "cheek": (0.56, 0.48),
        "hand_back": (0.50, 0.65),
        "forehead": (0.50, 0.28),
    }
    if normalized_center and len(normalized_center) == 2:
        nx, ny = float(normalized_center[0]), float(normalized_center[1])
    else:
        nx, ny = default_centers.get(anchor_region, (0.52, 0.50))
    nx = max(0.05, min(0.95, nx))
    ny = max(0.05, min(0.95, ny))

    safe_name = Path(asset_name).name
    asset_path = assets_root / "sfx" / safe_name
    if asset_path.is_file():
        stamp = Image.open(asset_path).convert("RGBA")
        asset_source = str(asset_path.name)
    else:
        stamp = _generate_procedural_scar_rgba(seed=seed)
        asset_source = "procedural_fallback"

    target_w = max(16, int(min(bw, bh) * max(0.05, min(0.6, float(normalized_length)))))
    aspect = stamp.height / max(1, stamp.width)
    target_h = max(8, int(target_w * aspect))
    stamp = stamp.resize((target_w, target_h), Image.Resampling.LANCZOS)
    stamp = stamp.rotate(float(angle_deg), resample=Image.Resampling.BICUBIC, expand=True)

    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    px = int(nx * bw - stamp.width / 2)
    py = int(ny * bh - stamp.height / 2)
    canvas.alpha_composite(stamp, dest=(px, py))

    out_path = out_dir / "sfx_makeup_layer.png"
    canvas.save(out_path, format="PNG")
    return {
        "sfx_layer": out_path,
        "anchor_region": anchor_region,
        "asset_source": asset_source,
        "center_px": [int(nx * bw), int(ny * bh)],
        "stamp_size": [stamp.width, stamp.height],
    }


def _generate_procedural_haze_gray(width: int, height: int, seed: int = 42) -> np.ndarray:
    """Deterministic multi-octave cloud/haze density map (0..1 float32)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float32)
    for grid, weight in ((8, 0.50), (16, 0.30), (32, 0.20)):
        coarse = rng.random((grid, grid), dtype=np.float32)
        up = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        acc += up * weight
    acc = cv2.GaussianBlur(acc, (0, 0), max(3.0, min(width, height) * 0.02))
    lo, hi = float(acc.min()), float(acc.max())
    if hi > lo:
        acc = (acc - lo) / (hi - lo)
    return np.clip(acc, 0.0, 1.0)


def generate_atmosphere_overlays(
    src_path: Path,
    out_dir: Path,
    assets_root: Path,
    midground_opacity: float = 0.45,
    foreground_opacity: float = 0.22,
    tint_rgb: list[int] | tuple[int, int, int] = (210, 224, 240),
    seed: int = 42,
) -> dict[str, Any]:
    """Generate depth-aware midground haze (behind subject) and foreground edge mist RGBA layers."""
    rgb = np.asarray(Image.open(src_path).convert("RGB"), dtype=np.uint8)
    bh, bw, _ = rgb.shape

    smoke_path = assets_root / "smoke" / "midground-haze-1024.png"
    if smoke_path.is_file():
        smoke_img = Image.open(smoke_path).convert("L").resize((bw, bh), Image.Resampling.BILINEAR)
        density = np.asarray(smoke_img, dtype=np.float32) / 255.0
        smoke_source = smoke_path.name
    else:
        density = _generate_procedural_haze_gray(bw, bh, seed=seed)
        smoke_source = "procedural_fallback"

    # Approximate foreground subject mask (skin + central silhouette prior) so midground haze sits behind subject
    skin_m = build_skin_mask_cpu(rgb).astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    rx = ((xx - bw * 0.5) / max(1.0, bw * 0.28)) ** 2
    ry = ((yy - bh * 0.55) / max(1.0, bh * 0.42)) ** 2
    center_prior = np.clip(1.0 - (rx + ry), 0.0, 1.0)
    subject_mask = np.clip(np.maximum(skin_m, center_prior * 0.85), 0.0, 1.0)
    bg_mask = 1.0 - subject_mask

    r, g, b = (int(tint_rgb[0]), int(tint_rgb[1]), int(tint_rgb[2]))
    mid_alpha = np.clip(density * bg_mask * float(midground_opacity) * 255.0, 0, 255).astype(np.uint8)
    mid_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    mid_rgba[..., 0] = r
    mid_rgba[..., 1] = g
    mid_rgba[..., 2] = b
    mid_rgba[..., 3] = mid_alpha
    mid_path = out_dir / "atmosphere_midground_haze.png"
    Image.fromarray(mid_rgba, mode="RGBA").save(mid_path, format="PNG")

    # Foreground edge mist strongest near lower/outer frame edges
    edge_grad = np.clip((yy / max(1.0, bh)) * 0.7 + (1.0 - center_prior) * 0.3, 0.0, 1.0)
    fg_alpha = np.clip(density * edge_grad * float(foreground_opacity) * 255.0, 0, 255).astype(np.uint8)
    fg_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    fg_rgba[..., 0] = r
    fg_rgba[..., 1] = g
    fg_rgba[..., 2] = b
    fg_rgba[..., 3] = fg_alpha
    fg_path = out_dir / "atmosphere_foreground_mist.png"
    Image.fromarray(fg_rgba, mode="RGBA").save(fg_path, format="PNG")

    return {
        "midground_layer": mid_path,
        "foreground_layer": fg_path,
        "smoke_source": smoke_source,
        "midground_opacity": float(midground_opacity),
        "foreground_opacity": float(foreground_opacity),
        "tint_rgb": [r, g, b],
    }

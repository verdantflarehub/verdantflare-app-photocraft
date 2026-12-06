"""Pure-CPU commercial-safe auxiliary operators and objective metric evaluators."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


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

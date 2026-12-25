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
        manifest_entry = next(
            (m for m in (manifest.get("models", []) if isinstance(manifest, dict) else []) if m.get("filename") == spec["filename"]),
            {},
        )
        item: dict[str, Any] = {
            "id": spec["id"],
            "filename": spec["filename"],
            "license": spec["license"],
            "role": spec["role"],
            "version": manifest_entry.get("version") or manifest.get("version") or "pinned-cpu-v1",
            "sha256": manifest_entry.get("sha256"),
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
        elif verify_load and exists and spec["filename"].endswith((".task", ".tflite")):
            t0 = time.perf_counter()
            try:
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore

                base_opts = mp_python.BaseOptions(model_asset_path=str(fpath))
                if spec["filename"].endswith(".tflite"):
                    inst = mp_vision.ImageSegmenter.create_from_options(
                        mp_vision.ImageSegmenterOptions(base_options=base_opts, running_mode=mp_vision.RunningMode.IMAGE)
                    )
                    inst.close()
                elif "face" in spec["filename"]:
                    inst = mp_vision.FaceLandmarker.create_from_options(
                        mp_vision.FaceLandmarkerOptions(base_options=base_opts, running_mode=mp_vision.RunningMode.IMAGE)
                    )
                    inst.close()
                elif "pose" in spec["filename"]:
                    inst = mp_vision.PoseLandmarker.create_from_options(
                        mp_vision.PoseLandmarkerOptions(base_options=base_opts, running_mode=mp_vision.RunningMode.IMAGE)
                    )
                    inst.close()
                elif "hand" in spec["filename"]:
                    inst = mp_vision.HandLandmarker.create_from_options(
                        mp_vision.HandLandmarkerOptions(base_options=base_opts, running_mode=mp_vision.RunningMode.IMAGE)
                    )
                    inst.close()
                item["cpu_load"] = {
                    "ok": True,
                    "provider": ["MediaPipeXNNPACKCPU"],
                    "load_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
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


_MODEL_CACHE: dict[str, Any] = {}


def _detect_face_landmarks(rgb: np.ndarray, models_root: Path | None) -> list[tuple[float, float]] | None:
    """Detect 478 MediaPipe Face Landmarker points in pixel coords, with upper-body crop fallback."""
    if models_root is None:
        return None
    task_path = models_root / "face_landmarker.task"
    if not task_path.is_file():
        return None
    try:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore

        key = f"face:{task_path}"
        detector = _MODEL_CACHE.get(key)
        if detector is None:
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.10,
                min_face_presence_confidence=0.10,
            )
            detector = mp_vision.FaceLandmarker.create_from_options(opts)
            _MODEL_CACHE[key] = detector
        h, w, _ = rgb.shape
        crops = [
            (0, 0, w, h),
            (0, 0, w, max(64, int(h * 0.50))),
            (int(w * 0.20), 0, int(w * 0.80), max(64, int(h * 0.35))),
        ]
        for x1, y1, x2, y2 in crops:
            sub = np.ascontiguousarray(rgb[y1:y2, x1:x2])
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
            if res.face_landmarks:
                cw, ch = x2 - x1, y2 - y1
                return [(x1 + lm.x * cw, y1 + lm.y * ch) for lm in res.face_landmarks[0]]
        return None
    except Exception:
        return None


def _detect_hand_landmarks(rgb: np.ndarray, models_root: Path | None) -> list[tuple[float, float]] | None:
    """Detect 21 MediaPipe Hand Landmarker points in pixel coords with multi-scale tiled + pose-guided fallback."""
    if models_root is None:
        return None
    task_path = models_root / "hand_landmarker.task"
    if not task_path.is_file():
        return None
    try:
        import math
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore

        key = f"hand:{task_path}"
        detector = _MODEL_CACHE.get(key)
        if detector is None:
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=4,
                min_hand_detection_confidence=0.05,
                min_hand_presence_confidence=0.05,
            )
            detector = mp_vision.HandLandmarker.create_from_options(opts)
            _MODEL_CACHE[key] = detector

        h, w, _ = rgb.shape
        candidates: list[tuple[float, list[tuple[float, float]]]] = []

        def _collect(res: Any, x1: int, y1: int, x2: int, y2: int) -> None:
            if not res.hand_landmarks:
                return
            cw, ch = x2 - x1, y2 - y1
            for hlm in res.hand_landmarks:
                pts = [(x1 + lm.x * cw, y1 + lm.y * ch) for lm in hlm]
                hw = math.hypot(pts[5][0] - pts[17][0], pts[5][1] - pts[17][1])
                ay = math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1])
                if hw >= 8.0 and ay >= 8.0:
                    candidates.append((hw, pts))

        # 1. Full frame
        _collect(detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))), 0, 0, w, h)
        if candidates:
            candidates.sort(key=lambda c: c[0], reverse=True)
            return candidates[0][1]

        # 2. Pose-guided wrist crops (upscaled to 384x384)
        pose_path = models_root / "pose_landmarker_lite.task"
        if pose_path.is_file():
            pkey = f"pose:{pose_path}"
            pdet = _MODEL_CACHE.get(pkey)
            if pdet is None:
                popts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=3,
                    min_pose_detection_confidence=0.10,
                    min_pose_presence_confidence=0.10,
                )
                pdet = mp_vision.PoseLandmarker.create_from_options(popts)
                _MODEL_CACHE[pkey] = pdet
            pres = pdet.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            for plm in pres.pose_landmarks or []:
                for wid, iid, pid in ((15, 19, 17), (16, 20, 18)):
                    cx = (plm[wid].x + plm[iid].x + plm[pid].x) * w / 3.0
                    cy = (plm[wid].y + plm[iid].y + plm[pid].y) * h / 3.0
                    for box in (180, 260):
                        x1, y1 = max(0, int(cx - box / 2)), max(0, int(cy - box / 2))
                        x2, y2 = min(w, int(cx + box / 2)), min(h, int(cy + box / 2))
                        if x2 - x1 < 40 or y2 - y1 < 40:
                            continue
                        crop = cv2.resize(rgb[y1:y2, x1:x2], (384, 384), interpolation=cv2.INTER_CUBIC)
                        _collect(detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))), x1, y1, x2, y2)

        # 3. Deterministic overlapping 320x320 tiled scan (stride 160, upscaled to 384x384)
        if not candidates and w >= 320 and h >= 320:
            for y1 in range(0, max(1, h - 160), 160):
                for x1 in range(0, max(1, w - 160), 160):
                    x2, y2 = min(w, x1 + 320), min(h, y1 + 320)
                    crop = cv2.resize(rgb[y1:y2, x1:x2], (384, 384), interpolation=cv2.INTER_CUBIC)
                    _collect(detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))), x1, y1, x2, y2)

        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0], reverse=True)
        return candidates[0][1]
    except Exception:
        return None


def _run_selfie_multiclass_matting(rgb: np.ndarray, models_root: Path | None) -> np.ndarray | None:
    """Run local CPU MediaPipe selfie_multiclass_256x256.tflite (<60 MiB RAM, <100ms) -> foreground person alpha [0..1]."""
    if models_root is None:
        return None
    tflite_path = models_root / "selfie_multiclass_256x256.tflite"
    if not tflite_path.is_file():
        return None
    try:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore

        key = f"selfie_seg:{tflite_path}"
        segmenter = _MODEL_CACHE.get(key)
        if segmenter is None:
            opts = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(tflite_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_confidence_masks=True,
            )
            segmenter = mp_vision.ImageSegmenter.create_from_options(opts)
            _MODEL_CACHE[key] = segmenter
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = segmenter.segment(mp_img)
        if not res.confidence_masks:
            return None
        # Class 0 is background; foreground person probability = 1.0 - background_confidence
        bg_conf = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
        fg_prob = np.clip(1.0 - bg_conf, 0.0, 1.0)
        h, w, _ = rgb.shape
        if fg_prob.shape[:2] != (h, w):
            fg_prob = cv2.resize(fg_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(fg_prob, 0.0, 1.0)
    except Exception:
        return None


def _exclude_facial_features(skin_mask: np.ndarray, landmarks: list[tuple[float, float]]) -> np.ndarray:
    """Zero out eyes, eyebrows, lips, and nostrils from skin mask to protect sharpness & identity."""
    mask = skin_mask.copy()
    groups = [
        # Left eye, Right eye
        [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
        # Left eyebrow, Right eyebrow
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
        # Outer lips
        [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
    ]
    ex = np.zeros_like(mask)
    for idxs in groups:
        pts = np.array([[int(round(landmarks[i][0])), int(round(landmarks[i][1]))] for i in idxs if i < len(landmarks)], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(ex, [pts], 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ex = cv2.dilate(ex, k, iterations=1)
    mask[ex > 0] = 0
    return mask


def generate_skin_retouch_overlays(
    src_path: Path,
    out_dir: Path,
    strength: str = "medium",
    add_pores: bool = True,
    seed: int = 42,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Generate non-destructive skin mask, CIE Lab low-freq skin-evening layer, and high-freq pore layer."""
    rgb = np.asarray(Image.open(src_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    skin_mask = build_skin_mask_cpu(rgb)
    landmarks = _detect_face_landmarks(rgb, models_root)
    if landmarks:
        skin_mask = _exclude_facial_features(skin_mask, landmarks)

    # True frequency separation: preserve 100% L* micro-detail while evening out blotchy a*/b* chroma
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    skin_bool = skin_mask > 127
    a_mean = float(a_ch[skin_bool].mean()) if skin_bool.any() else 128.0
    b_mean = float(b_ch[skin_bool].mean()) if skin_bool.any() else 128.0
    a_target = 0.5 * cv2.GaussianBlur(a_ch, (0, 0), 24.0) + 0.5 * a_mean
    b_target = 0.5 * cv2.GaussianBlur(b_ch, (0, 0), 24.0) + 0.5 * b_mean
    chroma_w = 0.18 if strength == "light" else 0.42

    lab_even = np.stack(
        [
            l_ch,
            a_ch * (1.0 - chroma_w) + a_target * chroma_w,
            b_ch * (1.0 - chroma_w) + b_target * chroma_w,
        ],
        axis=-1,
    )
    rgb_even = cv2.cvtColor(np.clip(lab_even, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    low_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    low_rgba[..., :3] = rgb_even
    low_rgba[..., 3] = skin_mask
    low_path = out_dir / "skin_low_freq_even.png"
    Image.fromarray(low_rgba, mode="RGBA").save(low_path)

    # High-frequency micro-pore texture layer (neutral 128 + fine deterministic band-pass grain strictly inside skin)
    rng = np.random.default_rng(seed)
    pore_amp = 6.5 if strength == "light" else 10.5
    noise = rng.normal(0.0, pore_amp, size=(h, w)).astype(np.float32)
    pore_tex = cv2.GaussianBlur(noise, (3, 3), 0.7) - cv2.GaussianBlur(noise, (9, 9), 2.2)
    pore_gray = np.clip(128.0 + pore_tex * 3.2, 0, 255).astype(np.uint8)
    pore_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    pore_rgba[..., 0] = pore_gray
    pore_rgba[..., 1] = pore_gray
    pore_rgba[..., 2] = pore_gray
    pore_rgba[..., 3] = (skin_mask if add_pores else np.zeros_like(skin_mask))
    pore_path = out_dir / "skin_high_freq_pores.png"
    Image.fromarray(pore_rgba, mode="RGBA").save(pore_path)

    mask_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_rgba[..., 0] = skin_mask
    mask_rgba[..., 1] = skin_mask
    mask_rgba[..., 2] = skin_mask
    mask_rgba[..., 3] = 255
    mask_path = out_dir / "skin_mask.png"
    Image.fromarray(mask_rgba, mode="RGBA").save(mask_path)

    return {
        "low_freq_layer": low_path,
        "pore_layer": pore_path,
        "skin_mask_path": mask_path,
        "skin_coverage_pct": round(float((skin_mask > 127).mean() * 100.0), 2),
        "strength": strength,
        "landmarks_detected": bool(landmarks),
    }


def generate_makeup_highlight_overlay(
    src_path: Path,
    out_dir: Path,
    models_root: Path | None = None,
    intensity: float = 0.40,
) -> dict[str, Any]:
    """Generate facial makeup highlights (nose bridge, cheekbones, cupid's bow, eye catchlights) clipped to face+neck."""
    rgb = np.asarray(Image.open(src_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    skin_mask = build_skin_mask_cpu(rgb)
    landmarks = _detect_face_landmarks(rgb, models_root)

    # Face + neck clipping mask
    clip_mask = skin_mask.copy()
    hl = np.zeros((h, w), dtype=np.float32)
    region_masks: dict[str, np.ndarray] = {}

    if landmarks and len(landmarks) >= 468:
        # Include face oval in clip mask so eye catchlights & cupid's bow sit strictly inside face+neck
        oval_idx = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        oval_pts = np.array([[int(round(landmarks[i][0])), int(round(landmarks[i][1]))] for i in oval_idx], dtype=np.int32)
        cv2.fillPoly(clip_mask, [oval_pts], 255)
        fw = max(20.0, float(oval_pts[:, 0].max() - oval_pts[:, 0].min()))

        # Nose bridge (6 -> 197 -> 195 -> 5 -> 4)
        r_nose = np.zeros((h, w), dtype=np.float32)
        nose_pts = np.array([[int(round(landmarks[i][0])), int(round(landmarks[i][1]))] for i in (6, 197, 195, 5, 4)], dtype=np.int32)
        cv2.polylines(r_nose, [nose_pts], False, 0.85, thickness=max(3, int(fw * 0.035)), lineType=cv2.LINE_AA)
        region_masks["nose_bridge"] = r_nose

        # Cheekbones (left 117/118, right 346/347)
        r_cheek = np.zeros((h, w), dtype=np.float32)
        for idx in (117, 118, 346, 347):
            cx, cy = int(round(landmarks[idx][0])), int(round(landmarks[idx][1]))
            cv2.circle(r_cheek, (cx, cy), max(4, int(fw * 0.055)), 0.65, -1, lineType=cv2.LINE_AA)
        region_masks["cheekbones"] = r_cheek

        # Cupid's bow (0)
        r_cupid = np.zeros((h, w), dtype=np.float32)
        cx, cy = int(round(landmarks[0][0])), int(round(landmarks[0][1]))
        cv2.circle(r_cupid, (cx, cy), max(3, int(fw * 0.025)), 0.80, -1, lineType=cv2.LINE_AA)
        region_masks["cupids_bow"] = r_cupid

        # Eye catchlights (left midpoint 33/133, right 362/263)
        r_eye = np.zeros((h, w), dtype=np.float32)
        for a, b in ((33, 133), (362, 263)):
            ex = int(round((landmarks[a][0] + landmarks[b][0]) * 0.5))
            ey = int(round((landmarks[a][1] + landmarks[b][1]) * 0.5))
            cv2.circle(r_eye, (ex, ey), max(2, int(fw * 0.015)), 0.95, -1, lineType=cv2.LINE_AA)
        region_masks["eye_catchlights"] = r_eye

        for rm in region_masks.values():
            hl = np.maximum(hl, rm)
        hl = cv2.GaussianBlur(hl, (0, 0), max(2.0, fw * 0.025))
    else:
        ys, xs = np.where(clip_mask > 127)
        if len(xs) > 0:
            cx, cy = int(xs.mean()), int(ys.mean())
            cv2.circle(hl, (cx, cy), max(8, min(w, h) // 20), 0.7, -1)
            hl = cv2.GaussianBlur(hl, (0, 0), 8.0)

    # Strictly zero outside face+neck clip_mask
    hl[clip_mask == 0] = 0.0
    alpha = np.clip(hl * float(intensity) * 255.0, 0, 255).astype(np.uint8)
    region_nonzero = {
        k: int(((rm > 0) & (alpha > 0) & (clip_mask > 0)).sum()) for k, rm in region_masks.items()
    }
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 248
    rgba[..., 2] = 238
    rgba[..., 3] = alpha
    out_path = out_dir / "makeup_highlight_layer.png"
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
    return {
        "highlight_layer": out_path,
        "nonzero_pixels": int((alpha > 0).sum()),
        "outside_face_neck_pixels": int(((alpha > 0) & (clip_mask == 0)).sum()),
        "region_nonzero_pixels": region_nonzero,
        "landmarks_detected": bool(landmarks),
    }


def generate_film_grain_overlay(
    src_path: Path,
    out_dir: Path,
    grain_amount: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic non-destructive neutral-gray film grain overlay for SoftLight blending."""
    with Image.open(src_path) as im:
        bw, bh = im.size
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 14.0, size=(bh, bw)).astype(np.float32)
    grain = cv2.GaussianBlur(noise, (3, 3), 0.65)
    gray = np.clip(128.0 + grain, 0, 255).astype(np.uint8)
    alpha_val = int(round(max(0.0, min(1.0, float(grain_amount))) * 255.0))
    rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    rgba[..., 0] = gray
    rgba[..., 1] = gray
    rgba[..., 2] = gray
    rgba[..., 3] = alpha_val
    out_path = out_dir / "film_grain_layer.png"
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
    return {
        "grain_layer": out_path,
        "grain_amount": float(grain_amount),
        "seed": int(seed),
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
    *, mask_path: Path | None = None,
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
    if mask_path is not None:
        with Image.open(mask_path) as matte:
            mask *= np.asarray(matte.convert("L"), dtype=np.float32) / 255.0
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
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Place a deterministic landmark-anchored scar or cut SFX overlay onto a full-canvas RGBA layer."""
    base = Image.open(src_path).convert("RGB")
    rgb = np.asarray(base, dtype=np.uint8)
    bw, bh = base.size

    safe_name = Path(asset_name).name
    asset_path = assets_root / "sfx" / safe_name
    if asset_path.is_file():
        stamp = Image.open(asset_path).convert("RGBA")
        asset_source = str(asset_path.name)
        asset_sha256 = sha256_file(asset_path)
    else:
        stamp = _generate_procedural_scar_rgba(seed=seed)
        asset_source = "procedural_fallback"
        asset_sha256 = None

    anchor_method = "image_fallback"
    scale_px = float(min(bw, bh))
    rot_deg = float(angle_deg)
    cx_f, cy_f = bw * 0.52, bh * 0.50
    basis_origin: np.ndarray | None = None
    basis_ex: np.ndarray | None = None
    basis_ey: np.ndarray | None = None
    landmark_anchors: dict[str, Any] = {}

    if anchor_region in ("cheek", "face"):
        flm = _detect_face_landmarks(rgb, models_root)
        if flm and len(flm) >= 380:
            # Left eye center (33, 133) and Right eye center (362, 263) -> IPD local basis
            le = np.array([(flm[33][0] + flm[133][0]) * 0.5, (flm[33][1] + flm[133][1]) * 0.5], dtype=np.float64)
            re = np.array([(flm[362][0] + flm[263][0]) * 0.5, (flm[362][1] + flm[263][1]) * 0.5], dtype=np.float64)
            vec = re - le
            ipd = float(np.linalg.norm(vec))
            if ipd > 10.0:
                ex = vec / ipd
                ey = np.array([-ex[1], ex[0]], dtype=np.float64)
                origin = (le + re) * 0.5
                u, v = (float(normalized_center[0]), float(normalized_center[1])) if (normalized_center and len(normalized_center) == 2) else (0.45, 0.75)
                pt = origin + u * ipd * ex + v * ipd * ey
                cx_f, cy_f = float(pt[0]), float(pt[1])
                scale_px = ipd
                rot_deg = float(angle_deg) - float(np.degrees(np.arctan2(ex[1], ex[0])))
                anchor_method = "mediapipe_face_ipd"
                basis_origin, basis_ex, basis_ey = origin, ex, ey
                landmark_anchors = {
                    "left_eye": [round(float(le[0]), 2), round(float(le[1]), 2)],
                    "right_eye": [round(float(re[0]), 2), round(float(re[1]), 2)],
                    "origin": [round(float(origin[0]), 2), round(float(origin[1]), 2)],
                    "ipd_px": round(ipd, 3),
                }

    elif anchor_region in ("hand", "hand_back"):
        hlm = _detect_hand_landmarks(rgb, models_root)
        if hlm and len(hlm) >= 21:
            p0 = np.array(hlm[0], dtype=np.float64)   # WRIST
            p5 = np.array(hlm[5], dtype=np.float64)   # INDEX_FINGER_MCP
            p9 = np.array(hlm[9], dtype=np.float64)   # MIDDLE_FINGER_MCP
            p17 = np.array(hlm[17], dtype=np.float64) # PINKY_MCP
            hand_w = float(np.linalg.norm(p5 - p17))
            axis_y = p9 - p0
            axis_y_len = float(np.linalg.norm(axis_y))
            if hand_w >= 8.0 and axis_y_len >= 8.0:
                ey = axis_y / axis_y_len
                ex = np.array([ey[1], -ey[0]], dtype=np.float64)
                origin = (p0 + p5 + p9 + p17) * 0.25
                u, v = (float(normalized_center[0]), float(normalized_center[1])) if (normalized_center and len(normalized_center) == 2) else (0.0, 0.0)
                pt = origin + u * hand_w * ex + v * hand_w * ey
                cx_f, cy_f = float(pt[0]), float(pt[1])
                scale_px = hand_w
                rot_deg = float(angle_deg) - float(np.degrees(np.arctan2(ex[1], ex[0])))
                anchor_method = "mediapipe_hand_width"
                basis_origin, basis_ex, basis_ey = origin, ex, ey
                landmark_anchors = {
                    "id_0_wrist": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
                    "id_5_index_mcp": [round(float(p5[0]), 2), round(float(p5[1]), 2)],
                    "id_9_middle_mcp": [round(float(p9[0]), 2), round(float(p9[1]), 2)],
                    "id_17_pinky_mcp": [round(float(p17[0]), 2), round(float(p17[1]), 2)],
                    "origin": [round(float(origin[0]), 2), round(float(origin[1]), 2)],
                    "hand_width_px": round(hand_w, 3),
                    "palm_axis_len_px": round(axis_y_len, 3),
                }

    if anchor_method == "image_fallback":
        default_centers = {"cheek": (0.56, 0.48), "hand": (0.50, 0.65), "hand_back": (0.50, 0.65), "forehead": (0.50, 0.28)}
        if normalized_center and len(normalized_center) == 2:
            nx, ny = float(normalized_center[0]), float(normalized_center[1])
        else:
            nx, ny = default_centers.get(anchor_region, (0.52, 0.50))
        nx = max(0.05, min(0.95, nx))
        ny = max(0.05, min(0.95, ny))
        cx_f, cy_f = nx * bw, ny * bh

    target_w = max(16, int(round(scale_px * max(0.05, min(1.5, float(normalized_length))))))
    aspect = stamp.height / max(1, stamp.width)
    target_h = max(8, int(round(target_w * aspect)))
    stamp = stamp.resize((target_w, target_h), Image.Resampling.LANCZOS)
    stamp = stamp.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)

    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    px = int(round(cx_f - stamp.width / 2))
    py = int(round(cy_f - stamp.height / 2))
    canvas.alpha_composite(stamp, dest=(px, py))

    out_path = out_dir / "sfx_makeup_layer.png"
    canvas.save(out_path, format="PNG")

    # Save independent scar mask layer (visible=False in PSD) and measure actual visible scar geometry
    canvas_arr = np.asarray(canvas, dtype=np.uint8)
    alpha_ch = canvas_arr[..., 3]
    mask_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    mask_rgba[..., 0] = alpha_ch
    mask_rgba[..., 1] = alpha_ch
    mask_rgba[..., 2] = alpha_ch
    mask_rgba[..., 3] = 255
    mask_path = out_dir / "sfx_makeup_mask.png"
    Image.fromarray(mask_rgba, mode="RGBA").save(mask_path, format="PNG")

    ys, xs = np.where(alpha_ch > 10)
    mask_nonzero_px = int(len(xs))
    mask_centroid_px: list[float] | None = None
    mask_centroid_local: list[float] | None = None
    mask_major_axis_px = 0.0
    mask_major_axis_norm = 0.0
    if mask_nonzero_px >= 4:
        wts = alpha_ch[ys, xs].astype(np.float64)
        mcx = float(np.sum(xs * wts) / np.sum(wts))
        mcy = float(np.sum(ys * wts) / np.sum(wts))
        mask_centroid_px = [round(mcx, 3), round(mcy, 3)]
        coords = np.stack([xs.astype(np.float64) - mcx, ys.astype(np.float64) - mcy], axis=1)
        cov = np.cov(coords, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, int(np.argmax(eigvals))]
        proj = coords @ major_vec
        mask_major_axis_px = float(proj.max() - proj.min())
        mask_major_axis_norm = float(mask_major_axis_px / max(1e-6, scale_px))
        if basis_origin is not None and basis_ex is not None and basis_ey is not None:
            delta = np.array([mcx, mcy], dtype=np.float64) - basis_origin
            mask_centroid_local = [
                round(float(np.dot(delta, basis_ex) / scale_px), 5),
                round(float(np.dot(delta, basis_ey) / scale_px), 5),
            ]

    return {
        "sfx_layer": out_path,
        "sfx_mask_path": mask_path,
        "anchor_region": anchor_region,
        "anchor_method": anchor_method,
        "scale_px": round(scale_px, 3),
        "asset_source": asset_source,
        "asset_sha256": asset_sha256,
        "seed": int(seed),
        "center_px": [int(round(cx_f)), int(round(cy_f))],
        "stamp_size": [stamp.width, stamp.height],
        "landmark_anchors": landmark_anchors,
        "mask_nonzero_pixels": mask_nonzero_px,
        "mask_centroid_px": mask_centroid_px,
        "mask_centroid_local": mask_centroid_local,
        "mask_major_axis_px": round(mask_major_axis_px, 3),
        "mask_major_axis_normalized": round(mask_major_axis_norm, 5),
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
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Generate depth-aware midground haze (behind subject), subject cutout, and foreground edge mist (zero over face)."""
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

    # Subject matting: prefer MediaPipe selfie_multiclass_256x256.tflite (<60 MiB RAM), fallback to skin + center prior
    seg = _run_selfie_multiclass_matting(rgb, models_root)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    rx = ((xx - bw * 0.5) / max(1.0, bw * 0.28)) ** 2
    ry = ((yy - bh * 0.55) / max(1.0, bh * 0.42)) ** 2
    center_prior = np.clip(1.0 - (rx + ry), 0.0, 1.0)
    if seg is not None:
        subject_mask = seg
        matting_method = "mediapipe_selfie_multiclass_cpu"
    else:
        skin_m = build_skin_mask_cpu(rgb).astype(np.float32) / 255.0
        subject_mask = np.clip(np.maximum(skin_m, center_prior * 0.85), 0.0, 1.0)
        matting_method = "skin_center_prior_fallback"
    bg_mask = 1.0 - subject_mask

    # Face bounding box for strict face-clearance (mean smoke effective opacity <= 0.05)
    flm = _detect_face_landmarks(rgb, models_root)
    if flm:
        xs = [p[0] for p in flm]
        ys = [p[1] for p in flm]
        fx1, fy1 = max(0, int(min(xs) - 16)), max(0, int(min(ys) - 16))
        fx2, fy2 = min(bw, int(max(xs) + 16)), min(bh, int(max(ys) + 16))
    else:
        fx1, fy1, fx2, fy2 = int(bw * 0.25), int(bh * 0.10), int(bw * 0.75), int(bh * 0.45)

    face_clear = np.ones((bh, bw), dtype=np.float32)
    face_clear[fy1:fy2, fx1:fx2] = 0.0
    face_clear = cv2.GaussianBlur(face_clear, (0, 0), 12.0)
    face_clear[fy1:fy2, fx1:fx2] = 0.0

    r, g, b = (int(tint_rgb[0]), int(tint_rgb[1]), int(tint_rgb[2]))
    mid_alpha_f = np.clip(density * bg_mask * float(midground_opacity), 0.0, 1.0)
    mid_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    mid_rgba[..., 0] = r
    mid_rgba[..., 1] = g
    mid_rgba[..., 2] = b
    mid_rgba[..., 3] = np.clip(mid_alpha_f * 255.0, 0, 255).astype(np.uint8)
    mid_path = out_dir / "atmosphere_midground_haze.png"
    Image.fromarray(mid_rgba, mode="RGBA").save(mid_path, format="PNG")

    # Independent subject cutout layer placed ABOVE midground haze and BELOW foreground mist
    subj_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    subj_rgba[..., :3] = rgb
    subj_rgba[..., 3] = np.clip(subject_mask * 255.0, 0, 255).astype(np.uint8)
    subj_path = out_dir / "atmosphere_subject_cutout.png"
    Image.fromarray(subj_rgba, mode="RGBA").save(subj_path, format="PNG")

    # Foreground edge mist strongest near lower/outer edges, strictly zeroed in face box
    edge_grad = np.clip((yy / max(1.0, bh)) * 0.7 + (1.0 - center_prior) * 0.3, 0.0, 1.0)
    fg_alpha_f = np.clip(density * edge_grad * face_clear * float(foreground_opacity), 0.0, 1.0)
    fg_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    fg_rgba[..., 0] = r
    fg_rgba[..., 1] = g
    fg_rgba[..., 2] = b
    fg_rgba[..., 3] = np.clip(fg_alpha_f * 255.0, 0, 255).astype(np.uint8)
    fg_path = out_dir / "atmosphere_foreground_mist.png"
    Image.fromarray(fg_rgba, mode="RGBA").save(fg_path, format="PNG")

    # Combined effective smoke opacity over face_box: foreground mist + midground haze attenuated by SubjectCutout
    combined_eff = fg_alpha_f + (1.0 - fg_alpha_f) * (1.0 - subject_mask) * mid_alpha_f
    if fy2 > fy1 and fx2 > fx1:
        face_fg_mean = float(fg_alpha_f[fy1:fy2, fx1:fx2].mean())
        face_mid_eff_mean = float(((1.0 - subject_mask) * mid_alpha_f)[fy1:fy2, fx1:fx2].mean())
        face_smoke_mean = float(combined_eff[fy1:fy2, fx1:fx2].mean())
    else:
        face_fg_mean = face_mid_eff_mean = face_smoke_mean = 0.0

    return {
        "midground_layer": mid_path,
        "subject_cutout_layer": subj_path,
        "foreground_layer": fg_path,
        "smoke_source": smoke_source,
        "matting_method": matting_method,
        "face_box": [fx1, fy1, fx2, fy2],
        "face_box_smoke_opacity_mean": round(face_smoke_mean, 5),
        "face_box_fg_opacity_mean": round(face_fg_mean, 5),
        "face_box_mid_effective_opacity_mean": round(face_mid_eff_mean, 5),
        "midground_nonzero_pixels": int((mid_rgba[..., 3] > 0).sum()),
        "subject_nonzero_pixels": int((subj_rgba[..., 3] > 0).sum()),
        "foreground_nonzero_pixels": int((fg_rgba[..., 3] > 0).sum()),
        "midground_opacity": float(midground_opacity),
        "foreground_opacity": float(foreground_opacity),
        "tint_rgb": [r, g, b],
    }

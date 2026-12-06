"""etcd runtime registration payload aligned with Studio validRegistrationForKey."""

from __future__ import annotations

import base64
import json
from typing import Any

from .config import AppConfig, PUBLIC_TOOLS


def build_tool_schemas() -> list[dict[str, Any]]:
    base_source_props = {
        "project_id": {"type": "string"},
        "source_revision_id": {"type": "string"},
        "source_file_id": {"type": "string"},
        "source_artifact_id": {"type": "string"},
    }
    return [
        {
            "name": "photocraft.document.inspect",
            "description": "Synchronously inspect a layered PSD/PSB document revision in a Project.",
            "inputSchema": {
                "type": "object",
                "properties": base_source_props,
                "required": ["project_id", "source_revision_id"],
            },
        },
        {
            "name": "photocraft.operation.get",
            "description": "Synchronously query an async PhotoCraft operation (5-state enum + queue metadata).",
            "inputSchema": {
                "type": "object",
                "properties": {"operation_id": {"type": "string"}},
                "required": ["operation_id"],
            },
        },
        {
            "name": "photocraft.portrait_retouch",
            "description": "Non-destructive skin evening + real pores, bounded facial/body warp, and makeup highlights.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "strength": {"type": "string", "enum": ["light", "medium"]},
                    "add_pores": {"type": "boolean"},
                    "control_points": {"type": "array"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key"],
            },
        },
        {
            "name": "photocraft.color_grade",
            "description": "Non-destructive selective color boost (e.g. greener greens with skin protection), .cube LUT, and shot matching.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "greens_saturation": {"type": "number"},
                    "greens_lightness": {"type": "number"},
                    "lut_preset": {"type": "string"},
                    "lut_file": {"type": "string"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key"],
            },
        },
        {
            "name": "photocraft.apply_sfx_makeup",
            "description": "Apply deterministic landmark-anchored scar/cut/blood SFX makeup layers offline.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "asset_name": {"type": "string"},
                    "anchor_region": {"type": "string", "enum": ["cheek", "hand_back", "forehead"]},
                    "normalized_center": {"type": "array"},
                    "normalized_length": {"type": "number"},
                    "blend": {"type": "string"},
                    "opacity": {"type": "number"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key"],
            },
        },
        {
            "name": "photocraft.add_atmosphere",
            "description": "Depth-aware foreground/midground smoke or volumetric haze compositing with zero geometric drift.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "midground_opacity": {"type": "number"},
                    "foreground_opacity": {"type": "number"},
                    "tint_rgb": {"type": "array"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key"],
            },
        },
        {
            "name": "photocraft.composite_patch",
            "description": "Seamless feathered ROI patch compositing with strict outside_diff == 0.0 verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "patch_file_id": {"type": "string"},
                    "patch_artifact_id": {"type": "string"},
                    "roi_box": {"type": "array"},
                    "feather_px": {"type": "integer"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key", "roi_box"],
            },
        },
        {
            "name": "photocraft.export_review",
            "description": "Export flattened PNG and 100% pixel A/B comparison crop from an existing PSD revision.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    **base_source_props,
                    "idempotency_key": {"type": "string"},
                    "crop_box": {"type": "array"},
                },
                "required": ["project_id", "source_revision_id", "idempotency_key"],
            },
        },
    ]


def build_etcd_registration(config: AppConfig) -> dict[str, Any]:
    schemas = build_tool_schemas()
    names = [t["name"] for t in schemas]
    assert tuple(names) == PUBLIC_TOOLS, f"Tool schema mismatch: {names}"
    return {
        "service": config.service_name,
        "appId": config.app_id,
        "version": config.app_version,
        "endpoint": config.mcp_advertise_url,
        "healthUrl": config.health_advertise_url,
        "tools": schemas,
    }


def build_etcd_v3_put_body(key: str, payload: dict[str, Any]) -> dict[str, str]:
    raw_val = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {
        "key": base64.b64encode(key.encode("utf-8")).decode("ascii"),
        "value": base64.b64encode(raw_val).decode("ascii"),
    }

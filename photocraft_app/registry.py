"""etcd v3 runtime registration & heartbeat keepalive aligned with Studio validRegistrationForKey."""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any

import httpx

from .config import AppConfig, BUSINESS_TOOLS, PUBLIC_TOOLS
from .models import FIXED_ID

logger = logging.getLogger(__name__)
SERVICES_PREFIX = "/verdantflare/mcp/services/"


def build_tool_schemas() -> list[dict[str, Any]]:
    base_source_props = {
        "project_id": {"type": "string"},
        "source_revision_id": {"type": "string"},
        "source_artifact_id": {"type": "string", "pattern": FIXED_ID},
    }
    tools = [
        {
            "name": "photocraft.document.inspect",
            "description": "Synchronously inspect a layered PSD/PSB document revision in a Project.",
            "inputSchema": {
                "type": "object",
                "properties": base_source_props,
                "required": ["project_id", "source_revision_id", "source_artifact_id"],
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
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key"],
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
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key"],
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
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key"],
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
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key"],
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
                    "mask_artifact_id": {"type": "string", "pattern": FIXED_ID},
                    "patch_artifact_id": {"type": "string", "pattern": FIXED_ID},
                    "roi_box": {"type": "array"},
                    "feather_px": {"type": "integer"},
                },
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key", "roi_box", "patch_artifact_id"],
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
                "required": ["project_id", "source_revision_id", "source_artifact_id", "idempotency_key"],
            },
        },
    ]
    for tool in tools:
        schema = tool["inputSchema"]
        schema["additionalProperties"] = False
        props = schema["properties"]
        if "idempotency_key" in props:
            props.update(timeout_seconds={"type": "integer"}, crop_box={"type": "array"})
        if "strength" in props:
            props["strength"]["enum"].append("none")
            props.update(highlights={"type": "boolean"}, highlight_intensity={"type": "number"})
        if "lut_preset" in props:
            props.update(color_balance={"type": "object"}, curves={"type": "object"},
                         grain_amount={"type": "number"}, grain_seed={"type": "integer"},
                         lut_opacity={"type": "number"})
        if "anchor_region" in props:
            props["angle_deg"] = {"type": "number"}
    tools.append({
        "name": "photocraft.budget",
        "description": "Read-only estimate of a PhotoCraft operation without processing media or creating a task.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["tool", "arguments"],
                        "properties": {"tool": {"type": "string", "enum": list(BUSINESS_TOOLS)},
                                       "arguments": {"type": "object"}}},
    })
    return tools


def build_etcd_registration(config: AppConfig, installation_id: str = "") -> dict[str, Any]:
    """Build JSON matching Studio validRegistrationForKey exact field contract."""
    schemas = build_tool_schemas()
    names = [t["name"] for t in schemas]
    assert tuple(names) == PUBLIC_TOOLS, f"Tool schema mismatch: {names}"
    reg: dict[str, Any] = {
        "domain": config.app_id,
        "app_id": config.app_id,
        "endpoint": config.mcp_advertise_url,
        "health_endpoint": config.health_advertise_url,
        "version": config.app_version,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tools": schemas,
    }
    if installation_id:
        reg["installation_id"] = installation_id
    return reg


def build_etcd_v3_put_body(key: str, payload: dict[str, Any], lease_id: int | None = None) -> dict[str, Any]:
    raw_val = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    body: dict[str, Any] = {
        "key": base64.b64encode(key.encode("utf-8")).decode("ascii"),
        "value": base64.b64encode(raw_val).decode("ascii"),
    }
    if lease_id is not None:
        body["lease"] = str(lease_id)
    return body


class EtcdRegistrar:
    """Background etcd v3 HTTP/JSON registrar with optional auth and 300s lease keepalive."""

    def __init__(
        self,
        config: AppConfig,
        username: str = "",
        password: str = "",
        installation_id: str = "",
        ttl_seconds: int = 300,
    ):
        self.config = config
        self.endpoint = config.etcd_endpoints.split(",")[0].strip().rstrip("/")
        self.username = username
        self.password = password
        self.installation_id = installation_id
        self.ttl_seconds = ttl_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_registered_at: str | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="photocraft-etcd-registrar", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def register_once(self) -> bool:
        key = SERVICES_PREFIX + self.config.app_id
        payload = build_etcd_registration(self.config, installation_id=self.installation_id)
        headers: dict[str, str] = {}
        with httpx.Client(timeout=5.0) as client:
            if self.username and self.password:
                auth_resp = client.post(
                    f"{self.endpoint}/v3/auth/authenticate",
                    json={"name": self.username, "password": self.password},
                )
                auth_resp.raise_for_status()
                token = auth_resp.json().get("token", "")
                if token:
                    headers["Authorization"] = token

            lease_resp = client.post(
                f"{self.endpoint}/v3/lease/grant",
                headers=headers,
                json={"TTL": self.ttl_seconds},
            )
            lease_resp.raise_for_status()
            lease_id = int(lease_resp.json()["ID"])

            put_resp = client.post(
                f"{self.endpoint}/v3/kv/put",
                headers=headers,
                json=build_etcd_v3_put_body(key, payload, lease_id=lease_id),
            )
            put_resp.raise_for_status()
            self.last_registered_at = payload["updated_at"]
            return True

    def _loop(self) -> None:
        interval = max(30, self.ttl_seconds // 3)
        while not self._stop.is_set():
            try:
                self.register_once()
            except Exception as exc:  # pragma: no cover - background resilience
                logger.warning("etcd registration failed (will retry): %s", exc)
            self._stop.wait(interval)


def start_registrar_from_env(config: AppConfig) -> EtcdRegistrar | None:
    if not config.etcd_enable:
        return None
    env_raw = os.getenv("PHOTOCRAFT_ETCD_ENABLE")
    if env_raw is not None and env_raw.strip().lower() != "true":
        return None
    reg = EtcdRegistrar(
        config=config,
        username=config.etcd_username or os.getenv("ETCD_USERNAME", ""),
        password=config.etcd_password or os.getenv("ETCD_PASSWORD", ""),
        installation_id=config.installation_id or os.getenv("PHOTOCRAFT_INSTALLATION_ID", ""),
    )
    reg.start()
    return reg

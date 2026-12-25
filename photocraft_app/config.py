"""Runtime configuration and hard safety guardrails for verdantflare-app-photocraft."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PHOTOCRAFT_VERSION = "0.24.1"
PHOTOCRAFT_LINUX_SHA256 = "4fb3c548c8c1590252e174730659258c03ba31f1272a33ff146685d373720d4f"
PHOTOCRAFT_WIN64_SHA256 = "816ab59bd9f198df85be8306c41793c3e15d642e443d302f77c93e05636408c7"

PUBLIC_SYNC_TOOLS = (
    "photocraft.document.inspect",
    "photocraft.operation.get",
)

PUBLIC_ASYNC_TOOLS = (
    "photocraft.portrait_retouch",
    "photocraft.color_grade",
    "photocraft.apply_sfx_makeup",
    "photocraft.add_atmosphere",
    "photocraft.composite_patch",
    "photocraft.export_review",
)

BUSINESS_TOOLS = PUBLIC_SYNC_TOOLS + PUBLIC_ASYNC_TOOLS
PUBLIC_TOOLS = BUSINESS_TOOLS + ("photocraft.budget",)


def _resolve_listen_host() -> str:
    listen_host = os.getenv("PHOTOCRAFT_LISTEN_HOST", "").strip()
    if listen_host:
        return listen_host
    legacy_host = os.getenv("PHOTOCRAFT_HOST", "").strip()
    if legacy_host:
        return legacy_host
    return "127.0.0.1"


@dataclass(frozen=True)
class AppConfig:
    service_name: str = "photocraft-mcp-server"
    app_id: str = "photocraft"
    app_version: str = "0.1.20"
    storage_mode: str = "mock"
    internal_token: str = ""
    project_service_token: str = ""
    artifact_service_token: str = ""
    etcd_enable: bool = False
    etcd_username: str = ""
    etcd_password: str = ""
    installation_id: str = ""
    host: str = "127.0.0.1"
    port: int = 8444
    photocraft_cli: str = "photocraft-cli"
    sandbox_root: Path = Path("/tmp/photocraft-sandbox")
    models_root: Path = Path("/models")
    assets_root: Path = Path("/assets")
    db_path: Path = Path("/data/photocraft/operations.db")
    project_service_url: str = "https://app-project.verdantflare-app.svc.cluster.local:8443"
    artifact_service_url: str = "https://artifact.verdantflare-station.svc.cluster.local:8094"
    etcd_endpoints: str = "http://etcd.verdantflare-station.svc.cluster.local:2379"
    mcp_advertise_url: str = "http://photocraft-mcp-server.verdantflare-app.svc.cluster.local:8444/mcp"
    health_advertise_url: str = "http://photocraft-mcp-server.verdantflare-app.svc.cluster.local:8444/healthz"
    max_width: int = 3840
    max_height: int = 2160
    max_file_bytes: int = 512 * 1024 * 1024  # 512 MiB
    default_timeout_seconds: int = 120
    max_timeout_seconds: int = 300
    max_concurrency: int = 1

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            service_name=os.getenv("PHOTOCRAFT_SERVICE_NAME", "photocraft-mcp-server"),
            app_id=os.getenv("PHOTOCRAFT_APP_ID", "photocraft"),
            app_version=os.getenv("PHOTOCRAFT_APP_VERSION", "0.1.20"),
            storage_mode=os.getenv("PHOTOCRAFT_STORAGE_MODE", "mock").strip().lower(),
            internal_token=os.getenv("PHOTOCRAFT_INTERNAL_TOKEN", ""),
            project_service_token=os.getenv("PHOTOCRAFT_PROJECT_SERVICE_TOKEN", ""),
            artifact_service_token=os.getenv("PHOTOCRAFT_ARTIFACT_SERVICE_TOKEN", ""),
            etcd_enable=os.getenv("PHOTOCRAFT_ETCD_ENABLE", "false").strip().lower() == "true",
            etcd_username=os.getenv("ETCD_USERNAME", ""),
            etcd_password=os.getenv("ETCD_PASSWORD", ""),
            installation_id=os.getenv("PHOTOCRAFT_INSTALLATION_ID", ""),
            host=_resolve_listen_host(),
            port=int(os.getenv("PHOTOCRAFT_PORT", "8444")),
            photocraft_cli=os.getenv("PHOTOCRAFT_CLI_PATH", "photocraft-cli"),
            sandbox_root=Path(os.getenv("PHOTOCRAFT_SANDBOX_ROOT", "/tmp/photocraft-sandbox")),
            models_root=Path(os.getenv("PHOTOCRAFT_MODELS_ROOT", "/models")),
            assets_root=Path(os.getenv("PHOTOCRAFT_ASSETS_ROOT", "/assets")),
            db_path=Path(os.getenv("PHOTOCRAFT_DB_PATH", "/data/photocraft/operations.db")),
            project_service_url=os.getenv(
                "PHOTOCRAFT_PROJECT_URL",
                "https://app-project.verdantflare-app.svc.cluster.local:8443",
            ),
            artifact_service_url=os.getenv(
                "PHOTOCRAFT_ARTIFACT_URL",
                "https://artifact.verdantflare-station.svc.cluster.local:8094",
            ),
            etcd_endpoints=os.getenv(
                "PHOTOCRAFT_ETCD_ENDPOINTS",
                "http://etcd.verdantflare-station.svc.cluster.local:2379",
            ),
            mcp_advertise_url=os.getenv(
                "PHOTOCRAFT_MCP_ADVERTISE_URL",
                "http://photocraft-mcp-server.verdantflare-app.svc.cluster.local:8444/mcp",
            ),
            health_advertise_url=os.getenv(
                "PHOTOCRAFT_HEALTH_ADVERTISE_URL",
                "http://photocraft-mcp-server.verdantflare-app.svc.cluster.local:8444/healthz",
            ),
            max_width=int(os.getenv("PHOTOCRAFT_MAX_WIDTH", "3840")),
            max_height=int(os.getenv("PHOTOCRAFT_MAX_HEIGHT", "2160")),
            max_file_bytes=int(os.getenv("PHOTOCRAFT_MAX_FILE_BYTES", str(512 * 1024 * 1024))),
            default_timeout_seconds=int(os.getenv("PHOTOCRAFT_DEFAULT_TIMEOUT", "120")),
            max_timeout_seconds=int(os.getenv("PHOTOCRAFT_MAX_TIMEOUT", "300")),
            max_concurrency=1,
        )

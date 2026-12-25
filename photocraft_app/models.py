"""Data models, error codes, and 5-state operation contract for verdantflare-app-photocraft."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any


class OperationState(str, Enum):
    """Aligned with Studio Blender/World MCP operation.get 5-state enum."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYABLE = "retryable"
    UNKNOWN = "unknown"


class QueueState(str, Enum):
    """Auxiliary queue indicator orthogonal to the 5-state enum."""

    QUEUED = "queued"
    EXECUTING = "executing"
    DONE = "done"


class PhotoCraftError(Exception):
    """Structured error carrying stable machine-readable code and HTTP status."""

    def __init__(self, code: str, message: str, http_status: int = 400, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


@dataclass(frozen=True)
class IdentityContext:
    user_id: str
    organization_id: str
    bearer_token: str = ""


FIXED_ID = r"^vfa1_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"


@dataclass(frozen=True)
class SourceRef:
    project_id: str
    source_revision_id: str
    source_artifact_id: str | None = None

    def validate(self) -> None:
        if not self.project_id or not self.source_revision_id:
            raise PhotoCraftError("INVALID_ARGUMENT", "project_id and source_revision_id are required", 400)
        if not isinstance(self.source_artifact_id, str) or not re.fullmatch(FIXED_ID, self.source_artifact_id):
            raise PhotoCraftError("FORBIDDEN_SOURCE_REFERENCE", "Fixed Artifact ID required", 400)
        for val in (self.project_id, self.source_revision_id):
            if "://" in val or ".." in val or val.startswith("/") or (len(val) > 1 and val[1] == ":"):
                raise PhotoCraftError(
                    "FORBIDDEN_SOURCE_REFERENCE",
                    "Arbitrary URLs and host file paths are forbidden; use Project artifact references",
                    400,
                )


@dataclass
class OperationRecord:
    operation_id: str
    tool_name: str
    user_id: str
    organization_id: str
    project_id: str
    idempotency_key: str
    params_hash: str
    state: OperationState
    queue_state: QueueState
    queue_position: int
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = None
        if self.result:
            result = {k: self.result[k] for k in ("project_id", "new_revision_id", "metrics", "layers",
                      "source_sha256_unchanged") if k in self.result}
            result["artifacts"] = {}
            for slot, item in self.result.get("artifacts", {}).items():
                fixed = "vfa1_" + item["version_id"] if item.get("version_id") else item.get("artifact_id")
                if isinstance(fixed, str) and re.fullmatch(FIXED_ID, fixed):
                    receipt = {k: item[k] for k in ("filename", "mime", "sha256", "bytes") if k in item}
                    result["artifacts"][slot] = dict(receipt, artifact_id=fixed)
        return {
            "operation_id": self.operation_id,
            "tool_name": self.tool_name,
            "project_id": self.project_id,
            "state": self.state.value,
            "queue_state": self.queue_state.value,
            "queue_position": self.queue_position,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": result,
            "error": self.error,
            "provenance": self.provenance,
        }

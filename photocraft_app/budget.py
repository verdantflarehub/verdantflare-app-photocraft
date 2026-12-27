"""Project-authorized metadata only. No engine, content downloads, queue or journal."""
from datetime import datetime, timezone
import math

from .config import BUSINESS_TOOLS, PUBLIC_ASYNC_TOOLS
from .models import PhotoCraftError, SourceRef


def reject_limits(args, prefix=""):
    for key in ("budget_limit", "budget_per_call", "total_budget", "budget_unit", "price_ceiling",
                "budget", "points", "platform_points", "quote_id", "approved", "approval", "approval_id", "budget_approved"):
        if isinstance(args, dict) and key in args:
            raise PhotoCraftError("unsupported_parameter", "Update the client and query photocraft.budget separately.",
                                  400, {"field": prefix + key})


def invalid(field):
    raise PhotoCraftError("invalid_argument", "Invalid PhotoCraft budget parameter", 400, {"field": field})


def validate(args, schema):
    if not isinstance(args, dict) or args.keys() - schema["properties"].keys():
        invalid("arguments")
    for key in schema["required"]:
        if key != "idempotency_key" and key not in args:
            invalid("arguments." + key)
    for key, value in args.items():
        prop = schema["properties"][key]
        if (not {"string": isinstance(value, str), "number": type(value) in (float, int),
                 "integer": type(value) is int, "boolean": type(value) is bool,
                 "object": isinstance(value, dict), "array": isinstance(value, list)}.get(prop["type"], False)
                or type(value) is float and not math.isfinite(value)
                or "enum" in prop and value not in prop["enum"]
                or key in schema["required"] and isinstance(value, str) and not value.strip()):
            invalid("arguments." + key)
    for field in ("roi_box", "crop_box"):
        if field in args:
            box = args[field]
            if (len(box) != 4 or any(type(n) is not int or n < 0 for n in box)
                    or box[2] <= box[0] or box[3] <= box[1]):
                invalid("arguments." + field)


def estimate(service, identity, envelope, embedded):
    if not isinstance(envelope, dict) or not isinstance(envelope.get("tool"), str):
        invalid("tool")
    tool = envelope["tool"]
    if tool not in BUSINESS_TOOLS:
        raise PhotoCraftError("tool_not_found", "Unknown PhotoCraft operation", 404)
    args = envelope.get("arguments")
    reject_limits(args, "arguments.")
    if len(envelope) != 2 or embedded(args):
        invalid("arguments")
    schema = next(t["inputSchema"] for t in service.list_tools() if t["name"] == tool)
    validate(args, schema)
    editing = tool in PUBLIC_ASYNC_TOOLS
    basis = {"count": 1, "operation": tool.removeprefix("photocraft."), "output_count": 0}
    if tool == "photocraft.operation.get":
        rec = service.store.get_for_identity(identity, args["operation_id"].strip())
        service.project_client.authorize_quote(identity, rec.project_id, rec.provenance.get("source_revision_id"))
    else:
        ref = service._parse_source_ref(args)
        meta = service.project_client.source_metadata(identity, ref, write=editing)
        check_size(service.config, meta)
        width, height = meta.get("width"), meta.get("height")
        if not all(type(v) is int and v > 0 for v in (width, height)):
            width = height = None
        basis.update(width=width, height=height, size_bytes=meta.get("size"))
        if editing:
            basis.update(output_count=3, outputs=["png", "psd", "comparison_ab"])
            if width and (max(width, height) > max(service.config.max_width, service.config.max_height)
                          or width * height > service.config.max_width * service.config.max_height):
                raise PhotoCraftError("INPUT_DIMENSIONS_EXCEEDED", "Image exceeds configured size", 413)
        for key in ("patch_artifact_id", "mask_artifact_id"):
            if key in args:
                extra = SourceRef(ref.project_id, ref.source_revision_id, args[key])
                extra.validate()
                check_size(service.config, service.project_client.source_metadata(identity, extra, write=editing))
        for key in ("roi_box", "crop_box"):
            if key in args:
                x1, y1, x2, y2 = args[key]
                if width and key == "roi_box" and (x2 > width or y2 > height):
                    invalid("arguments." + key)
                basis[key.removesuffix("_box")] = {"width": x2 - x1, "height": y2 - y1}
    # These eight local CPU operations do not call any metered service.
    return {"tool": tool, "estimated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "basis": basis, "status": "free", "items": [], "reason": None, "points": None}


def check_size(config, metadata):
    size = metadata.get("size")
    if type(size) is not int or size < 0:
        raise PhotoCraftError("SOURCE_INTEGRITY_FAILED", "Invalid source metadata", 502)
    if size > config.max_file_bytes:
        raise PhotoCraftError("INPUT_FILE_TOO_LARGE", "File exceeds configured size", 413)

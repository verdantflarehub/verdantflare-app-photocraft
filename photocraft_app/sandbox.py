"""Per-task sandbox isolation blocking path traversal, absolute escapes, and symlink escapes."""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .models import PhotoCraftError


@dataclass(frozen=True)
class TaskSandbox:
    root: Path
    read_root: Path
    write_root: Path

    def resolve_read(self, relative_or_name: str) -> Path:
        return _resolve_inside(self.read_root, relative_or_name, "READ")

    def resolve_write(self, relative_or_name: str) -> Path:
        return _resolve_inside(self.write_root, relative_or_name, "WRITE")


def _resolve_inside(root: Path, candidate: str, direction: str) -> Path:
    if not candidate or "\x00" in candidate:
        raise PhotoCraftError("SANDBOX_ESCAPE_DENIED", f"Empty or invalid {direction} path", 403)
    raw = Path(candidate)
    if raw.is_absolute():
        raise PhotoCraftError("SANDBOX_ESCAPE_DENIED", f"Absolute {direction} path is forbidden", 403)
    if ".." in raw.parts:
        raise PhotoCraftError("SANDBOX_ESCAPE_DENIED", f"Parent traversal '..' in {direction} path is forbidden", 403)

    root_resolved = root.resolve()
    joined = root_resolved / raw

    # Check every existing prefix for symlink escape before resolving final target
    cur = root_resolved
    for part in raw.parts:
        cur = cur / part
        if cur.is_symlink():
            target_resolved = cur.resolve()
            if not _is_within(target_resolved, root_resolved):
                raise PhotoCraftError(
                    "SANDBOX_SYMLINK_ESCAPE_DENIED",
                    f"Symlink escape outside {direction} sandbox is forbidden",
                    403,
                )

    final_resolved = joined.resolve()
    if not _is_within(final_resolved, root_resolved):
        raise PhotoCraftError("SANDBOX_ESCAPE_DENIED", f"Resolved {direction} path escapes sandbox root", 403)
    return final_resolved


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@contextmanager
def task_sandbox(sandbox_root: Path, operation_id: str, cleanup: bool = True) -> Iterator[TaskSandbox]:
    base = (sandbox_root / f"op-{operation_id}").resolve()
    read_root = base / "in"
    write_root = base / "out"
    read_root.mkdir(parents=True, exist_ok=True)
    write_root.mkdir(parents=True, exist_ok=True)
    sb = TaskSandbox(root=base, read_root=read_root, write_root=write_root)
    try:
        yield sb
    finally:
        if cleanup and base.exists():
            shutil.rmtree(base, ignore_errors=True)
            # Clean empty parent if desired without touching sibling ops
            try:
                if os.path.isdir(sandbox_root) and not os.listdir(sandbox_root):
                    pass
            except OSError:
                pass

"""Private destinations and exact JSON output for verification runs."""

import json
import os
import subprocess
from decimal import Decimal
from errno import EEXIST
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parents[1]


class RunError(ValueError):
    """A diagnostic containing only its location and a stable code."""

    def __init__(self, location: Path | str, code: str) -> None:
        super().__init__(f"{location}: {code}")


def _relative_to_worktree(path: Path, root: Path) -> Path | None:
    for ancestor in (path, *path.parents):
        try:
            if os.path.samefile(ancestor, root):
                return path.relative_to(ancestor)
        except (FileNotFoundError, NotADirectoryError):
            continue
    return None


def require_private_path(path: Path, *, root: Path = ROOT) -> Path:
    """Verify index and ignore rules for destinations inside the worktree."""
    resolved, root = path.resolve(), root.resolve()
    relative = _relative_to_worktree(resolved, root)
    if relative is None:
        return resolved
    if not relative.parts or relative.parts[0].casefold() == ".git":
        raise RunError(resolved, "not_private_output")
    try:
        tracked = subprocess.run(
            [
                "git",
                "--literal-pathspecs",
                "ls-files",
                "--cached",
                "-z",
                "--",
                relative.as_posix(),
            ],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=5,
        )
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", relative.as_posix()],
            cwd=root,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        raise RunError(resolved, "cannot_verify_output") from None
    if ignored.returncode not in (0, 1):
        raise RunError(resolved, "cannot_verify_output")
    if tracked.stdout or ignored.returncode == 1:
        raise RunError(resolved, "not_private_output")
    return root / relative


def fresh_paths(*destinations: Path, root: Path) -> tuple[Path, ...]:
    paths = []
    for destination in destinations:
        if destination.is_symlink():
            raise FileExistsError(EEXIST, "output_exists", destination)
        path = require_private_path(destination, root=root)
        if path.exists():
            raise FileExistsError(EEXIST, "output_exists", path)
        if any(
            path.is_relative_to(other) or other.is_relative_to(path) for other in paths
        ):
            raise RunError(path, "overlapping_outputs")
        paths.append(path)
    return tuple(paths)


def json_text(data: object, *, ensure_ascii: bool = True) -> str:
    """Serialize JSON data with exact Decimal numbers."""
    if isinstance(data, Decimal):
        if not data.is_finite():
            raise ValueError("non-finite JSON number")
        return str(data)
    if isinstance(data, dict):
        return (
            "{"
            + ",".join(
                json.dumps(key, ensure_ascii=ensure_ascii)
                + ":"
                + json_text(data[key], ensure_ascii=ensure_ascii)
                for key in sorted(data)
            )
            + "}"
        )
    if isinstance(data, (tuple, list)):
        items = (json_text(item, ensure_ascii=ensure_ascii) for item in data)
        return "[" + ",".join(items) + "]"
    if isinstance(data, Path):
        data = str(data)
    # Escaping keeps even a raw response containing a surrogate in a UTF-8 trace.
    return json.dumps(data, ensure_ascii=ensure_ascii, allow_nan=False)


def write_record(stream: TextIO, data: object) -> None:
    stream.write(json_text(data) + "\n")

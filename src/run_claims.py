"""Writer locks and output ownership for verification runs."""

import json
import os
import sys
from contextlib import contextmanager, suppress
from errno import EACCES, EAGAIN, EDEADLK
from pathlib import Path
from uuid import uuid4

from .run_files import (
    RunError,
    fingerprint,
    json_lines,
    path_key,
    private_destination,
    read_artifact,
    save_bytes,
    sync_directory,
)


@contextmanager
def writer_lock(path: Path, *, root: Path):
    # Keep the rendezvous inode. Removing it would let a second process lock
    # a different inode while a first process still has this one open.
    lock = private_destination(root / "logs/.locks" / fingerprint(path_key(path)), root=root)
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (EACCES, EAGAIN, EDEADLK):
                raise
            raise RunError(path, "run_busy") from None
        yield lock
    finally:
        with suppress(OSError):
            os.close(fd)


def _read_owner(claim):
    try:
        value = json.loads(read_artifact(claim).decode("utf-8"))
        owner = Path(value)
        normalized = os.path.normpath(value)
        if owner.is_absolute() and value == normalized and value.isprintable():
            return owner
    except (ValueError, TypeError, RecursionError):
        pass
    raise RunError(claim, "invalid_output_claim")


def check_output_claims(claims, directory, *, root):
    missing = []
    for path, claim in claims.items():
        if private_destination(claim, root=root) != claim:
            raise RunError(claim, "output_path_changed")
        if claim.exists():
            owner = _read_owner(claim)
            # Only markers at the final directory establish ownership.
            try:
                owned = (owner / ".checkpoint.jsonl").exists() or (owner / "run.json").exists()
            except OSError:
                raise RunError(path, "io_error") from None
            if owned:
                if owner == directory:
                    continue
                raise RunError(path, "output_claimed")
            claim.unlink()
            print(f"Warning: {path}: orphaned_output_claim", file=sys.stderr)
        missing.append(claim)
    return missing


def install_output_claims(claims, directory, *, root):
    for claim in claims:
        staged = claim.with_suffix(f".{uuid4().hex}.pending")
        if private_destination(staged, root=root) != staged:
            raise RunError(staged, "output_path_changed")
        save_bytes(staged, json_lines([str(directory)]))
        os.replace(staged, claim)
        sync_directory(claim.parent)

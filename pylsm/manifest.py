"""The manifest records which SSTables are live and which WALs still matter.

It is the commit point for flushes and compactions: new tables are written
first, then the manifest is replaced atomically (write temp file, fsync,
rename). A crash before the rename leaves the old manifest, so the new tables
are orphans that get deleted on the next open. A crash after it means the
change is fully committed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .errors import CorruptionError

FILENAME = "MANIFEST"
FORMAT_VERSION = 1


@dataclass
class ManifestState:
    next_file: int = 1
    log_number: int = 0  # WAL files numbered below this are already flushed
    levels: list[list[int]] = field(default_factory=list)


def load(dirpath: str) -> ManifestState | None:
    path = os.path.join(dirpath, FILENAME)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("version") != FORMAT_VERSION:
            raise CorruptionError(f"unsupported manifest version {raw.get('version')}")
        return ManifestState(
            next_file=int(raw["next_file"]),
            log_number=int(raw["log_number"]),
            levels=[[int(n) for n in level] for level in raw["levels"]],
        )
    except (ValueError, KeyError, TypeError) as e:
        raise CorruptionError(f"manifest is unreadable: {e}") from e


def save(dirpath: str, state: ManifestState) -> None:
    path = os.path.join(dirpath, FILENAME)
    tmp = path + ".tmp"
    body = {
        "version": FORMAT_VERSION,
        "next_file": state.next_file,
        "log_number": state.log_number,
        "levels": state.levels,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(dirpath)


def _fsync_dir(dirpath: str) -> None:
    """Make the rename itself durable. POSIX only; Windows cannot open directories."""
    if os.name != "posix":
        return
    fd = os.open(dirpath, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

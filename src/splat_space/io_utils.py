"""Shared file I/O, hashing, and spend-ledger helpers for benchmark scripts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from splat_space.gs2d.scene import SplatScene2D


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON object via a temporary sibling file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_spend_ledger(ledger_path: Path) -> float:
    """Sum recorded USD spend across a JSONL spend ledger."""
    if not ledger_path.exists():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += float(json.loads(line).get("cost_usd", 0.0) or 0.0)
        except json.JSONDecodeError:
            continue
    return total


def append_spend_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    """Append a single JSON record to a spend ledger."""
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def archive_stale_run_dir(run_dir: Path) -> None:
    """Move a stale/mismatched run directory into `_archived_attempts/` before re-running."""
    if not run_dir.exists():
        return
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive_root = run_dir.parent / "_archived_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    dest = archive_root / f"{run_dir.name}__{stamp}"
    idx = 1
    while dest.exists():
        idx += 1
        dest = archive_root / f"{run_dir.name}__{stamp}_{idx}"
    run_dir.rename(dest)


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def scene2d_sha256_short(scene: SplatScene2D) -> str:
    """Short 16-hex-char content hash of a 2D Gaussian splat scene."""
    h = hashlib.sha256()
    for arr in (scene.means, scene.scales, scene.rotations, scene.opacities, scene.colors):
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]

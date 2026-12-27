"""Pinned upstream real-world 3DGS scan artifacts and SHA-256 verification."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from splat_space.io_utils import sha256_file


@dataclass(frozen=True)
class UpstreamAsset:
    """Pinned third-party scan or ground-truth alignment file (non-commercial research)."""

    suite: str
    filename: str
    dest_dir: Path
    sha256: str
    url: str | None  # None when manual download from upstream site is required
    manual_hint: str = ""

    @property
    def path(self) -> Path:
        return self.dest_dir / self.filename


UPSTREAM_ASSETS: dict[str, UpstreamAsset] = {
    "bonsai": UpstreamAsset(
        suite="bonsai",
        filename="bonsai-7k-mini.splat",
        dest_dir=Path("data/phase5b_real3d/raw"),
        sha256="9e67a38943cd02aa0388c5abf3cb0465a330b7b45ad8aa3d3decc82e5cc8fbb1",
        url="https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/bonsai-7k-mini.splat",
    ),
    "truck": UpstreamAsset(
        suite="industrial",
        filename="truck.splat",
        dest_dir=Path("data/phase6_industrial/raw"),
        sha256="62b11293256ce7d08d591fef4544de2c93189f8e80888ecae07737e4b959b212",
        url="https://huggingface.co/cakewalk/splat-data/resolve/main/truck.splat",
    ),
    "train": UpstreamAsset(
        suite="industrial",
        filename="train.splat",
        dest_dir=Path("data/phase6_industrial/raw"),
        sha256="d371f544e9e6a0a10b4a9d75c48d66f3c47f484559c33883c33c97ad7d2aa6af",
        url="https://huggingface.co/cakewalk/splat-data/resolve/main/train.splat",
    ),
    "truck_trans": UpstreamAsset(
        suite="industrial",
        filename="Truck_trans.txt",
        dest_dir=Path("data/phase6_industrial/raw"),
        sha256="865d280d993821b0aa75278316b64e99adaca47b5222da37cbe5ec3562434d1e",
        url=None,
        manual_hint=(
            "Download Tanks & Temples Training ground-truth archive for `Truck` from "
            "https://www.tanksandtemples.org/download/ and place `Truck_trans.txt` in "
            "data/phase6_industrial/raw/."
        ),
    ),
    "truck_json": UpstreamAsset(
        suite="industrial",
        filename="Truck.json",
        dest_dir=Path("data/phase6_industrial/raw"),
        sha256="6d3bb42f836f17668b053f64b5c14edd1f8acd23e76f93f61e7b3d4ec910a9b8",
        url=None,
        manual_hint=(
            "From the same Tanks & Temples `Truck` ground-truth archive, place `Truck.json` in "
            "data/phase6_industrial/raw/."
        ),
    ),
}

INDUSTRIAL_UPSTREAM_SHA256: dict[str, str] = {
    a.filename: a.sha256 for a in UPSTREAM_ASSETS.values() if a.suite == "industrial"
}
BONSAI_UPSTREAM_SHA256: dict[str, str] = {
    a.filename: a.sha256 for a in UPSTREAM_ASSETS.values() if a.suite == "bonsai"
}


def verify_asset_sha256(path: Path, expected_sha256: str) -> None:
    """Raise FileNotFoundError or ValueError if a raw upstream file is missing or corrupted."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required upstream file: {path}")
    got = sha256_file(path)
    if got != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path}:\n  expected: {expected_sha256}\n  got:      {got}"
        )


def download_or_verify_suite(target: str = "all", *, verify_only: bool = False) -> int:
    """Download auto-fetchable upstream `.splat` scans and verify SHA-256 checksums.

    Returns 0 when all selected assets verify cleanly, 1 when any manual file is missing
    or fails checksum verification.
    """
    valid_targets = ("all", "bonsai", "industrial")
    if target not in valid_targets:
        print(f"Unknown download target {target!r}. Choose one of: {', '.join(valid_targets)}", file=sys.stderr)
        return 2

    selected = [
        a for a in UPSTREAM_ASSETS.values() if target == "all" or a.suite == target
    ]
    all_ok = True

    for asset in selected:
        dest = asset.path
        if dest.exists():
            got = sha256_file(dest)
            if got == asset.sha256:
                print(f"[OK]      {dest} (sha256 verified)")
                continue
            print(
                f"[MISMATCH] {dest}\n  expected: {asset.sha256}\n  got:      {got}",
                file=sys.stderr,
            )
            if verify_only or asset.url is None:
                all_ok = False
                continue

        if asset.url is None:
            print(f"[MANUAL]  {dest} missing.\n  {asset.manual_hint}", file=sys.stderr)
            all_ok = False
            continue

        if verify_only:
            print(f"[MISSING] {dest}", file=sys.stderr)
            all_ok = False
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"[FETCH]   {asset.url} -> {dest}")
        h = hashlib.sha256()
        try:
            with urllib.request.urlopen(asset.url, timeout=120) as resp, part.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    h.update(chunk)
        except BaseException as exc:
            part.unlink(missing_ok=True)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            print(f"[ERROR]   Failed to download {asset.url}: {exc}", file=sys.stderr)
            all_ok = False
            continue

        got = h.hexdigest()
        if got != asset.sha256:
            part.unlink(missing_ok=True)
            print(
                f"[ERROR]   Checksum mismatch after download for {dest}:\n"
                f"  expected: {asset.sha256}\n  got:      {got}",
                file=sys.stderr,
            )
            all_ok = False
            continue
        part.replace(dest)
        print(f"[OK]      {dest} (downloaded & sha256 verified)")

    return 0 if all_ok else 1

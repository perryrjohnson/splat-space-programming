"""Canonical 3D Gaussian Splatting (3DGS) scene representation & SO(3)/SE(3) math.

World coordinate convention (right-handed, Z-up):
- X: left (-1) to right (+1)
- Y: south/front (-1) to north/back (+1)
- Z: ground floor (0) upward (+1)

Each 3D Gaussian is parameterized by:
- means: (N, 3) float32 world-space 3D center (x, y, z)
- scales: (N, 3) float32 positive principal std devs (sx, sy, sz)
- quats: (N, 4) float32 unit Hamilton quaternions (w, x, y, z) for local-to-world R(q) in SO(3)
- opacities: (N,) float32 in [0, 1]
- colors: (N, 3) float32 RGB in [0, 1]
- background: (3,) float32 RGB in [0, 1]
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def normalize_quats(quats: np.ndarray) -> np.ndarray:
    """Normalize `(N, 4)` or `(4,)` quaternions to unit length with `w >= 0` canonical sign.

    Idempotent: rows already within `1e-6` of unit norm are preserved bit-for-bit so
    `save_npz -> load_npz` round-trips produce identical SHA-256 hashes.
    """
    q = np.asarray(quats, dtype=np.float32)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError("Zero-norm quaternion encountered; ||q|| must be > 1e-6")
    already_unit = np.abs(norms - 1.0) <= 1e-6
    q_unit = np.where(already_unit, q, q / norms)
    # Canonical hemisphere (w >= 0) so q and -q compare cleanly
    flip = q_unit[..., :1] < 0.0
    q_unit = np.where(flip, -q_unit, q_unit)
    return q_unit.astype(np.float32)


def quat_from_axis_angle(axis: np.ndarray | tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Construct a unit `(w, x, y, z)` quaternion rotating by `angle_rad` about `axis`."""
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ax = ax / n
    half = 0.5 * float(angle_rad)
    s = np.sin(half)
    c = np.cos(half)
    return normalize_quats(np.array([c, ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float32))


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product `q1 * q2` matching `R(q1 * q2) == R(q1) @ R(q2)`. Supports broadcasting."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    return normalize_quats(out.astype(np.float32))


def quat_to_rotmat(quats: np.ndarray) -> np.ndarray:
    """Convert `(..., 4)` unit `(w, x, y, z)` quaternions to `(..., 3, 3)` rotation matrices."""
    q = normalize_quats(quats).astype(np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2).astype(np.float32)


def compute_covariances_3d(scales: np.ndarray, quats: np.ndarray) -> np.ndarray:
    """Compute `(N, 3, 3)` world-space 3D covariances `Sigma = R(q) diag(s^2) R(q)^T`."""
    rot = quat_to_rotmat(quats)  # (N, 3, 3)
    s2 = np.asarray(scales, dtype=np.float32) ** 2  # (N, 3)
    rs = rot * s2[:, None, :]  # scale columns of R by s^2
    return np.einsum("nij,nkj->nik", rs, rot).astype(np.float32)


@dataclass
class SplatScene3D:
    """Validated, deterministic 3D Gaussian Splatting scene."""

    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3)
    quats: np.ndarray  # (N, 4) unit (w, x, y, z)
    opacities: np.ndarray  # (N,)
    colors: np.ndarray  # (N, 3)
    background: tuple[float, float, float] = (0.88, 0.92, 0.96)

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means, dtype=np.float32)
        self.scales = np.asarray(self.scales, dtype=np.float32)
        self.quats = normalize_quats(np.asarray(self.quats, dtype=np.float32))
        self.opacities = np.asarray(self.opacities, dtype=np.float32)
        self.colors = np.asarray(self.colors, dtype=np.float32)
        bg = np.asarray(self.background, dtype=np.float32).reshape(3)
        self.background = (float(bg[0]), float(bg[1]), float(bg[2]))
        self.validate()

    @property
    def n_splats(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_params(self) -> int:
        # 3 means + 3 scales + 4 quats + 1 opacity + 3 colors = 14 floats per 3D splat
        return int(self.n_splats * 14)

    def validate(self, *, max_splats: int = 50_000) -> None:
        if self.means.ndim != 2 or self.means.shape[1] != 3:
            raise ValueError(f"means must have shape (N, 3), got {self.means.shape}")
        n = self.means.shape[0]
        if n > max_splats:
            raise ValueError(f"n_splats={n} exceeds max_splats={max_splats}")
        if self.scales.shape != (n, 3):
            raise ValueError(f"scales must have shape ({n}, 3), got {self.scales.shape}")
        if self.quats.shape != (n, 4):
            raise ValueError(f"quats must have shape ({n}, 4), got {self.quats.shape}")
        if self.opacities.shape != (n,):
            raise ValueError(f"opacities must have shape ({n},), got {self.opacities.shape}")
        if self.colors.shape != (n, 3):
            raise ValueError(f"colors must have shape ({n}, 3), got {self.colors.shape}")

        for name, arr in (
            ("means", self.means),
            ("scales", self.scales),
            ("quats", self.quats),
            ("opacities", self.opacities),
            ("colors", self.colors),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in '{name}'")

        if n > 0:
            if float(np.min(self.scales)) <= 1e-4:
                raise ValueError(f"scales must be > 1e-4, got min={float(np.min(self.scales))}")
            if float(np.max(self.scales)) > 3.0:
                raise ValueError(f"scales must be <= 3.0, got max={float(np.max(self.scales))}")
            if float(np.min(self.opacities)) < 0.0 or float(np.max(self.opacities)) > 1.0:
                raise ValueError("opacities must lie in [0, 1]")
            if float(np.min(self.colors)) < 0.0 or float(np.max(self.colors)) > 1.0:
                raise ValueError("colors must lie in [0, 1]")
            if float(np.max(np.abs(self.means))) > 20.0:
                raise ValueError("means must lie within [-20, 20]")

        bg_arr = np.asarray(self.background, dtype=np.float32)
        if not np.all(np.isfinite(bg_arr)) or float(np.min(bg_arr)) < 0.0 or float(np.max(bg_arr)) > 1.0:
            raise ValueError(f"background RGB must lie in [0, 1], got {self.background}")

    def copy(self) -> SplatScene3D:
        return SplatScene3D(
            means=self.means.copy(),
            scales=self.scales.copy(),
            quats=self.quats.copy(),
            opacities=self.opacities.copy(),
            colors=self.colors.copy(),
            background=self.background,
        )

    def to_array(self) -> np.ndarray:
        if self.n_splats == 0:
            return np.zeros((0, 14), dtype=np.float32)
        return np.concatenate(
            [self.means, self.scales, self.quats, self.opacities[:, None], self.colors],
            axis=1,
        ).astype(np.float32)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "means": self.means.copy(),
            "scales": self.scales.copy(),
            "quats": self.quats.copy(),
            "opacities": self.opacities.copy(),
            "colors": self.colors.copy(),
            "background": np.asarray(self.background, dtype=np.float32),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, max_splats: int = 50_000) -> SplatScene3D:
        required = ("means", "scales", "quats", "opacities", "colors")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing required 3D splat keys: {missing}")
        bg = data.get("background", (0.88, 0.92, 0.96))
        scene = cls(
            means=np.asarray(data["means"], dtype=np.float32),
            scales=np.asarray(data["scales"], dtype=np.float32),
            quats=np.asarray(data["quats"], dtype=np.float32),
            opacities=np.asarray(data["opacities"], dtype=np.float32).reshape(-1),
            colors=np.asarray(data["colors"], dtype=np.float32),
            background=tuple(float(v) for v in np.asarray(bg, dtype=np.float32).reshape(3)),
        )
        scene.validate(max_splats=max_splats)
        return scene

    def save_npz(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, **self.to_dict())
        return dest

    @classmethod
    def load_npz(cls, path: str | Path, *, max_splats: int = 50_000) -> SplatScene3D:
        with np.load(path, allow_pickle=False) as data:
            return cls.from_dict({k: data[k] for k in data.files}, max_splats=max_splats)

    def summary(self) -> dict[str, Any]:
        if self.n_splats == 0:
            return {"n_splats": 0, "n_params": 0, "background": list(self.background)}
        return {
            "n_splats": self.n_splats,
            "n_params": self.n_params,
            "x_range": [round(float(self.means[:, 0].min()), 4), round(float(self.means[:, 0].max()), 4)],
            "y_range": [round(float(self.means[:, 1].min()), 4), round(float(self.means[:, 1].max()), 4)],
            "z_range": [round(float(self.means[:, 2].min()), 4), round(float(self.means[:, 2].max()), 4)],
            "scale_min": round(float(self.scales.min()), 5),
            "scale_median": round(float(np.median(self.scales)), 5),
            "scale_max": round(float(self.scales.max()), 5),
            "opacity_mean": round(float(self.opacities.mean()), 4),
            "background": [round(v, 4) for v in self.background],
        }


def scene3d_sha256(scene: SplatScene3D) -> str:
    h = hashlib.sha256()
    h.update(scene.to_array().tobytes())
    h.update(np.asarray(scene.background, dtype=np.float32).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SplatDiff3D:
    """Compact parameter diff between two 3DGS scenes."""

    n_before: int
    n_after: int
    n_added: int
    n_removed: int
    n_params_before: int
    n_params_after: int
    n_params_changed: int
    pct_params_changed: float
    max_abs_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_before": self.n_before,
            "n_after": self.n_after,
            "n_added": self.n_added,
            "n_removed": self.n_removed,
            "n_params_before": self.n_params_before,
            "n_params_after": self.n_params_after,
            "n_params_changed": self.n_params_changed,
            "pct_params_changed": round(self.pct_params_changed, 3),
            "max_abs_delta": round(self.max_abs_delta, 5),
        }


def compute_splat3d_diff(before: SplatScene3D, after: SplatScene3D, tol: float = 1e-5) -> SplatDiff3D:
    """Compute parameter-level diff between two 3DGS scenes."""
    a = before.to_array()
    b = after.to_array()
    n_b, n_a = before.n_splats, after.n_splats
    p_b, p_a = before.n_params, after.n_params
    if n_b == n_a:
        diff = np.abs(b - a)
        changed = int(np.sum(diff > tol))
        max_d = float(np.max(diff)) if diff.size else 0.0
        n_add, n_rem = 0, 0
    else:
        # Order-independent row matching up to L_inf tol via 3D-mean cKDTree (O(N log N))
        matched_a = 0
        if n_b > 0 and n_a > 0:
            used_b = np.zeros(n_b, dtype=bool)
            tree = cKDTree(a[:, :3])
            radius = max(2.0 * tol, 1e-5)
            cand_lists = tree.query_ball_point(b[:, :3], r=radius, p=np.inf)
            for row, cands in zip(b, cand_lists, strict=True):
                if not cands:
                    continue
                best_j = -1
                best_d = tol + 1.0
                for j in cands:
                    if used_b[j]:
                        continue
                    d = float(np.max(np.abs(a[j] - row)))
                    if d <= tol and d < best_d:
                        best_d = d
                        best_j = j
                if best_j >= 0:
                    used_b[best_j] = True
                    matched_a += 1
        n_rem = n_b - matched_a
        n_add = n_a - matched_a
        changed = (n_rem + n_add) * 14
        max_d = 1.0
    bg_diff = np.abs(
        np.asarray(after.background, dtype=np.float32) - np.asarray(before.background, dtype=np.float32)
    )
    bg_changed = int(np.sum(bg_diff > tol))
    bg_max = float(np.max(bg_diff)) if bg_diff.size else 0.0
    changed += bg_changed
    max_d = max(max_d, bg_max)
    denom = max(p_b, p_a, 1) + 3
    return SplatDiff3D(
        n_before=n_b,
        n_after=n_a,
        n_added=n_add,
        n_removed=n_rem,
        n_params_before=p_b,
        n_params_after=p_a,
        n_params_changed=changed,
        pct_params_changed=min(100.0, 100.0 * changed / denom),
        max_abs_delta=max_d,
    )


def rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    """Convert a `(3, 3)` proper rotation matrix to canonical unit `(w, x, y, z)` quaternion."""
    r = np.asarray(r, dtype=np.float64)
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = 0.5 / math.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return normalize_quats(np.array([w, x, y, z], dtype=np.float32))


def load_splat_binary(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read standard antimatter15 32-byte `.splat` binary into `(pos, scale, quats, opacities, colors)`."""
    raw = Path(path).read_bytes()
    if len(raw) % 32 != 0:
        raise ValueError(f"Invalid .splat file size {len(raw)} (not divisible by 32)")
    dt = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    arr = np.frombuffer(raw, dtype=dt)
    pos = arr["pos"].astype(np.float32).copy()
    scale = arr["scale"].astype(np.float32).copy()
    rgba = arr["rgba"].astype(np.float32) / 255.0
    rot = (arr["rot"].astype(np.float32) - 128.0) / 128.0
    norms = np.linalg.norm(rot, axis=1, keepdims=True)
    rot_safe = np.where(norms > 1e-4, rot, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    quats = normalize_quats(rot_safe)
    return pos, scale, quats, rgba[:, 3].copy(), rgba[:, :3].copy()

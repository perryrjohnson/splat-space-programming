"""Canonical 2D Gaussian Splat scene representation.

Every splat is parameterized by 9 floats:
    [x, y, sx, sy, theta, opacity, r, g, b]

Coordinate convention:
    x in [-1, 1] (left to right), y in [-1, 1] (top to bottom).
Compositing convention:
    Front-to-back alpha blending (index 0 is frontmost, index N-1 is backmost).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SplatScene2D:
    """Explicit 2D Gaussian Splat scene stored as typed NumPy arrays."""

    means: np.ndarray  # (N, 2) float32
    scales: np.ndarray  # (N, 2) float32, strictly > 0
    rotations: np.ndarray  # (N,) float32, radians
    opacities: np.ndarray  # (N,) float32, in [0, 1]
    colors: np.ndarray  # (N, 3) float32, in [0, 1]
    background: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means, dtype=np.float32)
        self.scales = np.asarray(self.scales, dtype=np.float32)
        self.rotations = np.asarray(self.rotations, dtype=np.float32)
        self.opacities = np.asarray(self.opacities, dtype=np.float32)
        self.colors = np.asarray(self.colors, dtype=np.float32)
        self.background = (
            float(self.background[0]),
            float(self.background[1]),
            float(self.background[2]),
        )
        self.validate()

    @property
    def n_splats(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_params(self) -> int:
        return self.n_splats * 9

    def validate(self) -> None:
        """Validate tensor shapes, finiteness, and physical bounds."""
        if self.means.ndim != 2 or self.means.shape[1] != 2:
            raise ValueError(f"means must have shape (N, 2), got {self.means.shape}")
        n = self.means.shape[0]
        if self.scales.shape != (n, 2):
            raise ValueError(f"scales must have shape ({n}, 2), got {self.scales.shape}")
        if self.rotations.shape != (n,):
            raise ValueError(f"rotations must have shape ({n},), got {self.rotations.shape}")
        if self.opacities.shape != (n,):
            raise ValueError(f"opacities must have shape ({n},), got {self.opacities.shape}")
        if self.colors.shape != (n, 3):
            raise ValueError(f"colors must have shape ({n}, 3), got {self.colors.shape}")

        for name, arr in (
            ("means", self.means),
            ("scales", self.scales),
            ("rotations", self.rotations),
            ("opacities", self.opacities),
            ("colors", self.colors),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or Inf values")

        if n > 0:
            if np.any(self.scales <= 0.0):
                raise ValueError("scales must be strictly positive")
            if np.any(self.opacities < 0.0) or np.any(self.opacities > 1.0):
                raise ValueError("opacities must be in [0, 1]")
            if np.any(self.colors < 0.0) or np.any(self.colors > 1.0):
                raise ValueError("colors must be in [0, 1]")

        if any(not np.isfinite(c) or c < 0.0 or c > 1.0 for c in self.background):
            raise ValueError(
                f"background RGB values must be finite in [0, 1], got {self.background}"
            )

    def copy(self) -> SplatScene2D:
        return SplatScene2D(
            means=self.means.copy(),
            scales=self.scales.copy(),
            rotations=self.rotations.copy(),
            opacities=self.opacities.copy(),
            colors=self.colors.copy(),
            background=self.background,
        )

    @classmethod
    def empty(cls, background: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> SplatScene2D:
        return cls(
            means=np.zeros((0, 2), dtype=np.float32),
            scales=np.zeros((0, 2), dtype=np.float32),
            rotations=np.zeros((0,), dtype=np.float32),
            opacities=np.zeros((0,), dtype=np.float32),
            colors=np.zeros((0, 3), dtype=np.float32),
            background=background,
        )

    def to_array(self) -> np.ndarray:
        """Pack into an (N, 9) float32 table: [x, y, sx, sy, theta, opacity, r, g, b]."""
        if self.n_splats == 0:
            return np.zeros((0, 9), dtype=np.float32)
        return np.column_stack(
            [
                self.means,
                self.scales,
                self.rotations[:, None],
                self.opacities[:, None],
                self.colors,
            ]
        ).astype(np.float32, copy=False)

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> SplatScene2D:
        """Unpack from an (N, 9) array: [x, y, sx, sy, theta, opacity, r, g, b]."""
        data = np.asarray(arr, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 9:
            raise ValueError(f"Expected array of shape (N, 9), got {data.shape}")
        return cls(
            means=data[:, 0:2].copy(),
            scales=data[:, 2:4].copy(),
            rotations=data[:, 4].copy(),
            opacities=data[:, 5].copy(),
            colors=data[:, 6:9].copy(),
            background=background,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "means": self.means.copy(),
            "scales": self.scales.copy(),
            "rotations": self.rotations.copy(),
            "opacities": self.opacities.copy(),
            "colors": self.colors.copy(),
            "background": np.asarray(self.background, dtype=np.float32),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SplatScene2D:
        bg = payload.get("background", (1.0, 1.0, 1.0))
        return cls(
            means=np.asarray(payload["means"], dtype=np.float32),
            scales=np.asarray(payload["scales"], dtype=np.float32),
            rotations=np.asarray(payload["rotations"], dtype=np.float32),
            opacities=np.asarray(payload["opacities"], dtype=np.float32),
            colors=np.asarray(payload["colors"], dtype=np.float32),
            background=(float(bg[0]), float(bg[1]), float(bg[2])),
        )

    def save_npz(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **self.to_dict())
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> SplatScene2D:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls.from_dict({k: data[k] for k in data.files})

    def subset(self, mask_or_indices: np.ndarray) -> SplatScene2D:
        """Return a new scene containing only the selected splats."""
        return SplatScene2D(
            means=self.means[mask_or_indices].copy(),
            scales=self.scales[mask_or_indices].copy(),
            rotations=self.rotations[mask_or_indices].copy(),
            opacities=self.opacities[mask_or_indices].copy(),
            colors=self.colors[mask_or_indices].copy(),
            background=self.background,
        )

    def summary(self) -> dict[str, Any]:
        """Return compact descriptive statistics suitable for prompts and logs."""
        if self.n_splats == 0:
            return {"n_splats": 0, "n_params": 0, "background": list(self.background)}
        aspect = np.maximum(self.scales[:, 0], self.scales[:, 1]) / np.minimum(
            self.scales[:, 0], self.scales[:, 1]
        )
        return {
            "n_splats": self.n_splats,
            "n_params": self.n_params,
            "background": [round(c, 4) for c in self.background],
            "x_range": [
                round(float(self.means[:, 0].min()), 4),
                round(float(self.means[:, 0].max()), 4),
            ],
            "y_range": [
                round(float(self.means[:, 1].min()), 4),
                round(float(self.means[:, 1].max()), 4),
            ],
            "scale_min": round(float(self.scales.min()), 5),
            "scale_median": round(float(np.median(self.scales)), 5),
            "scale_max": round(float(self.scales.max()), 5),
            "max_aspect_ratio": round(float(aspect.max()), 3),
            "opacity_mean": round(float(self.opacities.mean()), 4),
            "opacity_quantiles": [
                round(float(q), 4)
                for q in np.quantile(self.opacities, [0.05, 0.25, 0.5, 0.75, 0.95])
            ],
        }

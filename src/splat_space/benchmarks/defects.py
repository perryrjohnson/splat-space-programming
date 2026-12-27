"""Deterministic defect injectors and invariance transforms for 2DGS benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from splat_space.gs2d.scene import SplatScene2D


@dataclass(frozen=True)
class CorruptedBenchmark:
    """A corrupted 2DGS benchmark instance paired with its hidden ground truth."""

    defect_type: str
    severity: str
    seed: int
    corrupted_scene: SplatScene2D
    clean_scene: SplatScene2D
    defect_mask: np.ndarray  # boolean mask over corrupted_scene.n_splats
    metadata: dict[str, Any]


def _interleave_foreground_splats(
    base: SplatScene2D,
    injected: SplatScene2D,
    rng: np.random.Generator,
    *,
    front_fraction: float = 0.45,
) -> tuple[SplatScene2D, np.ndarray]:
    """Interleave injected splats randomly inside the front portion of the depth stack.

    Preserves the exact relative order of `base` splats (so `corrupted.subset(~mask)`
    recovers `base` bit-for-bit) while eliminating the `0..K-1` contiguous index-prefix
    shortcut.
    """
    n_base = base.n_splats
    k = injected.n_splats
    total = n_base + k
    if k == 0:
        return base.copy(), np.zeros(n_base, dtype=bool)

    front_span = min(total, max(k, round(total * front_fraction) + k))
    insert_positions = np.sort(rng.choice(front_span, size=k, replace=False))
    mask = np.zeros(total, dtype=bool)
    mask[insert_positions] = True

    def _merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.empty((total, *a.shape[1:]), dtype=a.dtype)
        out[mask] = b
        out[~mask] = a
        return out

    combined = SplatScene2D(
        means=_merge(base.means, injected.means),
        scales=_merge(base.scales, injected.scales),
        rotations=_merge(base.rotations, injected.rotations),
        opacities=_merge(base.opacities, injected.opacities),
        colors=_merge(base.colors, injected.colors),
        background=base.background,
    )
    return combined, mask


def inject_clean_control(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
) -> CorruptedBenchmark:
    """Negative control with 0 injected defects to measure false-positive over-editing."""
    return CorruptedBenchmark(
        defect_type="clean_control",
        severity=severity,
        seed=seed,
        corrupted_scene=clean_scene.copy(),
        clean_scene=clean_scene.copy(),
        defect_mask=np.zeros(clean_scene.n_splats, dtype=bool),
        metadata={"n_injected": 0},
    )


def inject_floaters(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
) -> CorruptedBenchmark:
    """Inject foreground hazy cloud 'floaters' interleaved into the front depth stack."""
    counts = {"mild": 5, "medium": 10, "severe": 18}
    if severity not in counts:
        raise ValueError(f"severity must be one of {tuple(counts)}, got '{severity}'")
    k = counts[severity]
    rng = np.random.default_rng(seed)

    means = rng.uniform(-0.78, 0.78, size=(k, 2)).astype(np.float32)
    base_scale = rng.uniform(0.16, 0.30, size=(k, 1))
    jitter = rng.uniform(0.82, 1.22, size=(k, 2))
    scales = (base_scale * jitter).astype(np.float32)
    rotations = rng.uniform(-np.pi, np.pi, size=(k,)).astype(np.float32)
    opacities = rng.uniform(0.55, 0.85, size=(k,)).astype(np.float32)
    gray = rng.uniform(0.62, 0.92, size=(k, 1))
    tint = rng.uniform(-0.08, 0.08, size=(k, 3))
    colors = np.clip(gray + tint, 0.0, 1.0).astype(np.float32)

    injected = SplatScene2D(
        means=means,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        colors=colors,
        background=clean_scene.background,
    )
    corrupted, mask = _interleave_foreground_splats(clean_scene, injected, rng, front_fraction=0.75)
    return CorruptedBenchmark(
        defect_type="floaters",
        severity=severity,
        seed=seed,
        corrupted_scene=corrupted,
        clean_scene=clean_scene.copy(),
        defect_mask=mask,
        metadata={"n_injected": k, "interleaved": True},
    )


def inject_glare_needles(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
) -> CorruptedBenchmark:
    """Inject extreme high-aspect-ratio stretched 'needle/glare' spike artifacts."""
    counts = {"mild": 6, "medium": 12, "severe": 20}
    if severity not in counts:
        raise ValueError(f"severity must be one of {tuple(counts)}, got '{severity}'")
    k = counts[severity]
    rng = np.random.default_rng(seed)

    means = rng.uniform(-0.75, 0.75, size=(k, 2)).astype(np.float32)
    major = rng.uniform(0.32, 0.65, size=(k,))
    minor = rng.uniform(0.012, 0.026, size=(k,))
    swap = rng.random(k) > 0.5
    sx = np.where(swap, minor, major)
    sy = np.where(swap, major, minor)
    scales = np.stack([sx, sy], axis=1).astype(np.float32)
    rotations = rng.uniform(-np.pi, np.pi, size=(k,)).astype(np.float32)
    opacities = rng.uniform(0.75, 0.96, size=(k,)).astype(np.float32)
    colors = np.stack(
        [
            rng.uniform(0.85, 1.0, size=k),
            rng.uniform(0.90, 1.0, size=k),
            rng.uniform(0.92, 1.0, size=k),
        ],
        axis=1,
    ).astype(np.float32)

    injected = SplatScene2D(
        means=means,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        colors=colors,
        background=clean_scene.background,
    )
    corrupted, mask = _interleave_foreground_splats(clean_scene, injected, rng, front_fraction=0.75)
    return CorruptedBenchmark(
        defect_type="glare_needles",
        severity=severity,
        seed=seed,
        corrupted_scene=corrupted,
        clean_scene=clean_scene.copy(),
        defect_mask=mask,
        metadata={
            "n_injected": k,
            "min_aspect_ratio": float(np.min(major / minor)),
            "interleaved": True,
        },
    )


def inject_color_smear(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
) -> CorruptedBenchmark:
    """Corrupt the RGB channels of a spatially localized cluster with a seeded smear tint.

    Varies the smear hue deterministically from `seed` (avoiding a single global magenta
    shortcut) while staying visibly distinct from the anchor's local RGB.
    """
    fractions = {"mild": 0.08, "medium": 0.15, "severe": 0.25}
    if severity not in fractions:
        raise ValueError(f"severity must be one of {tuple(fractions)}, got '{severity}'")
    rng = np.random.default_rng(seed)

    corrupted = clean_scene.copy()
    n = corrupted.n_splats
    if n == 0:
        return CorruptedBenchmark(
            defect_type="color_smear",
            severity=severity,
            seed=seed,
            corrupted_scene=corrupted,
            clean_scene=clean_scene.copy(),
            defect_mask=np.zeros(0, dtype=bool),
            metadata={"n_corrupted": 0},
        )

    k = max(1, round(n * fractions[severity]))
    anchor_idx = int(rng.integers(0, n))
    anchor = corrupted.means[anchor_idx]
    dists = np.linalg.norm(corrupted.means - anchor[None, :], axis=1)
    target_idx = np.argsort(dists)[:k]

    # Pick a seeded palette smear color strongly contrasting with the local cluster mean
    local_mean = np.mean(corrupted.colors[target_idx], axis=0)
    palette = np.array(
        [
            [0.92, 0.14, 0.78],
            [0.12, 0.86, 0.82],
            [0.95, 0.56, 0.08],
            [0.58, 0.16, 0.90],
            [0.86, 0.88, 0.10],
            [0.14, 0.78, 0.28],
        ],
        dtype=np.float32,
    )
    pal_dists = np.linalg.norm(palette - local_mean[None, :], axis=1)
    valid = np.flatnonzero(pal_dists >= 0.45)
    chosen_idx = int(rng.choice(valid)) if len(valid) > 0 else int(np.argmax(pal_dists))
    smear_rgb = palette[chosen_idx]

    # Blend 75% toward a spatially varying smear hue + 25% original color so the smear is
    # visually obvious but breaks blind fixed-radius tight RGB cluster shortcuts.
    rel = corrupted.means[target_idx] - anchor[None, :]
    grad = np.clip(rel[:, 0:1] * 0.25 - rel[:, 1:2] * 0.20, -0.14, 0.14).astype(np.float32)
    jitter = rng.uniform(-0.10, 0.10, size=(k, 3)).astype(np.float32)
    target_smear = np.clip(smear_rgb[None, :] + grad + jitter, 0.0, 1.0)
    corrupted.colors[target_idx] = np.clip(
        0.75 * target_smear + 0.25 * corrupted.colors[target_idx],
        0.0,
        1.0,
    ).astype(np.float32)
    mask = np.zeros(n, dtype=bool)
    mask[target_idx] = True
    return CorruptedBenchmark(
        defect_type="color_smear",
        severity=severity,
        seed=seed,
        corrupted_scene=corrupted,
        clean_scene=clean_scene.copy(),
        defect_mask=mask,
        metadata={
            "n_corrupted": k,
            "anchor": [float(anchor[0]), float(anchor[1])],
            "smear_rgb": [round(float(c), 3) for c in smear_rgb],
        },
    )


def inject_mixed_artifacts(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
) -> CorruptedBenchmark:
    """Inject both foreground floaters and specular glare needles (interleaved)."""
    floater_bm = inject_floaters(clean_scene, seed=seed, severity=severity)
    needle_bm = inject_glare_needles(
        floater_bm.corrupted_scene, seed=seed + 1009, severity=severity
    )
    # Propagate floater mask through needle interleaving
    combined_mask = needle_bm.defect_mask.copy()
    combined_mask[~needle_bm.defect_mask] = floater_bm.defect_mask
    return CorruptedBenchmark(
        defect_type="mixed_artifacts",
        severity=severity,
        seed=seed,
        corrupted_scene=needle_bm.corrupted_scene,
        clean_scene=clean_scene.copy(),
        defect_mask=combined_mask,
        metadata={
            "n_floaters": int(floater_bm.metadata["n_injected"]),
            "n_needles": int(needle_bm.metadata["n_injected"]),
            "interleaved": True,
        },
    )


def inject_in_distribution_floaters(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
    *,
    count: int | None = None,
) -> CorruptedBenchmark:
    """Inject contextual camouflage floaters matching the clean scene's real distribution.

    Scales, opacities, and RGB colors are all sampled from *real* splats in the scene,
    but placed at spatially incongruous locations (where the local scene color differs
    from the borrowed color) and interleaved randomly into the front depth stack.
    Neither index slicing, scale/opacity/aspect filters, nor global RGB clustering can
    reliably separate them—requiring spatial-neighborhood or visual reasoning.
    """
    counts = {"mild": 6, "medium": 12, "severe": 20}
    if severity not in counts:
        raise ValueError(f"severity must be one of {tuple(counts)}, got '{severity}'")
    k = int(count) if count is not None else counts[severity]
    rng = np.random.default_rng(seed)

    if clean_scene.n_splats >= 6:
        # Sample (sx, sy, opacity) JOINTLY from real clean splats to preserve true scene
        # anisotropy and defeat independent marginal quantile / round-blob shortcuts.
        eligible = np.flatnonzero(
            (clean_scene.opacities >= 0.45)
            & (np.max(clean_scene.scales, axis=1) >= 0.04)
            & (np.max(clean_scene.scales, axis=1) <= 0.35)
        )
        if len(eligible) < 3:
            eligible = np.arange(clean_scene.n_splats)
        donor_geom_idx = rng.choice(eligible, size=k, replace=True)
        scales = np.clip(
            clean_scene.scales[donor_geom_idx]
            * rng.uniform(0.92, 1.08, size=(k, 2)).astype(np.float32),
            0.01,
            0.40,
        )
        opacities = np.clip(
            clean_scene.opacities[donor_geom_idx]
            + rng.uniform(-0.04, 0.04, size=(k,)).astype(np.float32),
            0.45,
            0.96,
        )
        s_lo = np.quantile(scales, 0.25, axis=0)
        s_hi = np.quantile(scales, 0.75, axis=0)
        o_lo, o_hi = float(np.min(opacities)), float(np.max(opacities))
    else:
        s_lo = np.array([0.07, 0.07], dtype=np.float32)
        s_hi = np.array([0.13, 0.13], dtype=np.float32)
        o_lo, o_hi = 0.65, 0.85
        scales = rng.uniform(s_lo, s_hi, size=(k, 2)).astype(np.float32)
        opacities = rng.uniform(o_lo, o_hi, size=(k,)).astype(np.float32)

    means = rng.uniform(-0.75, 0.75, size=(k, 2)).astype(np.float32)
    if clean_scene.n_splats >= 6:
        # Match the clean scene's orientation distribution (+ small jitter) so blind
        # off-axis rotation filters (e.g. |sin(2*theta)| > 0.3) cannot isolate floaters.
        rotations = (
            (
                clean_scene.rotations[donor_geom_idx]
                + rng.uniform(-0.12, 0.12, size=(k,)).astype(np.float32)
                + np.pi
            )
            % (2.0 * np.pi)
            - np.pi
        ).astype(np.float32)
    else:
        rotations = rng.uniform(-np.pi, np.pi, size=(k,)).astype(np.float32)

    # Borrow real scene colors from clean splats that contrast with the local position
    colors = np.empty((k, 3), dtype=np.float32)
    bg = np.asarray(clean_scene.background, dtype=np.float32)
    if clean_scene.n_splats >= 6:
        for i in range(k):
            d_pos = np.linalg.norm(clean_scene.means - means[i : i + 1], axis=1)
            nearest_idx = int(np.argmin(d_pos))
            local_col = clean_scene.colors[nearest_idx] if d_pos[nearest_idx] < 0.25 else bg
            col_dists = np.linalg.norm(clean_scene.colors - local_col[None, :], axis=1)
            top_candidates = np.argsort(col_dists)[max(0, clean_scene.n_splats // 2) :]
            donor = int(rng.choice(top_candidates))
            colors[i] = np.clip(
                clean_scene.colors[donor] + rng.uniform(-0.04, 0.04, size=(3,)).astype(np.float32),
                0.0,
                1.0,
            )
    else:
        anti_bg = np.clip(1.0 - bg, 0.15, 0.92)
        colors = np.clip(
            anti_bg[None, :] + rng.uniform(-0.12, 0.12, size=(k, 3)).astype(np.float32),
            0.0,
            1.0,
        )

    injected = SplatScene2D(
        means=means,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        colors=colors,
        background=clean_scene.background,
    )
    corrupted, mask = _interleave_foreground_splats(clean_scene, injected, rng, front_fraction=0.75)
    return CorruptedBenchmark(
        defect_type="hard_floaters",
        severity=severity,
        seed=seed,
        corrupted_scene=corrupted,
        clean_scene=clean_scene.copy(),
        defect_mask=mask,
        metadata={
            "n_injected": k,
            "scale_iqr": [s_lo.tolist(), s_hi.tolist()],
            "opacity_iqr": [round(o_lo, 4), round(o_hi, 4)],
            "interleaved": True,
            "contextual_scene_colors": clean_scene.n_splats >= 6,
        },
    )


def inject_semantic_intruder(
    clean_scene: SplatScene2D,
    seed: int = 0,
    severity: str = "medium",
    *,
    donor_scene: SplatScene2D | None = None,
    count: int | None = None,
) -> CorruptedBenchmark:
    """Inject a coherent cluster of real splats transplanted into a semantically wrong place.

    Inspired by the 'red car in the river' test: every splat in the injected cluster has
    genuine fitted geometry and real palette colors, with scale/rotation/color jitter to
    prevent blind clone-stamp detection (`np.allclose` duplicate matching).
    """
    counts = {"mild": 5, "medium": 8, "severe": 12}
    if severity not in counts:
        raise ValueError(f"severity must be one of {tuple(counts)}, got '{severity}'")
    k_base = int(count) if count is not None else counts[severity]
    k = min(k_base, max(1, (donor_scene or clean_scene).n_splats // 3))
    rng = np.random.default_rng(seed)
    source = donor_scene if donor_scene is not None else clean_scene

    # Select a tight coherent spatial cluster from the source scene
    bg = np.asarray(clean_scene.background, dtype=np.float32)
    src_bg_dist = np.linalg.norm(source.colors - bg[None, :], axis=1)
    fg_candidates = np.argsort(src_bg_dist)[max(0, source.n_splats // 2) :]
    src_anchor = int(rng.choice(fg_candidates))
    src_dists = np.linalg.norm(source.means - source.means[src_anchor : src_anchor + 1], axis=1)
    cluster_idx = np.argsort(src_dists)[:k]

    cluster_means = source.means[cluster_idx].copy()
    cluster_center = np.mean(cluster_means, axis=0)
    cluster_color = np.mean(source.colors[cluster_idx], axis=0)

    # Transplant cluster to a distant, color-contrasting INTERIOR region of `clean_scene`.
    # Never hard-clip coordinates onto a constant box boundary (which would leak exact
    # |x| == C or |y| == C signatures to blind tensor filters).
    offsets = cluster_means - cluster_center[None, :]
    max_off = float(np.max(np.abs(offsets))) if len(offsets) else 0.0
    if max_off > 0.22:
        offsets = offsets * (0.22 / max_off)
    margin = float(np.max(np.abs(offsets))) if len(offsets) else 0.0
    bound = max(0.25, 0.78 - margin)

    interior_mask = (np.abs(clean_scene.means[:, 0]) <= bound) & (np.abs(clean_scene.means[:, 1]) <= bound)
    cand_indices = np.where(interior_mask)[0]
    if len(cand_indices) == 0:
        cand_indices = np.arange(clean_scene.n_splats)

    pos_dists = np.linalg.norm(clean_scene.means[cand_indices] - cluster_center[None, :], axis=1)
    col_dists = np.linalg.norm(clean_scene.colors[cand_indices] - cluster_color[None, :], axis=1)
    score = pos_dists + 1.2 * col_dists
    best_cand = int(cand_indices[int(np.argmax(score))])
    dest_anchor = np.clip(clean_scene.means[best_cand].copy(), -bound, bound)
    # Add tiny anchor jitter so transplanted cluster never sits on an exact grid value
    dest_anchor = np.clip(
        dest_anchor + rng.uniform(-0.02, 0.02, size=(2,)).astype(np.float32),
        -bound,
        bound,
    )
    shifted_means = offsets + dest_anchor[None, :]

    # Apply small per-splat geometric & color jitter so blind clone-stamp matching fails
    j_scales = np.clip(
        source.scales[cluster_idx] * rng.uniform(0.88, 1.12, size=(k, 2)).astype(np.float32),
        0.01,
        0.45,
    )
    j_rot = (
        (source.rotations[cluster_idx] + rng.uniform(-0.35, 0.35, size=(k,)).astype(np.float32) + np.pi)
        % (2.0 * np.pi)
        - np.pi
    ).astype(np.float32)
    j_col = np.clip(
        source.colors[cluster_idx] + rng.uniform(-0.04, 0.04, size=(k, 3)).astype(np.float32),
        0.0,
        1.0,
    )
    j_op = np.clip(
        np.maximum(source.opacities[cluster_idx], 0.72)
        + rng.uniform(-0.04, 0.04, size=(k,)).astype(np.float32),
        0.65,
        0.96,
    )

    injected = SplatScene2D(
        means=shifted_means.astype(np.float32),
        scales=j_scales,
        rotations=j_rot,
        opacities=j_op,
        colors=j_col,
        background=clean_scene.background,
    )
    corrupted, mask = _interleave_foreground_splats(clean_scene, injected, rng, front_fraction=0.70)
    return CorruptedBenchmark(
        defect_type="semantic_intruder",
        severity=severity,
        seed=seed,
        corrupted_scene=corrupted,
        clean_scene=clean_scene.copy(),
        defect_mask=mask,
        metadata={
            "n_injected": int(k),
            "dest_center": [round(float(dest_anchor[0]), 3), round(float(dest_anchor[1]), 3)],
            "interleaved": True,
        },
    )


def apply_gauge_symmetry_transform(
    scene: SplatScene2D,
    seed: int = 0,
) -> SplatScene2D:
    """Apply exact pixel-invariant 2D Gaussian parameter reparameterizations.

    Randomly applies `theta -> theta + pi` and `(sx, sy, theta) -> (sy, sx, theta + pi/2)`.
    Produces the exact same rendered RGB image (up to float32 rounding) with different
    numerical parameters—useful to test whether an LLM understands the scene vs brittle numbers.
    """
    rng = np.random.default_rng(seed)
    out = scene.copy()
    n = out.n_splats
    if n == 0:
        return out

    # Swap axes + rotate by pi/2 on ~50% of splats
    swap_mask = rng.random(n) < 0.5
    if np.any(swap_mask):
        sx = out.scales[swap_mask, 0].copy()
        sy = out.scales[swap_mask, 1].copy()
        out.scales[swap_mask, 0] = sy
        out.scales[swap_mask, 1] = sx
        out.rotations[swap_mask] = out.rotations[swap_mask] + np.float32(np.pi / 2.0)

    # Flip orientation by pi on ~50% of splats
    flip_mask = rng.random(n) < 0.5
    if np.any(flip_mask):
        out.rotations[flip_mask] = out.rotations[flip_mask] + np.float32(np.pi)

    # Wrap cleanly into [-pi, pi]
    out.rotations = (((out.rotations + np.pi) % (2.0 * np.pi)) - np.pi).astype(np.float32)
    return out

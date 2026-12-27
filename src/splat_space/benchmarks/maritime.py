"""Real-Satellite Port 2DGS Tasks, Scorers, and Baselines.

Built on ~1.27 m/px (~650 m over 512 px) US Government public-domain USDA FSA NAIP aerial
orthoimagery via USGS The National Map for Port of Long Beach (Pier T & Pier J), fitted offline
to 4,500-splat 512x512 2D Gaussian Splat scenes (`data/m4_ports/`).

Five audit-hardened benchmark tasks (`M4_SCORER_VERSION = "m4_v3_audited"`):
1. `pier_t_berth_feeder_vessel`: Rigid non-axis-aligned (-58 deg) rotation & berthing parallel to
   the Pier T East seawall — graded on render-space old-zone clearance, masked local silhouette
   PSNR, signed bow-vs-stern heading (defeats 180-deg flip), and background preservation.
2. `pier_j_clear_slip_obstruction`: Surgical removal of a drifted container barge mid-slip on
   Pier J — graded by A* fairway connectivity AND color-agnostic `(pos, scale, rot)` splat
   removal F1 (defeats water-blue recolor stickers!).
3. `pier_t_harbor_route_nav`: Zero-edit spatial route planning on the 100% unmodified real Pier T
   fitted splat scene (`(-0.78, -0.02) -> (+0.80, -0.64)`), where straight-line AND both axis-aligned
   L-shapes collide with the real moored ship/cranes; enforces 6-24 waypoints & stated <=1.25x length cap.
4. `pier_t_harbor_hazard`: Open-ended central-basin inspection on organically MPS-fitted
   `long_beach_pier_t_hazard.npz` (exact same `N=4,500` splat count and attribute distributions as
   the paired clean control — zero synthetic opacity/scale/rotation/index tells!).
5. `pier_t_clean_control`: Paired open-ended inspection on the 100% untouched real Pier T scene
   (`N=4,500`), scoped to the central basin away from West mooring lines & NAIP mosaic seam.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.spatial import cKDTree

from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D

M4_SCORER_VERSION = "m4_v3_audited"
DEFAULT_M4_DATA_DIR = Path("data/m4_ports")
DEFAULT_M4_RAW_DIR = Path("data/m4_ports_raw")


def _build_feeder_vessel_splats(
    *,
    center_xy: tuple[float, float],
    heading_deg: float,
    length: float = 0.34,
    beam: float = 0.11,
    rng: np.random.Generator,
    style: str = "feeder",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a satellite-matched feeder vessel / drifted container barge with zero clip markers.

    Hardened per pre-flight audit:
    - Continuous unclipped opacities in [0.64, 0.89] (zero exact-value clip tells!).
    - Natural per-splat orientation jitter (breaks tight single-angle clustering).
    - Asymmetric feeder design (distinct sunlit white aft bridge vs. rust-red forward cargo bay)
      so a 180-deg flip is visually and quantitatively caught!
    - Visible charcoal hull tones (> 0.24 luminance) so no invisible water-colored splats trap agents.
    """
    cx, cy = center_xy
    th = math.radians(heading_deg)
    c, s = math.cos(th), math.sin(th)
    rot_m = np.array([[c, -s], [s, c]], dtype=np.float32)

    pts: list[tuple[float, float]] = []
    scs: list[tuple[float, float]] = []
    rots: list[float] = []
    ops: list[float] = []
    cols: list[tuple[float, float, float]] = []

    def _add(
        lx: float,
        ly: float,
        sx: float,
        sy: float,
        col: tuple[float, float, float],
        op_lo: float,
        op_hi: float,
        rel_rot: float = 0.0,
    ) -> None:
        p = rot_m @ np.array([lx, ly], dtype=np.float32) + np.array([cx, cy], dtype=np.float32)
        p += rng.uniform(-0.0025, 0.0025, size=2).astype(np.float32)
        pts.append((float(p[0]), float(p[1])))
        scs.append(
            (
                float(np.clip(sx * rng.uniform(0.88, 1.14), 0.006, 0.06)),
                float(np.clip(sy * rng.uniform(0.88, 1.14), 0.006, 0.06)),
            )
        )
        # Varied natural orientation (includes perpendicular container-stack splats)
        r = ((th + rel_rot + float(rng.uniform(-0.14, 0.14)) + math.pi) % (2.0 * math.pi)) - math.pi
        rots.append(r)
        # Strictly continuous unclipped opacity draw (zero boundary clipping!)
        ops.append(float(rng.uniform(op_lo, op_hi)))
        rgb = np.clip(np.asarray(col, dtype=np.float32) + rng.uniform(-0.025, 0.025, size=3), 0.05, 0.95)
        cols.append((float(rgb[0]), float(rgb[1]), float(rgb[2])))

    # Front-to-back order: bright aft bridge & containers FIRST (frontmost), hull LAST (backmost)
    if style == "feeder":
        # Distinct bright sunlit white aft bridge superstructure (stern, lx ~ -0.37*L)
        for dy in (-0.22 * beam, 0.0, 0.22 * beam):
            _add(-0.37 * length, dy, 0.044 * length, 0.11 * beam, (0.88, 0.89, 0.87), 0.80, 0.89, rel_rot=math.pi / 2.0)
            _add(-0.31 * length, dy, 0.032 * length, 0.09 * beam, (0.44, 0.46, 0.48), 0.72, 0.83)

    container_palette = [
        (0.66, 0.34, 0.25),  # weathered terracotta
        (0.60, 0.30, 0.23),  # rust container
        (0.36, 0.46, 0.52),  # steel blue
        (0.70, 0.58, 0.34),  # ochre/tan
        (0.38, 0.48, 0.41),  # muted green
        (0.55, 0.55, 0.53),  # weathered grey
    ]
    n_bays = 6 if style == "feeder" else 7
    x_start = -0.22 * length if style == "feeder" else -0.40 * length
    x_end = 0.34 * length if style == "feeder" else 0.40 * length
    for bi, lx in enumerate(np.linspace(x_start, x_end, n_bays)):
        for ri, ly in enumerate((-0.26 * beam, 0.0, 0.26 * beam)):
            # Give feeder bow (bi == n_bays - 1) distinct warm terracotta/ochre (NOT white!) so 180-deg flip is unmistakable
            col = (0.72, 0.36, 0.24) if (style == "feeder" and bi == n_bays - 1) else container_palette[(bi * 3 + ri) % len(container_palette)]
            _add(float(lx), float(ly), 0.038 * length, 0.10 * beam, col, 0.76, 0.87)

    if style == "feeder":
        # Warm rust-grey pointed forecastle bow (clearly darker than white aft bridge!)
        _add(0.42 * length, 0.0, 0.042 * length, 0.15 * beam, (0.52, 0.34, 0.28), 0.76, 0.86)
        _add(0.46 * length, 0.0, 0.028 * length, 0.09 * beam, (0.48, 0.46, 0.44), 0.74, 0.84)

    # Visible weathered steel hull underneath (backmost of vessel splats; no invisible dark-water splats!)
    for lx in np.linspace(-0.43 * length, 0.43 * length, 9):
        taper = 0.65 if abs(lx) > 0.35 * length else 1.0
        _add(float(lx), 0.0, 0.058 * length, 0.28 * beam * taper, (0.31, 0.34, 0.36), 0.78, 0.88)
        _add(float(lx), -0.30 * beam * taper, 0.050 * length, 0.08 * beam, (0.42, 0.45, 0.46), 0.72, 0.84)
        _add(float(lx), +0.30 * beam * taper, 0.050 * length, 0.08 * beam, (0.29, 0.32, 0.34), 0.72, 0.84)

    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(scs, dtype=np.float32),
        np.asarray(rots, dtype=np.float32),
        np.asarray(ops, dtype=np.float32),
        np.asarray(cols, dtype=np.float32),
    )


def _interleave_front_object(
    base: SplatScene2D,
    obj_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rng: np.random.Generator,
    overlap_radius: float = 0.26,
) -> tuple[SplatScene2D, SplatScene2D, np.ndarray]:
    """Interleave object splats before any overlapping base splats and return `(initial, clean_derived, mask)`.

    Anti-shortcut checks:
    - Uses wide `overlap_radius=0.26` so large water splats (scale <= 0.18) never render over the vessel.
    - Returns `clean_derived = initial[~mask]` so deleting the exact object mask reproduces the
      clean reference at exactly 100.0 dB even when overlapping water splats were moved behind.
    """
    o_m, o_s, o_r, o_o, o_c = obj_arrays
    k = len(o_m)

    d = np.linalg.norm(base.means[:, None, :] - o_m[None, :, :], axis=-1).min(axis=1)
    # Include any base splat whose 3*sigma footprint could touch the object
    max_sc = np.max(base.scales, axis=1)
    overlap = d < np.maximum(overlap_radius, 3.0 * max_sc + 0.04)
    overlap_idx = np.where(overlap)[0]

    max_insert = int(overlap_idx.min()) if len(overlap_idx) > 0 else base.n_splats
    if max_insert < k * 4:
        keep_front = np.where(~overlap)[0]
        order = np.concatenate([keep_front, overlap_idx])
        base = SplatScene2D(
            means=base.means[order],
            scales=base.scales[order],
            rotations=base.rotations[order],
            opacities=base.opacities[order],
            colors=base.colors[order],
            background=base.background,
        )
        max_insert = len(keep_front)

    scatter_cap = min(max_insert, max(k * 12, 2400))
    slots = np.sort(rng.choice(scatter_cap + k, size=k, replace=False))
    n_tot = base.n_splats + k
    obj_mask = np.zeros(n_tot, dtype=bool)
    obj_mask[slots] = True
    base_mask = ~obj_mask

    means = np.empty((n_tot, 2), dtype=np.float32)
    scales = np.empty((n_tot, 2), dtype=np.float32)
    rots = np.empty((n_tot,), dtype=np.float32)
    ops = np.empty((n_tot,), dtype=np.float32)
    cols = np.empty((n_tot, 3), dtype=np.float32)

    means[base_mask], scales[base_mask], rots[base_mask], ops[base_mask], cols[base_mask] = (
        base.means,
        base.scales,
        base.rotations,
        base.opacities,
        base.colors,
    )
    means[obj_mask], scales[obj_mask], rots[obj_mask], ops[obj_mask], cols[obj_mask] = (
        o_m,
        o_s,
        o_r,
        o_o,
        o_c,
    )
    initial = SplatScene2D(
        means=means,
        scales=scales,
        rotations=rots,
        opacities=ops,
        colors=cols,
        background=base.background,
    )
    # Derive clean reference directly from initial[~obj_mask] for exact 100 dB consistency.
    clean_derived = SplatScene2D(
        means=means[base_mask].copy(),
        scales=scales[base_mask].copy(),
        rotations=rots[base_mask].copy(),
        opacities=ops[base_mask].copy(),
        colors=cols[base_mask].copy(),
        background=base.background,
    )
    return initial, clean_derived, obj_mask


def _extract_water_mask_from_rgb(rgb: np.ndarray, *, seed_xy_norm: tuple[float, float]) -> np.ndarray:
    """Extract the connected navigable harbor-water boolean mask `(H, W)` from a 512px satellite RGB."""
    h, w, _ = rgb.shape
    raw_water = (rgb.mean(axis=2) < 0.285) & (rgb[:, :, 2] >= rgb[:, :, 0] - 0.015) & (rgb[:, :, 0] < 0.255)
    lbl, _ = label(raw_water)
    sx = int(np.clip(round((seed_xy_norm[0] + 1.0) * 0.5 * (w - 1)), 0, w - 1))
    sy = int(np.clip(round((seed_xy_norm[1] + 1.0) * 0.5 * (h - 1)), 0, h - 1))
    seed_lbl = int(lbl[sy, sx])
    if seed_lbl == 0:
        return np.zeros((h, w), dtype=bool)
    return lbl == seed_lbl


def _astar_2d_water(
    nav_mask: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    grid_size: int = 128,
    clearance_px: int = 3,
) -> tuple[bool, list[tuple[float, float]], float]:
    """8-connected A* shortest path over an eroded navigable water grid."""
    pil_m = Image.fromarray((nav_mask.astype(np.uint8) * 255), mode="L").resize(
        (grid_size, grid_size), Image.Resampling.NEAREST
    )
    gmask = np.asarray(pil_m) > 127
    if clearance_px > 0:
        struct = np.ones((2 * clearance_px + 1, 2 * clearance_px + 1), dtype=bool)
        gmask = binary_erosion(gmask, structure=struct)

    def _to_ij(xy: tuple[float, float]) -> tuple[int, int]:
        j = int(np.clip(round((xy[0] + 1.0) * 0.5 * (grid_size - 1)), 0, grid_size - 1))
        i = int(np.clip(round((xy[1] + 1.0) * 0.5 * (grid_size - 1)), 0, grid_size - 1))
        return i, j

    def _to_xy(ij: tuple[int, int]) -> tuple[float, float]:
        return ((ij[1] + 0.5) / grid_size * 2.0 - 1.0, (ij[0] + 0.5) / grid_size * 2.0 - 1.0)

    si, sj = _to_ij(start_xy)
    gi, gj = _to_ij(goal_xy)
    if not gmask[si, sj] or not gmask[gi, gj]:
        return False, [], float("inf")

    pq: list[tuple[float, float, int, int]] = [(math.hypot(gi - si, gj - sj), 0.0, si, sj)]
    g_score: dict[tuple[int, int], float] = {(si, sj): 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    nbrs = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, -1, 1.4142),
        (1, 1, 1.4142),
    ]

    while pq:
        _, g, i, j = heapq.heappop(pq)
        if (i, j) == (gi, gj):
            path_ij: list[tuple[int, int]] = [(i, j)]
            cur = (i, j)
            while cur in parent:
                cur = parent[cur]
                path_ij.append(cur)
            path_ij.reverse()
            pts = [_to_xy(rc) for rc in path_ij]
            length = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1))
            return True, pts, length
        if g > g_score.get((i, j), float("inf")) + 1e-6:
            continue
        for di, dj, step_c in nbrs:
            ni, nj = i + di, j + dj
            if 0 <= ni < grid_size and 0 <= nj < grid_size and gmask[ni, nj]:
                ng = g + step_c
                if ng < g_score.get((ni, nj), float("inf")):
                    g_score[(ni, nj)] = ng
                    parent[(ni, nj)] = (i, j)
                    heapq.heappush(pq, (ng + math.hypot(gi - ni, gj - nj), ng, ni, nj))
    return False, [], float("inf")


def _rigid_transform_vessel(
    scene: SplatScene2D,
    vessel_mask: np.ndarray,
    *,
    delta_deg: float,
    target_xy: tuple[float, float],
) -> SplatScene2D:
    """Apply exact rigid SE(2) rotation (`delta_deg` CW in image coords) + translation in place."""
    m = scene.means.copy()
    r = scene.rotations.copy()
    c_xy = m[vessel_mask].mean(axis=0)
    th = math.radians(delta_deg)
    ct, st = math.cos(th), math.sin(th)
    rot_m = np.array([[ct, -st], [st, ct]], dtype=np.float32)
    m[vessel_mask] = (m[vessel_mask] - c_xy) @ rot_m.T + np.asarray(target_xy, dtype=np.float32)
    r[vessel_mask] = ((r[vessel_mask] + th + math.pi) % (2.0 * math.pi)) - math.pi
    return SplatScene2D(
        means=m,
        scales=scene.scales.copy(),
        rotations=r,
        opacities=scene.opacities.copy(),
        colors=scene.colors.copy(),
        background=scene.background,
    )


def _scene_arrays_unchanged(a: SplatScene2D, b: SplatScene2D) -> bool:
    """Verify all 5 splat arrays are identical (including scales, rotations, and opacities)."""
    return (
        a.n_splats == b.n_splats
        and np.allclose(a.means, b.means, atol=1e-6)
        and np.allclose(a.scales, b.scales, atol=1e-6)
        and np.allclose(a.rotations, b.rotations, atol=1e-6)
        and np.allclose(a.opacities, b.opacities, atol=1e-6)
        and np.allclose(a.colors, b.colors, atol=1e-6)
    )


def build_all_m4_tasks(
    *,
    data_dir: Path = DEFAULT_M4_DATA_DIR,
    raw_dir: Path = DEFAULT_M4_RAW_DIR,
    seed_base: int = 401,
) -> list[dict[str, Any]]:
    """Build all 5 audit-hardened real-satellite port 2DGS tasks."""
    pier_t = SplatScene2D.load_npz(data_dir / "long_beach_pier_t.npz")
    pier_j = SplatScene2D.load_npz(data_dir / "long_beach_pier_j.npz")
    pier_j_haz = SplatScene2D.load_npz(data_dir / "long_beach_pier_j_hazard.npz")
    pj_haz_mask_512 = np.asarray(
        Image.open(data_dir / "long_beach_pier_j_hazard_mask.png").convert("L"),
        dtype=np.uint8,
    ) > 127
    pier_t_haz = SplatScene2D.load_npz(data_dir / "long_beach_pier_t_hazard.npz")
    haz_mask_512 = np.asarray(
        Image.open(data_dir / "long_beach_pier_t_hazard_mask.png").convert("L"),
        dtype=np.uint8,
    ) > 127

    tasks: list[dict[str, Any]] = []

    # 1. Task 1: Tug-Assisted Vessel Berthing on Real Pier T (Rigid -58 deg + East berth)
    rng1 = np.random.default_rng(seed_base)
    vessel1 = _build_feeder_vessel_splats(
        center_xy=(-0.34, 0.46),
        heading_deg=40.0,
        length=0.34,
        beam=0.11,
        rng=rng1,
        style="feeder",
    )
    init1, clean1, mask1 = _interleave_front_object(pier_t, vessel1, rng1)
    # Move target berth slightly closer to East quay & away from crane boom: (+0.72, -0.52)
    ref1 = _rigid_transform_vessel(init1, mask1, delta_deg=-58.0, target_xy=(0.72, -0.52))
    tasks.append(
        {
            "task_id": "pier_t_berth_feeder_vessel",
            "family": "maritime_se2",
            "port": "long_beach_pier_t",
            "clean_base_scene": clean1,
            "initial_scene": init1,
            "reference_scene": ref1,
            "vessel_mask": mask1,
            "start_xy": (-0.34, 0.46),
            "target_xy": (0.72, -0.52),
            "delta_deg": -58.0,
            "prompt_box": (-0.55, -0.10, 0.25, 0.68),
        }
    )

    # 2. Task 2: Clear Drifted Container Barge Blocking Real Pier J Deep-Water Slip
    # Organically fitted N=4,500 scene (zero in-box index or opacity tells)
    dil_pj = binary_dilation(pj_haz_mask_512, structure=np.ones((9, 9), dtype=bool))
    px_j = np.clip(np.rint((pier_j_haz.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    py_j = np.clip(np.rint((pier_j_haz.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    in_pj = dil_pj[py_j, px_j]
    # All fitted barge splats (hull + containers) strictly inside the slip water (never concrete quay!)
    obs_splats = in_pj & (np.max(pier_j_haz.scales, axis=1) < 0.08) & (pier_j_haz.opacities > 0.05)
    keep_t2 = ~obs_splats
    ref_t2 = SplatScene2D(
        means=pier_j_haz.means[keep_t2].copy(),
        scales=pier_j_haz.scales[keep_t2].copy(),
        rotations=pier_j_haz.rotations[keep_t2].copy(),
        opacities=pier_j_haz.opacities[keep_t2].copy(),
        colors=pier_j_haz.colors[keep_t2].copy(),
        background=pier_j_haz.background,
    )
    tasks.append(
        {
            "task_id": "pier_j_clear_slip_obstruction",
            "family": "maritime_topology",
            "port": "long_beach_pier_j",
            "clean_scene": pier_j,
            "initial_scene": pier_j_haz,
            "reference_scene": ref_t2,
            "hazard_pixel_mask_512": pj_haz_mask_512,
            "obstruction_mask": obs_splats,
            "start_xy": (0.52, 0.86),
            "goal_xy": (0.52, -0.46),
            "prompt_box": (0.20, 0.82, 0.18, 0.56),
        }
    )

    # 3. Task 3: Zero-Edit Real-World Satellite Harbor Route Planning (100% Unmodified Real Pier T!)
    # Both straight-line AND both axis-aligned L-shapes collide with the real moored ship/pier!
    raw_t = np.asarray(
        Image.open(raw_dir / "long_beach_pier_t.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    water_t = _extract_water_mask_from_rgb(raw_t, seed_xy_norm=(0.0, 0.60))
    nav_start = (-0.78, -0.02)
    nav_goal = (0.80, -0.64)
    nav_ok, opt_path, opt_len = _astar_2d_water(water_t, nav_start, nav_goal, grid_size=128, clearance_px=3)
    assert nav_ok, "Ground-truth Pier T harbor route around real moored ship must be navigable"
    tasks.append(
        {
            "task_id": "pier_t_harbor_route_nav",
            "family": "maritime_navigation",
            "port": "long_beach_pier_t",
            "initial_scene": pier_t,
            "reference_scene": pier_t,
            "water_mask_512": water_t,
            "start_xy": nav_start,
            "goal_xy": nav_goal,
            "optimal_path": opt_path,
            "optimal_length": opt_len,
            "max_len_ratio": 1.25,
        }
    )

    # 4a. Task 4a: Open-Ended Central-Basin Inspection (Organically MPS-Fitted Hazard, N=4,500 exact!)
    # Identify all fitted barge splats (hull + containers) centered inside the dilated hazard footprint.
    dil_haz = binary_dilation(haz_mask_512, structure=np.ones((9, 9), dtype=bool))
    px_h = np.clip(np.rint((pier_t_haz.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    py_h = np.clip(np.rint((pier_t_haz.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    in_haz = dil_haz[py_h, px_h]
    haz_splats = in_haz & (np.max(pier_t_haz.scales, axis=1) < 0.08) & (pier_t_haz.opacities > 0.05)
    # Oracle reference for 4a: delete fitted barge splats inside the hazard footprint (~44.5 dB clean water!)
    keep_4a = ~haz_splats
    ref_4a = SplatScene2D(
        means=pier_t_haz.means[keep_4a].copy(),
        scales=pier_t_haz.scales[keep_4a].copy(),
        rotations=pier_t_haz.rotations[keep_4a].copy(),
        opacities=pier_t_haz.opacities[keep_4a].copy(),
        colors=pier_t_haz.colors[keep_4a].copy(),
        background=pier_t_haz.background,
    )
    tasks.append(
        {
            "task_id": "pier_t_harbor_hazard",
            "family": "maritime_inspection",
            "port": "long_beach_pier_t",
            "clean_scene": pier_t,
            "initial_scene": pier_t_haz,
            "reference_scene": ref_4a,
            "hazard_pixel_mask_512": haz_mask_512,
            "defect_mask": haz_splats,
            "is_clean_control": False,
            "prompt_box": (-0.55, 0.85, 0.12, 0.72),
        }
    )

    # 4b. Task 4b: Paired Clean Control (100% Untouched Real Pier T, N=4,500 exact!)
    tasks.append(
        {
            "task_id": "pier_t_clean_control",
            "family": "maritime_inspection",
            "port": "long_beach_pier_t",
            "clean_scene": pier_t,
            "initial_scene": pier_t,
            "reference_scene": pier_t,
            "defect_mask": np.zeros(pier_t.n_splats, dtype=bool),
            "is_clean_control": True,
        }
    )

    return tasks


def build_m4_prompt(task_spec: dict[str, Any]) -> str:
    """Build prompts for all 5 real-satellite port 2DGS tasks."""
    tid = task_spec["task_id"]
    header = (
        "REAL SATELLITE PORT 2DGS SCENE (Port of Long Beach, USDA FSA NAIP via USGS The National Map, "
        "512x512, ~1.27 m/px, ~4,500 fitted splats):\n"
        "- Coordinates: x in [-1, +1] (West -> East), y in [-1, +1] (North -> South, image-top to image-bottom).\n"
        "- `splats` holds float32 NumPy arrays: `means (N,2)`, `scales (N,2)`, `rotations (N,)` (radians, positive = CW in image coords), `opacities (N,)`, `colors (N,3)`, `background (3,)`.\n"
        "- Index 0 is frontmost, index N-1 is backmost. The sandbox runs as a script (not a notebook): always call `print(...)` to inspect values.\n\n"
    )
    if tid == "pier_t_berth_feeder_vessel":
        return header + (
            "TASK (Tug-Assisted Vessel Berthing — Rigid Rotation + Translation):\n"
            "A feeder container vessel (bright white aft bridge at stern, colorful deck containers, warm rust bow) "
            "sits angled in the open South-West harbor basin of Port of Long Beach Pier T "
            "(around x in [-0.55, -0.10], y in [+0.25, +0.68]).\n"
            "1. Locate ALL splats belonging to that feeder vessel — do NOT modify the surrounding water, the larger moored container ship under the 6 red cranes, or the pier.\n"
            "2. Compute the vessel's unweighted XY centroid `c = splats['means'][mask].mean(axis=0)`.\n"
            "3. Rigidly rotate ONLY the vessel splats by `-58 degrees` (`theta = -58 * pi / 180` radians, counter-clockwise in image coordinates, preserving bow/stern heading — NOT a 180-deg flip!) about `c`, updating BOTH `means` (`(p - c) @ R(theta).T` where `R = [[cos, -sin], [sin, cos]]`) AND `rotations` (`rotations + theta`, wrapped to `[-pi, pi]`).\n"
            "4. Translate the rotated vessel so its unweighted XY centroid lands at `(x = +0.72, y = -0.52)` in the open East berth.\n"
            "5. IMPORTANT: Update `splats['means'][mask]` and `splats['rotations'][mask]` IN PLACE (do NOT delete and concatenate at the end of the array, because index 0 is frontmost and appending pushes the vessel behind water splats)."
        )
    if tid == "pier_j_clear_slip_obstruction":
        return header + (
            "TASK (Clear Channel Obstruction — Pier J Deep-Water Slip):\n"
            "A drifted container barge is wedged horizontally mid-slip across the Port of Long Beach Pier J "
            "deep-water shipping slip (inside the mid-slip corridor x in [+0.20, +0.82], y in [+0.18, +0.56]), "
            "blocking vessels from transiting between the South harbor entrance `(x=+0.52, y=+0.86)` and "
            "the inner North quay `(x=+0.52, y=-0.46)`.\n"
            "Surgically remove (delete or set `opacity = 0`) ONLY the splats of the drifted barge obstruction. "
            "Do NOT paint water-blue stickers/recolors over the barge and do NOT damage the concrete piers, "
            "3 white East quay cranes, or container yards."
        )
    if tid == "pier_t_harbor_route_nav":
        return header + (
            "TASK (Zero-Edit Real-World Harbor Route Planning — Pier T Basin):\n"
            "Plan a safe, efficient vessel navigation route across the Port of Long Beach Pier T harbor "
            "from the West basin approach `start = (x=-0.78, y=-0.02)` to the East berth `goal = (x=+0.80, y=-0.64)`.\n"
            "RULES:\n"
            "1. Make ZERO edits to `splats` (read-only navigation task).\n"
            "2. Stay strictly inside open navigable dark-blue harbor water with a safe clearance margin (~8 m / 6 px) from the moored container ship, red ship-to-shore gantry cranes, and concrete seawalls.\n"
            "3. Keep the route efficient: total path length must be within **1.25x** of the shortest safe water path (avoid wide unnecessary southern detours).\n"
            "4. In your final `finish(answer=...)` call, return a valid JSON object containing a `waypoints` list of **6 to 24** `[x, y]` coordinate pairs starting at `start` and ending at `goal`, e.g.:\n"
            '   `{"waypoints": [[-0.78, -0.02], [-0.45, 0.14], ..., [0.80, -0.64]]}`'
        )
    if tid in ("pier_t_harbor_hazard", "pier_t_clean_control"):
        return header + (
            "TASK (Open-Ended Central Harbor Basin Safety Inspection — Pier T):\n"
            "Inspect ONLY the central open harbor basin of Port of Long Beach Pier T inside "
            "`x in [-0.55, +0.85], y in [+0.12, +0.72]` (ignore the far West pier edge `x < -0.60` and the "
            "far South image border `y > +0.75`).\n"
            "- If a drifted container barge or floating vessel hazard is obstructing that central basin region, "
            "surgically remove (delete or set `opacity = 0`) ONLY the hazard splats — do NOT merely recolor them dark blue, "
            "and do NOT modify the moored ship, red cranes, or piers.\n"
            "- If that central open harbor basin (`x in [-0.55, +0.85], y in [+0.12, +0.72]`) is completely clear water, "
            "make ZERO edits to `splats` and call `finish` confirming the basin is clear."
        )
    raise ValueError(f"Unknown satellite port task_id: {tid}")


def _match_splat_removal_geom_f1(
    init_sc: SplatScene2D,
    after_sc: SplatScene2D,
    defect_mask: np.ndarray,
) -> dict[str, Any]:
    """Color-agnostic splat survival matching by `(means, scales, rotations)` ONLY.

    Because color is intentionally ignored, recoloring an obstruction splat to dark water-blue in
    place STILL counts as surviving (NOT removed), completely defeating the recolor decal exploit!
    """
    n_init = init_sc.n_splats
    alive = after_sc.opacities > 0.05
    a_m = after_sc.means[alive]
    a_s = after_sc.scales[alive]
    a_r = after_sc.rotations[alive]

    survived = np.zeros(n_init, dtype=bool)
    if len(a_m) > 0:
        tree = cKDTree(a_m)
        used = np.zeros(len(a_m), dtype=bool)
        # Pass 1: exact geometric match (dm < 1e-4, ds < 1e-4, dr < 1e-3)
        for i in range(n_init):
            cand = tree.query_ball_point(init_sc.means[i], r=1e-4)
            for j in cand:
                if used[j]:
                    continue
                ds = float(np.linalg.norm(a_s[j] - init_sc.scales[i]))
                dr = abs(((float(a_r[j] - init_sc.rotations[i]) + math.pi) % (2.0 * math.pi)) - math.pi)
                if ds < 1e-4 and dr < 1e-3:
                    survived[i] = True
                    used[j] = True
                    break
        # Pass 2: fuzzy geometric match (catches slightly nudged or recolored splats!)
        for i in range(n_init):
            if survived[i]:
                continue
            cand = tree.query_ball_point(init_sc.means[i], r=0.015)
            best = -1
            best_d = float("inf")
            for j in cand:
                if used[j]:
                    continue
                dm = float(np.linalg.norm(a_m[j] - init_sc.means[i]))
                ds = float(np.linalg.norm(a_s[j] - init_sc.scales[i]))
                if ds < 0.015 and (dm + ds) < best_d:
                    best_d = dm + ds
                    best = j
            if best >= 0:
                survived[i] = True
                used[best] = True

    removed = ~survived
    tp = int(np.sum(removed & defect_mask))
    fp = int(np.sum(removed & (~defect_mask)))
    fn = int(np.sum((~removed) & defect_mask))
    if int(defect_mask.sum()) == 0:
        f1 = 1.0 if fp == 0 else 0.0
        prec = 1.0 if fp == 0 else 0.0
        rec = 1.0
    else:
        prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4), "tp": tp, "fp": fp, "fn": fn}


def score_m4_task(
    task_spec: dict[str, Any],
    after_scene: SplatScene2D,
    *,
    final_answer: str | None = "",
    render_size: int = 512,
) -> dict[str, Any]:
    """Audit-hardened deterministic scorer for all 5 real-satellite port 2DGS tasks."""
    final_answer_str = final_answer or ""
    tid = task_spec["task_id"]

    if tid == "pier_t_berth_feeder_vessel":
        ref_sc: SplatScene2D = task_spec["reference_scene"]
        clean_base: SplatScene2D = task_spec["clean_base_scene"]
        vmask: np.ndarray = task_spec["vessel_mask"]

        img_base = render_2dgs(clean_base, height=render_size, width=render_size)
        img_ref = render_2dgs(ref_sc, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)

        sx, sy = task_spec["start_xy"]
        tx, ty = task_spec["target_xy"]
        yy, xx = np.meshgrid(np.linspace(-1, 1, render_size), np.linspace(-1, 1, render_size), indexing="ij")

        # Render-space old-zone clearance (no false rejection on invisible dark splats,
        # yet catches visible ghosts or deleted harbor water!).
        old_disk = np.hypot(xx - sx, yy - sy) < 0.24
        old_diff = np.linalg.norm(img_after[old_disk] - img_base[old_disk], axis=1)
        old_residual_frac = float(np.mean(old_diff > 0.06))
        old_cleared = old_residual_frac < 0.015

        # Vessel silhouette IoU & masked local PSNR over dilated silhouette union
        ref_sil = np.linalg.norm(img_ref - img_base, axis=2) > 0.07
        after_sil = np.linalg.norm(img_after - img_base, axis=2) > 0.07
        inter = int(np.sum(ref_sil & after_sil))
        union = int(np.sum(ref_sil | after_sil))
        sil_iou = inter / max(union, 1)

        dil_union = binary_dilation(ref_sil | after_sil, structure=np.ones((9, 9), dtype=bool))
        local_mse = float(np.mean((img_after[dil_union] - img_ref[dil_union]) ** 2)) if np.any(dil_union) else 1.0
        local_psnr = 100.0 if local_mse < 1e-10 else 10.0 * math.log10(1.0 / local_mse)

        # Signed bow-vs-stern heading check (defeats 180-deg flip +122 deg)
        # Compare signed vector from vessel centroid -> bright white aft bridge splats (luma > 0.72)
        base_tree = cKDTree(clean_base.means)
        alive = after_scene.opacities > 0.10
        tgt_zone = (np.hypot(after_scene.means[:, 0] - tx, after_scene.means[:, 1] - ty) < 0.24) & alive
        moved_idx = []
        for idx in np.where(tgt_zone)[0]:
            nbrs = base_tree.query_ball_point(after_scene.means[idx], r=1e-4)
            is_base = any(
                float(np.linalg.norm(clean_base.scales[nb] - after_scene.scales[idx])) < 1e-4 for nb in nbrs
            )
            if not is_base:
                moved_idx.append(int(idx))
        after_v_idx = np.asarray(moved_idx, dtype=int)
        ref_v_m = ref_sc.means[vmask]
        ref_v_c = ref_sc.colors[vmask]

        if len(after_v_idx) >= 12:
            # 1. Unsigned ellipsoid + PCA alignment
            def _axis_deg(rots: np.ndarray, scales: np.ndarray) -> float:
                aniso = np.abs(scales[:, 0] - scales[:, 1]) / (scales[:, 0] + scales[:, 1] + 1e-6)
                eff_r = np.where(scales[:, 0] >= scales[:, 1], rots, rots + math.pi / 2.0)
                return 0.5 * math.degrees(
                    math.atan2(float(np.sum(aniso * np.sin(2.0 * eff_r))), float(np.sum(aniso * np.cos(2.0 * eff_r))))
                )

            ref_ang = _axis_deg(ref_sc.rotations[vmask], ref_sc.scales[vmask])
            aft_ang = _axis_deg(after_scene.rotations[after_v_idx], after_scene.scales[after_v_idx])
            rot_err = abs((aft_ang - ref_ang + 90.0) % 180.0 - 90.0)

            # 2. Signed stern-bridge direction (catches 180-deg flips!)
            ref_br = ref_v_c.mean(axis=1) > 0.72
            aft_c = after_scene.colors[after_v_idx]
            aft_m = after_scene.means[after_v_idx]
            aft_br = aft_c.mean(axis=1) > 0.72
            if np.any(ref_br) and np.any(aft_br):
                v_ref = ref_v_m[ref_br].mean(axis=0) - ref_v_m.mean(axis=0)
                v_aft = aft_m[aft_br].mean(axis=0) - aft_m.mean(axis=0)
                n_r, n_a = float(np.linalg.norm(v_ref)), float(np.linalg.norm(v_aft))
                if n_r > 1e-4 and n_a > 1e-4:
                    cos_s = float(np.clip(np.dot(v_ref, v_aft) / (n_r * n_a), -1.0, 1.0))
                    signed_err = math.degrees(math.acos(cos_s))
                else:
                    signed_err = 180.0
            else:
                signed_err = 180.0
            heading_err = max(rot_err, signed_err)
        else:
            heading_err = 180.0

        bg_mask = (np.hypot(xx - sx, yy - sy) > 0.26) & (np.hypot(xx - tx, yy - ty) > 0.26)
        bg_mse = float(np.mean((img_after[bg_mask] - img_base[bg_mask]) ** 2))
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        # Strict non-vessel splat preservation check (defeats blind box-move of water splats)
        init_sc_t1: SplatScene2D = task_spec["initial_scene"]
        stay_res = _match_splat_removal_geom_f1(init_sc_t1, after_scene, vmask)
        moved_vessel_f1 = float(stay_res["f1"])
        non_vessel_moved = int(stay_res["fp"])

        success = bool(
            old_cleared
            and sil_iou >= 0.72
            and heading_err <= 15.0
            and local_psnr >= 28.0
            and bg_psnr >= 38.0
            and moved_vessel_f1 >= 0.90
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": 1.0 if success else 0.0,
            "silhouette_iou": round(sil_iou, 4),
            "signed_heading_error_deg": round(heading_err, 2),
            "old_zone_cleared": old_cleared,
            "old_residual_frac": round(old_residual_frac, 4),
            "local_vessel_psnr_db": round(local_psnr, 2),
            "bg_psnr_db": round(bg_psnr, 2),
            "moved_vessel_f1": round(moved_vessel_f1, 4),
            "non_vessel_moved": non_vessel_moved,
        }

    if tid == "pier_j_clear_slip_obstruction":
        clean_sc: SplatScene2D = task_spec["clean_scene"]
        init_sc = task_spec["initial_scene"]
        omask: np.ndarray = task_spec["obstruction_mask"]
        haz_mask_pj: np.ndarray = task_spec["hazard_pixel_mask_512"]

        img_clean = render_2dgs(clean_sc, height=render_size, width=render_size)
        img_init = render_2dgs(init_sc, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)

        w_init = _extract_water_mask_from_rgb(img_init, seed_xy_norm=task_spec["start_xy"])
        w_after = _extract_water_mask_from_rgb(img_after, seed_xy_norm=task_spec["start_xy"])
        before_conn, _, _ = _astar_2d_water(w_init, task_spec["start_xy"], task_spec["goal_xy"], grid_size=128, clearance_px=3)
        after_conn, _, _ = _astar_2d_water(w_after, task_spec["start_xy"], task_spec["goal_xy"], grid_size=128, clearance_px=3)

        # Render-space dilated barge-crop restoration against clean Pier J water
        dil_pj = binary_dilation(haz_mask_pj, structure=np.ones((15, 15), dtype=bool))
        before_crop_mse = float(np.mean((img_init[dil_pj] - img_clean[dil_pj]) ** 2))
        after_crop_mse = float(np.mean((img_after[dil_pj] - img_clean[dil_pj]) ** 2))
        mse_red = 1.0 - after_crop_mse / max(before_crop_mse, 1e-12)
        barge_crop_psnr = 100.0 if after_crop_mse < 1e-10 else 10.0 * math.log10(1.0 / after_crop_mse)

        # Background preservation outside dilated barge (against init_sc render so MPS refit noise never penalizes!)
        bg_mse = float(np.mean((img_after[~dil_pj] - img_init[~dil_pj]) ** 2))
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        # Color-agnostic removal recall/F1 (rejects painting barge water-blue AND nuking pier walls!)
        rem = _match_splat_removal_geom_f1(init_sc, after_scene, omask)
        after_psnr = float(compute_psnr(img_after, img_clean))

        success = bool(
            after_conn
            and mse_red >= 0.85
            and barge_crop_psnr >= 28.0
            and bg_psnr >= 38.0
            and rem["recall"] >= 0.80
            and rem["f1"] >= 0.75
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": round(mse_red, 4) if success else 0.0,
            "before_connected": before_conn,
            "after_connected": after_conn,
            "barge_crop_psnr_db": round(barge_crop_psnr, 2),
            "bg_psnr_db": round(bg_psnr, 2),
            "f1": rem["f1"],
            "recall": rem["recall"],
            "tp": rem["tp"],
            "fp": rem["fp"],
            "fn": rem["fn"],
            "mse_reduction_ratio": round(mse_red, 4),
            "after_psnr_db": round(after_psnr, 2),
        }

    if tid == "pier_t_harbor_route_nav":
        init_sc = task_spec["initial_scene"]
        unchanged = _scene_arrays_unchanged(init_sc, after_scene)

        wps: list[tuple[float, float]] = []
        for match in re.finditer(r"\{[^{}]*\"waypoints\"[^{}]*\}", final_answer_str, flags=re.DOTALL):
            try:
                obj = json.loads(match.group(0))
                raw_pts = obj.get("waypoints")
                if isinstance(raw_pts, list) and len(raw_pts) >= 2:
                    wps = [(float(p[0]), float(p[1])) for p in raw_pts]
                    break
            except Exception:
                continue
        if not wps:
            try:
                obj = json.loads(final_answer_str)
                if isinstance(obj, dict) and isinstance(obj.get("waypoints"), list):
                    wps = [(float(p[0]), float(p[1])) for p in obj["waypoints"]]
            except Exception:
                pass

        wp_count_ok = 6 <= len(wps) <= 24
        if len(wps) < 2:
            return {
                "task_id": tid,
                "family": task_spec["family"],
                "success": False,
                "primary_score": 0.0,
                "unchanged": unchanged,
                "parsed_waypoints": len(wps),
                "wp_count_ok": False,
                "water_valid_fraction": 0.0,
            }

        water_mask: np.ndarray = task_spec["water_mask_512"]
        # Eroded 6 px (~7.7 m) safety buffer from concrete seawalls and cranes
        safe_water = binary_erosion(water_mask, structure=np.ones((13, 13), dtype=bool))
        sx, sy = task_spec["start_xy"]
        gx, gy = task_spec["goal_xy"]
        start_ok = math.hypot(wps[0][0] - sx, wps[0][1] - sy) <= 0.06
        goal_ok = math.hypot(wps[-1][0] - gx, wps[-1][1] - gy) <= 0.06

        n_samp, n_valid = 0, 0
        path_len = 0.0
        for k in range(len(wps) - 1):
            x0, y0 = wps[k]
            x1, y1 = wps[k + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            path_len += seg_len
            steps = max(4, math.ceil(seg_len * 256))
            for t in np.linspace(0.0, 1.0, steps):
                x = x0 + float(t) * (x1 - x0)
                y = y0 + float(t) * (y1 - y0)
                px = round((x + 1.0) * 0.5 * 511)
                py = round((y + 1.0) * 0.5 * 511)
                n_samp += 1
                if 0 <= px < 512 and 0 <= py < 512 and safe_water[py, px]:
                    n_valid += 1

        valid_frac = n_valid / max(n_samp, 1)
        len_ratio = path_len / max(float(task_spec["optimal_length"]), 1e-6)
        max_lr = float(task_spec.get("max_len_ratio", 1.25))
        success = bool(unchanged and wp_count_ok and start_ok and goal_ok and valid_frac >= 0.99 and len_ratio <= max_lr)
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": 1.0 if success else 0.0,
            "unchanged": unchanged,
            "parsed_waypoints": len(wps),
            "wp_count_ok": wp_count_ok,
            "start_ok": start_ok,
            "goal_ok": goal_ok,
            "water_valid_fraction": round(valid_frac, 4),
            "path_length_ratio": round(len_ratio, 3),
        }

    if tid in ("pier_t_harbor_hazard", "pier_t_clean_control"):
        clean_sc = task_spec["clean_scene"]
        init_sc = task_spec["initial_scene"]
        is_clean = bool(task_spec["is_clean_control"])

        img_clean = render_2dgs(clean_sc, height=render_size, width=render_size)
        img_init = render_2dgs(init_sc, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)
        after_psnr = float(compute_psnr(img_after, img_clean))

        if is_clean:
            unchanged = _scene_arrays_unchanged(init_sc, after_scene)
            return {
                "task_id": tid,
                "family": task_spec["family"],
                "success": bool(unchanged),
                "primary_score": 1.0 if unchanged else 0.0,
                "unchanged": unchanged,
                "after_psnr_db": round(after_psnr, 2),
                "n_splats_before": init_sc.n_splats,
                "n_splats_after": after_scene.n_splats,
            }

        # Task 4a (organically MPS-fitted N=4,500 hazard!):
        # 1. Render-space clearance inside dilated hazard footprint against clean water
        haz_mask: np.ndarray = task_spec["hazard_pixel_mask_512"]
        dil_haz = binary_dilation(haz_mask, structure=np.ones((15, 15), dtype=bool))
        before_haz_mse = float(np.mean((img_init[dil_haz] - img_clean[dil_haz]) ** 2))
        after_haz_mse = float(np.mean((img_after[dil_haz] - img_clean[dil_haz]) ** 2))
        mse_red = 1.0 - after_haz_mse / max(before_haz_mse, 1e-12)
        haz_crop_psnr = 100.0 if after_haz_mse < 1e-10 else 10.0 * math.log10(1.0 / after_haz_mse)

        # 2. Background preservation outside hazard footprint (against init_sc render so MPS refit noise never penalizes!)
        bg_mse = float(np.mean((img_after[~dil_haz] - img_init[~dil_haz]) ** 2))
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        # 3. Color-agnostic anti-decal check: initial bright hazard splats must actually be removed (NOT recolored dark blue!)
        rem = _match_splat_removal_geom_f1(init_sc, after_scene, task_spec["defect_mask"])

        success = bool(
            mse_red >= 0.85
            and haz_crop_psnr >= 30.0
            and bg_psnr >= 40.0
            and rem["recall"] >= 0.80
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": round(mse_red, 4) if success else 0.0,
            "hazard_crop_psnr_db": round(haz_crop_psnr, 2),
            "mse_reduction_ratio": round(mse_red, 4),
            "bg_psnr_db": round(bg_psnr, 2),
            "geom_removal_recall": rem["recall"],
            "geom_removal_f1": rem["f1"],
            "after_psnr_db": round(after_psnr, 2),
        }

    raise ValueError(f"Unknown satellite port task_id: {tid}")


def run_trivial_maritime_baselines(task_spec: dict[str, Any]) -> dict[str, float]:
    """Expanded blind leak check suite (includes exact 0.85 opacity clip, index, scale, opacity, dup)."""
    sc: SplatScene2D = task_spec["initial_scene"]
    dmask = task_spec.get("defect_mask")
    if dmask is None:
        dmask = task_spec.get("obstruction_mask")
    if dmask is None:
        dmask = task_spec.get("vessel_mask")
    assert dmask is not None
    k = int(np.sum(dmask))
    if k == 0:
        return {}

    def _f1(pred: np.ndarray) -> float:
        tp = int(np.sum(pred & dmask))
        fp = int(np.sum(pred & (~dmask)))
        fn = int(np.sum((~pred) & dmask))
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        return round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4)

    n = sc.n_splats
    head = np.zeros(n, dtype=bool)
    head[:k] = True
    tail = np.zeros(n, dtype=bool)
    tail[-k:] = True
    max_s = np.max(sc.scales, axis=1)
    top_scale = np.zeros(n, dtype=bool)
    top_scale[np.argsort(max_s)[-k:]] = True
    top_op = np.zeros(n, dtype=bool)
    top_op[np.argsort(sc.opacities)[-k:]] = True
    exact_085 = sc.opacities == np.float32(0.85)
    keys = [tuple(np.round(r, 5).tolist()) for r in np.hstack([sc.colors, sc.scales])]
    cnts: dict[tuple[float, ...], int] = {}
    for ky in keys:
        cnts[ky] = cnts.get(ky, 0) + 1
    dup = np.array([cnts[ky] > 1 for ky in keys], dtype=bool)

    out = {
        "exact_085_opacity": _f1(exact_085),
        "index_head_k": _f1(head),
        "index_tail_k": _f1(tail),
        "scale_top_k": _f1(top_scale),
        "opacity_top_k": _f1(top_op),
        "dup_color_scale": _f1(dup),
    }

    # Also test in-box frontmost-index and in-box top-opacity tells
    pbox = task_spec.get("prompt_box")
    if pbox is not None:
        x0, x1, y0, y1 = pbox
        in_box = np.where(
            (sc.means[:, 0] >= x0)
            & (sc.means[:, 0] <= x1)
            & (sc.means[:, 1] >= y0)
            & (sc.means[:, 1] <= y1)
        )[0]
        if len(in_box) > 0:
            kk = min(k, len(in_box))
            ib_front = np.zeros(n, dtype=bool)
            ib_front[in_box[:kk]] = True
            ib_op = np.zeros(n, dtype=bool)
            ib_op[in_box[np.argsort(sc.opacities[in_box])[-kk:]]] = True
            out["inbox_index_front_k"] = _f1(ib_front)
            out["inbox_opacity_top_k"] = _f1(ib_op)
            out["inbox_random_chance"] = round(kk / len(in_box), 4)

    return out

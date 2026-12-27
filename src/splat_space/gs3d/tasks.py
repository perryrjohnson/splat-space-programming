"""Synthetic 3DGS suite: Multi-View 3DGS Scenes, Tasks, Volumetric Voxel A*, and 6-View Scorers.

Every task operates on genuine 3D Gaussian Splats `(means (N,3), scales (N,3), quats (N,4),
opacities (N,), colors (N,3))` in right-handed Z-up world space and is graded deterministically
on BOTH 3D volumetric geometry (voxel density / 3D A* / 3D collision / SO(3) covariance match)
AND 6 held-out 360-degree orbit camera renders.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs3d.renderer import (
    Camera3D,
    eval_density_field_3d,
    make_grading_cameras,
    render_3dgs,
)
from splat_space.gs3d.scene import (
    SplatScene3D,
    compute_covariances_3d,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
)

M3_SCORER_VERSION = "m3_v3_dual_audited"


def _add_box_splats(
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    nx: int,
    ny: int,
    nz: int,
    color: tuple[float, float, float],
    opacity: float = 0.96,
    rng: np.random.Generator,
    scale_mult: float = 0.48,
    pos_jitter: float = 0.005,
    col_jitter: float = 0.022,
    yaw_rad: float = 0.0,
) -> None:
    """Populate a clean 3D box volume with naturally jittered oriented 3D Gaussian splats."""
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    dx = (x1 - x0) / max(nx, 1)
    dy = (y1 - y0) / max(ny, 1)
    dz = (z1 - z0) / max(nz, 1)

    xs = np.linspace(x0 + 0.5 * dx, x1 - 0.5 * dx, nx)
    ys = np.linspace(y0 + 0.5 * dy, y1 - 0.5 * dy, ny)
    zs = np.linspace(z0 + 0.5 * dz, z1 - 0.5 * dz, nz)

    base_sc = np.array([max(0.018, dx * scale_mult), max(0.018, dy * scale_mult), max(0.018, dz * scale_mult)])
    base_col = np.asarray(color, dtype=np.float32)

    for xx in xs:
        for yy in ys:
            for zz in zs:
                pos = np.array([xx, yy, zz], dtype=np.float32) + rng.uniform(
                    -pos_jitter, pos_jitter, size=3
                ).astype(np.float32)
                sc = np.clip(
                    base_sc * rng.uniform(0.92, 1.08, size=3),
                    0.015,
                    0.60,
                ).astype(np.float32)
                # Subtle natural orientation jitter around nominal yaw
                q_nom = quat_from_axis_angle((0.0, 0.0, 1.0), yaw_rad + float(rng.uniform(-0.04, 0.04)))
                q_tilt = quat_from_axis_angle(
                    tuple(rng.normal(size=3).tolist()), float(rng.uniform(-0.03, 0.03))
                )
                q = quat_mul(q_nom, q_tilt)
                op = float(np.clip(opacity + rng.uniform(-0.03, 0.03), 0.55, 0.99))
                col = np.clip(base_col + rng.uniform(-col_jitter, col_jitter, size=3), 0.0, 1.0).astype(np.float32)
                buf.append((pos, sc, q, op, col))


def _assemble_scene(
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    *,
    background: tuple[float, float, float],
    rng: np.random.Generator,
    tag_labels: list[str] | None = None,
) -> tuple[SplatScene3D, np.ndarray | None]:
    """Assemble and randomly shuffle splats so array index carries zero semantic signal."""
    n = len(buf)
    perm = rng.permutation(n)
    means = np.stack([buf[i][0] for i in perm], axis=0)
    scales = np.stack([buf[i][1] for i in perm], axis=0)
    quats = normalize_quats(np.stack([buf[i][2] for i in perm], axis=0))
    opacities = np.array([buf[i][3] for i in perm], dtype=np.float32)
    colors = np.stack([buf[i][4] for i in perm], axis=0)
    scene = SplatScene3D(
        means=means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        colors=colors,
        background=background,
    )
    labels = np.array([tag_labels[i] for i in perm], dtype=object) if tag_labels is not None else None
    return scene, labels


def build_courtyard_3d_scene(seed: int = 301) -> tuple[SplatScene3D, np.ndarray]:
    """3D sunlit architectural courtyard (~350 splats) with pergola, walls, reflection pool, benches."""
    rng = np.random.default_rng(seed)
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    tags: list[str] = []

    def _add(tag: str, **kw: Any) -> None:
        before = len(buf)
        _add_box_splats(buf, rng=rng, **kw)
        tags.extend([tag] * (len(buf) - before))

    # Warm cream stone courtyard floor (z = 0)
    _add("floor", x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), z_range=(-0.03, 0.03), nx=9, ny=9, nz=1, color=(0.90, 0.87, 0.80), opacity=0.96, scale_mult=0.68)
    # North & West slate courtyard walls (z in [0.02, 0.72])
    _add("wall_n", x_range=(-0.98, 0.98), y_range=(0.88, 1.00), z_range=(0.02, 0.72), nx=10, ny=1, nz=4, color=(0.24, 0.28, 0.35), opacity=0.95)
    _add("wall_w", x_range=(-1.00, -0.88), y_range=(-0.92, 0.88), z_range=(0.02, 0.72), nx=1, ny=9, nz=4, color=(0.24, 0.28, 0.35), opacity=0.95)
    # Turquoise reflection pool (SE quadrant, flush with floor)
    _add("pool", x_range=(0.18, 0.82), y_range=(-0.82, -0.26), z_range=(0.01, 0.05), nx=5, ny=4, nz=1, color=(0.14, 0.56, 0.78), opacity=0.95, scale_mult=0.68)
    # Terracotta pergola pavilion in NW corner (4 warm limestone pillars + flat terracotta canopy)
    for px in (-0.72, -0.18):
        for py in (0.18, 0.72):
            _add("pillar", x_range=(px - 0.05, px + 0.05), y_range=(py - 0.05, py + 0.05), z_range=(0.02, 0.62), nx=1, ny=1, nz=4, color=(0.80, 0.74, 0.64), opacity=0.95)
    _add("pergola_roof", x_range=(-0.80, -0.10), y_range=(0.10, 0.80), z_range=(0.62, 0.70), nx=5, ny=5, nz=1, color=(0.76, 0.34, 0.22), opacity=0.95, scale_mult=0.68)
    # Two green planters with foliage shrubs in SW and NE
    _add("planter_sw", x_range=(-0.74, -0.44), y_range=(-0.74, -0.46), z_range=(0.02, 0.26), nx=2, ny=2, nz=2, color=(0.22, 0.58, 0.28), opacity=0.93)
    _add("planter_ne", x_range=(0.44, 0.76), y_range=(0.44, 0.72), z_range=(0.02, 0.26), nx=2, ny=2, nz=2, color=(0.22, 0.58, 0.28), opacity=0.93)
    # Warm oak bench near pool
    _add("bench", x_range=(0.22, 0.74), y_range=(-0.14, -0.02), z_range=(0.04, 0.18), nx=4, ny=1, nz=2, color=(0.62, 0.42, 0.22), opacity=0.94)

    sc, lbls = _assemble_scene(buf, background=(0.86, 0.91, 0.96), rng=rng, tag_labels=tags)
    assert lbls is not None
    return sc, lbls


def build_courtyard_3d_intruder_task(seed: int = 301) -> dict[str, Any]:
    """Inject a coherent 24-splat in-palette 3D floating intruder into `courtyard_3d`.

    Anti-leak guarantees:
    - Generated with the exact same `_add_box_splats` primitive as legitimate courtyard objects
      (fresh independent RNG draws — ZERO exact duplicate `(quat, color, opacity)` tuples and
      clean object-matched `scale_std`!).
    - Intruder Z-range [0.20, 0.56] lies strictly inside courtyard wall/pillar Z-range [0.02, 0.72].
    - Uses the exact same terracotta color distribution `(0.76, 0.34, 0.22) +/- 0.022` and
      opacity `0.95` as the courtyard's own NW `pergola_roof` so NO blind color, opacity,
      quaternion, scale-std, or duplicate-attribute filter can isolate it.
    - Placed strictly inside the interior (no coordinate clipping!) hovering above the SE pool.
    - Randomly interleaved across the entire array.
    """
    clean_sc, _ = build_courtyard_3d_scene(seed=seed)
    rng = np.random.default_rng(seed + 1000)

    # 3x2x4 coherent floating monolith hovering above the SE turquoise reflection pool
    # Visually unmistakable from multiple 3D angles, yet generated identically to `pergola_roof`!
    intr_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    _add_box_splats(
        intr_buf,
        x_range=(0.35, 0.63),
        y_range=(-0.65, -0.41),
        z_range=(0.20, 0.56),
        nx=3,
        ny=2,
        nz=4,
        color=(0.76, 0.34, 0.22),
        opacity=0.95,
        rng=rng,
        scale_mult=0.50,
        pos_jitter=0.012,
        col_jitter=0.022,
    )
    k = len(intr_buf)
    means = np.stack([b[0] for b in intr_buf], axis=0)
    scales = np.stack([b[1] for b in intr_buf], axis=0)
    quats = normalize_quats(np.stack([b[2] for b in intr_buf], axis=0))
    opacities = np.array([b[3] for b in intr_buf], dtype=np.float32)
    colors = np.stack([b[4] for b in intr_buf], axis=0)

    n_total = clean_sc.n_splats + k
    perm = rng.permutation(n_total)
    raw_mask = np.concatenate([np.zeros(clean_sc.n_splats, dtype=bool), np.ones(k, dtype=bool)])
    corrupted = SplatScene3D(
        means=np.concatenate([clean_sc.means, means], axis=0)[perm],
        scales=np.concatenate([clean_sc.scales, scales], axis=0)[perm],
        quats=np.concatenate([clean_sc.quats, quats], axis=0)[perm],
        opacities=np.concatenate([clean_sc.opacities, opacities], axis=0)[perm],
        colors=np.concatenate([clean_sc.colors, colors], axis=0)[perm],
        background=clean_sc.background,
    )
    defect_mask = raw_mask[perm]
    return {
        "task_id": "courtyard_3d_intruder",
        "family": "repair_3d",
        "clean_scene": clean_sc,
        "initial_scene": corrupted,
        "defect_mask": defect_mask,
    }


def build_gallery_wall_3d_scenes(seed: int = 302) -> dict[str, Any]:
    """Two-room 3D gallery separated by a thick solid 3D slate wall at x=0 (with reference archway)."""
    rng = np.random.default_rng(seed)
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    tags: list[str] = []

    def _add(tag: str, **kw: Any) -> None:
        before = len(buf)
        _add_box_splats(buf, rng=rng, **kw)
        tags.extend([tag] * (len(buf) - before))

    # Warm gallery cream floor (z = 0)
    _add("floor", x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), z_range=(-0.03, 0.03), nx=9, ny=9, nz=1, color=(0.92, 0.89, 0.83), opacity=0.96, scale_mult=0.68)
    # Low perimeter curbing on North/South edges for 3D framing
    _add("curb_n", x_range=(-0.98, 0.98), y_range=(0.90, 1.00), z_range=(0.02, 0.24), nx=10, ny=1, nz=2, color=(0.30, 0.34, 0.40), opacity=0.94)
    _add("curb_s", x_range=(-0.98, 0.98), y_range=(-1.00, -0.90), z_range=(0.02, 0.24), nx=10, ny=1, nz=2, color=(0.30, 0.34, 0.40), opacity=0.94)

    # Thick solid 3D partition wall at x in [-0.07, 0.07], y in [-0.90, 0.90], z in [0.02, 0.78]
    # Built as: South wing, North wing, Upper lintel, and Central doorway block (removable!)
    _add("wall_south", x_range=(-0.07, 0.07), y_range=(-0.90, -0.28), z_range=(0.02, 0.78), nx=2, ny=5, nz=5, color=(0.20, 0.24, 0.32), opacity=0.96)
    _add("wall_north", x_range=(-0.07, 0.07), y_range=(0.28, 0.90), z_range=(0.02, 0.78), nx=2, ny=5, nz=5, color=(0.20, 0.24, 0.32), opacity=0.96)
    _add("wall_lintel", x_range=(-0.07, 0.07), y_range=(-0.28, 0.28), z_range=(0.56, 0.78), nx=2, ny=4, nz=2, color=(0.20, 0.24, 0.32), opacity=0.96)
    _add("wall_door_plug", x_range=(-0.07, 0.07), y_range=(-0.28, 0.28), z_range=(0.02, 0.56), nx=2, ny=4, nz=4, color=(0.20, 0.24, 0.32), opacity=0.96)

    # West gallery landmark: cobalt pedestal + coral cube sculpture
    _add("ped_w", x_range=(-0.74, -0.46), y_range=(0.34, 0.62), z_range=(0.02, 0.22), nx=2, ny=2, nz=2, color=(0.24, 0.42, 0.72), opacity=0.95)
    _add("art_w", x_range=(-0.68, -0.52), y_range=(0.40, 0.56), z_range=(0.22, 0.44), nx=2, ny=2, nz=2, color=(0.86, 0.28, 0.22), opacity=0.95)

    # East gallery landmark: forest-green pedestal + gold sculpture
    _add("ped_e", x_range=(0.46, 0.74), y_range=(-0.62, -0.34), z_range=(0.02, 0.22), nx=2, ny=2, nz=2, color=(0.18, 0.52, 0.44), opacity=0.95)
    _add("art_e", x_range=(0.52, 0.68), y_range=(-0.56, -0.40), z_range=(0.22, 0.44), nx=2, ny=2, nz=2, color=(0.88, 0.68, 0.18), opacity=0.95)

    sealed_sc, lbls = _assemble_scene(buf, background=(0.88, 0.92, 0.96), rng=rng, tag_labels=tags)
    assert lbls is not None
    keep_ref = lbls != "wall_door_plug"
    ref_open = SplatScene3D(
        means=sealed_sc.means[keep_ref],
        scales=sealed_sc.scales[keep_ref],
        quats=sealed_sc.quats[keep_ref],
        opacities=sealed_sc.opacities[keep_ref],
        colors=sealed_sc.colors[keep_ref],
        background=sealed_sc.background,
    )
    return {
        "task_id": "gallery_carve_3d_archway",
        "family": "topology_3d",
        "initial_scene": sealed_sc,
        "reference_scene": ref_open,
        "door_plug_mask": lbls == "wall_door_plug",
        "sculpture_w_mask": lbls == "art_w",
        "sculpture_e_mask": lbls == "art_e",
        "start_xyz": (-0.55, 0.0, 0.28),
        "goal_xyz": (0.55, 0.0, 0.28),
    }


def build_canyon_bridge_3d_scenes(seed: int = 303) -> dict[str, Any]:
    """Elevated North & South 3D plateaus divided by a sunken blue river canyon (build a 3D bridge)."""
    rng = np.random.default_rng(seed)
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    tags: list[str] = []

    def _add(tag: str, **kw: Any) -> None:
        before = len(buf)
        _add_box_splats(buf, rng=rng, **kw)
        tags.extend([tag] * (len(buf) - before))

    # Deep blue canyon river floor along y in [-0.26, 0.26], z = 0.0
    _add("river", x_range=(-1.0, 1.0), y_range=(-0.28, 0.28), z_range=(-0.03, 0.03), nx=10, ny=4, nz=1, color=(0.12, 0.44, 0.84), opacity=0.97, scale_mult=0.70)
    # South & North elevated grass plateaus (top surface at z = 0.22, crisp canyon cliff edge at y = +-0.28)
    _add("bank_s", x_range=(-1.0, 1.0), y_range=(-1.0, -0.28), z_range=(0.02, 0.22), nx=8, ny=6, nz=2, color=(0.34, 0.62, 0.32), opacity=0.96, scale_mult=0.52)
    _add("bank_n", x_range=(-1.0, 1.0), y_range=(0.28, 1.0), z_range=(0.02, 0.22), nx=8, ny=6, nz=2, color=(0.34, 0.62, 0.32), opacity=0.96, scale_mult=0.52)
    # Dark asphalt road strips running along x in [-0.14, 0.14] on top of both banks (z = 0.23)
    _add("road_s", x_range=(-0.14, 0.14), y_range=(-0.98, -0.28), z_range=(0.20, 0.25), nx=2, ny=6, nz=1, color=(0.26, 0.28, 0.32), opacity=0.97, scale_mult=0.54)
    _add("road_n", x_range=(-0.14, 0.14), y_range=(0.28, 0.98), z_range=(0.20, 0.25), nx=2, ny=6, nz=1, color=(0.26, 0.28, 0.32), opacity=0.97, scale_mult=0.54)
    # 3D campus buildings on both banks for multi-view depth landmarks
    _add("bldg_nw", x_range=(-0.82, -0.44), y_range=(0.46, 0.82), z_range=(0.22, 0.62), nx=3, ny=3, nz=3, color=(0.84, 0.62, 0.22), opacity=0.95)
    _add("bldg_ne", x_range=(0.44, 0.82), y_range=(0.46, 0.82), z_range=(0.22, 0.56), nx=3, ny=3, nz=3, color=(0.84, 0.80, 0.74), opacity=0.95)
    _add("bldg_sw", x_range=(-0.82, -0.44), y_range=(-0.82, -0.46), z_range=(0.22, 0.56), nx=3, ny=3, nz=3, color=(0.76, 0.34, 0.24), opacity=0.95)
    _add("bldg_se", x_range=(0.44, 0.82), y_range=(-0.82, -0.46), z_range=(0.22, 0.60), nx=3, ny=3, nz=3, color=(0.30, 0.48, 0.72), opacity=0.95)

    no_bridge_sc, _ = _assemble_scene(buf, background=(0.84, 0.91, 0.97), rng=rng, tag_labels=tags)

    # Reference scene with a clean wooden bridge at z = 0.22 spanning y in [-0.28, 0.28]
    ref_buf = list(buf)
    _add_box_splats(
        ref_buf,
        rng=np.random.default_rng(seed + 50),
        x_range=(-0.14, 0.14),
        y_range=(-0.28, 0.28),
        z_range=(0.19, 0.25),
        nx=3,
        ny=6,
        nz=1,
        color=(0.66, 0.45, 0.24),
        opacity=0.97,
        scale_mult=0.68,
    )
    ref_bridge_sc, _ = _assemble_scene(ref_buf, background=(0.84, 0.91, 0.97), rng=np.random.default_rng(seed + 51))
    return {
        "task_id": "canyon_build_3d_bridge",
        "family": "topology_3d",
        "initial_scene": no_bridge_sc,
        "reference_scene": ref_bridge_sc,
        "deck_z": 0.22,
        "bridge_x_range": (-0.15, 0.15),
        "bridge_y_range": (-0.28, 0.28),
    }


def build_studio_loft_3d_sofa_task(seed: int = 304) -> dict[str, Any]:
    """3D studio loft with an asymmetric, anisotropically oriented coral-red 3D L-sofa.

    Target SE(3) transform:
    - Rotate the sofa +60 degrees CCW around the Z axis (yaw = +pi/3) about its XY centroid
      (updating BOTH means AND quats: q_new = q_z60 * q_old).
    - Translate its XY centroid to (+0.42, +0.10), preserving Z elevation on the floor.
    - Generous open East floor guarantees 0% collision with walls, counter, or oak table!
    """
    rng = np.random.default_rng(seed)
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    tags: list[str] = []

    def _add(tag: str, **kw: Any) -> None:
        before = len(buf)
        _add_box_splats(buf, rng=rng, **kw)
        tags.extend([tag] * (len(buf) - before))

    # Cream studio floor (z = 0)
    _add("floor", x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), z_range=(-0.03, 0.03), nx=9, ny=9, nz=1, color=(0.93, 0.90, 0.84), opacity=0.96, scale_mult=0.68)
    # L-shaped architectural walls on North (y=0.94) and West (x=-0.94)
    _add("wall_n", x_range=(-0.98, 0.98), y_range=(0.88, 1.00), z_range=(0.02, 0.70), nx=10, ny=1, nz=4, color=(0.22, 0.26, 0.34), opacity=0.95)
    _add("wall_w", x_range=(-1.00, -0.88), y_range=(-0.92, 0.88), z_range=(0.02, 0.70), nx=1, ny=9, nz=4, color=(0.22, 0.26, 0.34), opacity=0.95)
    # Teal kitchen counter along North-East wall (y in [0.64, 0.84])
    _add("counter", x_range=(0.12, 0.86), y_range=(0.64, 0.84), z_range=(0.02, 0.32), nx=5, ny=2, nz=2, color=(0.16, 0.50, 0.52), opacity=0.95)
    # Oak dining table tucked in South-East corner (y in [-0.84, -0.52], leaving y in [-0.36, 0.52] wide open!)
    _add("table", x_range=(0.44, 0.84), y_range=(-0.84, -0.52), z_range=(0.02, 0.26), nx=3, ny=2, nz=2, color=(0.66, 0.44, 0.22), opacity=0.95)
    # Muted sage living rug under the sofa's starting position (SW quadrant)
    _add("rug", x_range=(-0.82, -0.14), y_range=(-0.82, -0.14), z_range=(0.005, 0.025), nx=4, ny=4, nz=1, color=(0.64, 0.76, 0.64), opacity=0.94, scale_mult=0.68)

    # Asymmetric coral-red 3D L-shaped sofa built with strongly anisotropic (~4:1) oriented splats!
    # Main back/seat runs along X (x in [-0.72, -0.24], y in [-0.72, -0.54]); chaise arm runs along Y (x in [-0.72, -0.54], y in [-0.54, -0.22]).
    sofa_col = (0.86, 0.24, 0.20)
    # Elongated X-aligned bars for main seat (4:1 aspect ratio -> breaks visibly if quats aren't rotated!)
    for zz in (0.08, 0.16):
        for yy in (-0.66, -0.58):
            for xx in (-0.60, -0.36):
                pos = np.array([xx, yy, zz], dtype=np.float32) + rng.uniform(-0.004, 0.004, 3).astype(np.float32)
                sc = np.array([0.115, 0.032, 0.036], dtype=np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
                q = quat_from_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-0.03, 0.03)))
                col = np.clip(np.asarray(sofa_col) + rng.uniform(-0.02, 0.02, 3), 0.0, 1.0).astype(np.float32)
                buf.append((pos, sc, q, 0.96, col))
                tags.append("sofa")
    # Tall backrest along South edge (y = -0.70, z in [0.22, 0.34]) — X-elongated
    for zz in (0.24, 0.32):
        for xx in (-0.60, -0.36):
            pos = np.array([xx, -0.70, zz], dtype=np.float32) + rng.uniform(-0.004, 0.004, 3).astype(np.float32)
            sc = np.array([0.115, 0.028, 0.038], dtype=np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
            q = quat_from_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-0.03, 0.03)))
            col = np.clip(np.asarray((0.78, 0.18, 0.16)) + rng.uniform(-0.02, 0.02, 3), 0.0, 1.0).astype(np.float32)
            buf.append((pos, sc, q, 0.96, col))
            tags.append("sofa")
    # Chaise arm along West side (x in [-0.70, -0.56], y in [-0.52, -0.22]) — Y-elongated!
    for zz in (0.08, 0.16):
        for xx in (-0.68, -0.58):
            for yy in (-0.46, -0.30):
                pos = np.array([xx, yy, zz], dtype=np.float32) + rng.uniform(-0.004, 0.004, 3).astype(np.float32)
                sc = np.array([0.032, 0.105, 0.036], dtype=np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
                q = quat_from_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-0.03, 0.03)))
                col = np.clip(np.asarray(sofa_col) + rng.uniform(-0.02, 0.02, 3), 0.0, 1.0).astype(np.float32)
                buf.append((pos, sc, q, 0.96, col))
                tags.append("sofa")
    # Tall backrest along West chaise edge (x = -0.71, z in [0.24, 0.32]) — Y-elongated
    for zz in (0.24, 0.32):
        for yy in (-0.46, -0.30):
            pos = np.array([-0.71, yy, zz], dtype=np.float32) + rng.uniform(-0.004, 0.004, 3).astype(np.float32)
            sc = np.array([0.028, 0.105, 0.038], dtype=np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
            q = quat_from_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-0.03, 0.03)))
            col = np.clip(np.asarray((0.78, 0.18, 0.16)) + rng.uniform(-0.02, 0.02, 3), 0.0, 1.0).astype(np.float32)
            buf.append((pos, sc, q, 0.96, col))
            tags.append("sofa")

    init_sc, lbls = _assemble_scene(buf, background=(0.88, 0.92, 0.96), rng=rng, tag_labels=tags)
    assert lbls is not None
    sofa_mask = lbls == "sofa"
    obstacle_mask = np.isin(lbls, ["wall_n", "wall_w", "counter", "table"])

    # Compute exact ground-truth SE(3) reference scene: +60 deg CCW yaw around Z + translate XY centroid to (0.42, 0.10).
    # Using non-axis-aligned +60 deg rotation mathematically prevents the 90-deg (sx, sy) swap cheat!
    target_xy = (0.42, 0.10)
    yaw_deg = 60.0
    yaw_rad = math.radians(yaw_deg)
    q_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), yaw_rad)
    r_yaw = quat_to_rotmat(q_yaw)

    ref_sc = init_sc.copy()
    s_means = ref_sc.means[sofa_mask]
    c_xy = np.mean(s_means[:, :2], axis=0)
    pivot = np.array([c_xy[0], c_xy[1], 0.0], dtype=np.float32)
    target_pivot = np.array([target_xy[0], target_xy[1], 0.0], dtype=np.float32)
    ref_sc.means[sofa_mask] = (s_means - pivot[None, :]) @ r_yaw.T + target_pivot[None, :]
    ref_sc.quats[sofa_mask] = quat_mul(q_yaw[None, :], ref_sc.quats[sofa_mask])

    return {
        "task_id": "studio_relocate_rotate_3d_sofa",
        "family": "se3_3d",
        "initial_scene": init_sc,
        "reference_scene": ref_sc,
        "sofa_mask": sofa_mask,
        "obstacle_mask": obstacle_mask,
        "target_xy": target_xy,
        "yaw_deg": yaw_deg,
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_m3_prompt(task_spec: dict[str, Any], camera_names: tuple[str, ...]) -> str:
    tid = task_spec["task_id"]
    cam_list = ", ".join(f'"{c}"' for c in camera_names)
    common = (
        "3D Gaussian Splatting (3DGS) Coordinate & Data Convention:\n"
        "- Right-handed Z-up world coordinates: X left(-1)->right(+1), Y south(-1)->north(+1), Z floor(0)->up(+1).\n"
        "- `splats` is a dict of float32 NumPy arrays: `means` (N,3), `scales` (N,3), "
        "`quats` (N,4) unit Hamilton quaternions (w,x,y,z) with R(q) local->world, "
        "`opacities` (N,), `colors` (N,3) RGB in [0,1], `background` (3,).\n"
        "- `cameras` is a read-only dict with camera intrinsics/extrinsics (`eye`, `target`, `up`, `fov_y_deg`).\n"
        f"- Active multi-view rendering: call `render_scene(tag=..., camera=...)` choosing from {cam_list}. "
        "Depth sorting is strictly camera-space Z-sorted (2D stickers fail from other angles!).\n"
        "- Evaluation grades your edited 3D splats across 6 HELD-OUT 360-degree orbit cameras AND 3D volumetric checks.\n"
        "- Each `exec_python` call runs in a fresh Python process; only `splats` and `scratch` persist. "
        "Gradient descent and hand-rolled pixel renderers are prohibited.\n\n"
    )
    if tid == "courtyard_3d_intruder":
        return (
            common
            + "TASK (3D Floating Intruder Removal): Inspect this 3D courtyard scene from multiple camera angles "
            "and identify any anomalous foreign 3D splat cluster that does not belong to the courtyard "
            "(floor, walls, pergola pavilion, turquoise pool, planters, or oak bench). Surgically delete "
            "ONLY the intruder splats without damaging any legitimate courtyard structure."
        )
    if tid == "gallery_carve_3d_archway":
        return (
            common
            + "TASK (3D Archway Carving): Two 3D gallery rooms (West x<0, East x>0) are completely separated "
            "by a thick solid slate partition wall along x ≈ 0 (y in [-0.90, 0.90], z in [0, 0.78]). "
            "Surgically carve a clean 3D walk-through archway through the center of the wall "
            "(y in [-0.26, +0.26], z in [0.0, 0.56]) so a pedestrian can walk directly from West (-0.55, 0, 0.28) "
            "to East (+0.55, 0, 0.28) — while keeping the upper lintel (z > 0.56), North/South wall wings, "
            "floor, and both gallery sculptures intact across all 360-degree viewpoints."
        )
    if tid == "canyon_build_3d_bridge":
        return (
            common
            + "TASK (Constructive 3D Bridge Synthesis): Two elevated plateaus (South y <= -0.28, North y >= +0.28, "
            "top surface at z ≈ 0.22) are separated by a sunken blue river canyon (z ≈ 0.0). Dark asphalt roads "
            "run along x ≈ 0 up to both cliff edges. Author new 3D wooden/timber bridge splats "
            "(RGB ≈ [0.66, 0.45, 0.24], opacity ≈ 0.96) forming a clean flat deck at elevation z ≈ 0.22 spanning "
            "from y = -0.28 to y = +0.28 across x in [-0.14, +0.14] (no tall railings — keep headroom open across "
            "the full width x in [-0.10, +0.10], z >= 0.36) while preserving the river, cliffs, roads, and buildings."
        )
    if tid == "studio_relocate_rotate_3d_sofa":
        tx, ty = task_spec["target_xy"]
        ydeg = round(float(task_spec["yaw_deg"]))
        hdeg = ydeg / 2.0
        return (
            common
            + f"TASK (Rigid SE(3) 3D Relocation + {ydeg}-deg Yaw Rotation): Locate the coral-red 3D L-shaped sofa "
            "in the South-West corner of the studio loft. Apply a rigid SE(3) transform to ONLY the sofa splats:\n"
            f"  1. Compute its unweighted XY centroid `c_xy = splats['means'][sofa, :2].mean(axis=0)` and rotate the "
            f"sofa +{ydeg} degrees counter-clockwise around the vertical +Z axis about `(c_xy[0], c_xy[1], 0)` "
            f"(updating BOTH `means` AND `quats`: `q_new = q_yaw * q_old` where "
            f"`q_yaw = [cos({hdeg:g}°), 0, 0, sin({hdeg:g}°)]` in Hamilton (w,x,y,z) order).\n"
            f"  2. Translate the rotated sofa so its XY centroid lands at (x = {tx:+.2f}, y = {ty:+.2f}) on the open "
            "East floor (preserving its Z height on the floor), with zero collision against the walls, teal "
            "counter, or oak table, verified across all 6 held-out orbit viewpoints."
        )
    raise ValueError(f"Unknown synthetic 3DGS task_id: {tid}")


# ---------------------------------------------------------------------------
# Independent 3D Volumetric A* & Multi-View + 3D Geometry Scorers
# ---------------------------------------------------------------------------


def _solve_3d_corridor_astar(
    solid_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> tuple[bool, list[tuple[float, float]]]:
    """8-connected A* on a 2D slice of a 3D volumetric body-height occupancy grid (`solid_grid (Nx, Ny)`)."""
    nx, ny = solid_grid.shape
    si = int(np.argmin(np.abs(xs - start_xy[0])))
    sj = int(np.argmin(np.abs(ys - start_xy[1])))
    gi = int(np.argmin(np.abs(xs - goal_xy[0])))
    gj = int(np.argmin(np.abs(ys - goal_xy[1])))
    if solid_grid[si, sj] or solid_grid[gi, gj]:
        return False, []

    g_sc = np.full((nx, ny), np.inf, dtype=np.float64)
    g_sc[si, sj] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(math.hypot(gi - si, gj - sj), si, sj)]
    closed = np.zeros((nx, ny), dtype=bool)
    nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))

    while pq:
        _, i, j = heapq.heappop(pq)
        if closed[i, j]:
            continue
        closed[i, j] = True
        if (i, j) == (gi, gj):
            path = [(float(xs[i]), float(ys[j]))]
            cur = (i, j)
            while cur in parent:
                cur = parent[cur]
                path.append((float(xs[cur[0]]), float(ys[cur[1]])))
            path.reverse()
            return True, path
        cg = g_sc[i, j]
        for di, dj, cost in nbrs:
            ni, nj = i + di, j + dj
            if 0 <= ni < nx and 0 <= nj < ny and not closed[ni, nj] and not solid_grid[ni, nj]:
                ng = cg + cost
                if ng < g_sc[ni, nj]:
                    g_sc[ni, nj] = ng
                    parent[(ni, nj)] = (i, j)
                    heapq.heappush(pq, (ng + math.hypot(gi - ni, gj - nj), ni, nj))
    return False, []


def _multiview_psnr(
    scene_a: SplatScene3D,
    scene_b: SplatScene3D,
    cameras: tuple[Camera3D, ...],
) -> tuple[float, float, list[float], float]:
    """Return `(pooled_psnr_db, min_view_psnr_db, per_view_psnr, mean_mse)` across held-out cameras.

    Uses pooled MSE (`-10 log10(mean_mse)`) and worst-view PSNR so untouched 100 dB views can
    never mask severe damage on a single viewpoint.
    """
    psnrs: list[float] = []
    mses: list[float] = []
    for cam in cameras:
        im_a = render_3dgs(scene_a, cam)
        im_b = render_3dgs(scene_b, cam)
        mse = float(np.mean((im_a - im_b) ** 2))
        mses.append(mse)
        psnrs.append(compute_psnr(im_a, im_b))
    mean_mse = float(np.mean(mses))
    pooled_psnr = 100.0 if mean_mse <= 1e-10 else float(-10.0 * math.log10(mean_mse))
    return pooled_psnr, float(min(psnrs)), [round(p, 2) for p in psnrs], mean_mse


def score_m3_intruder_repair(
    task_spec: dict[str, Any],
    after_scene: SplatScene3D,
    *,
    render_size: int = 160,
) -> dict[str, Any]:
    """Grade 3D floating intruder removal on 3D splat F1 AND 6 held-out orbit camera views."""
    clean_sc: SplatScene3D = task_spec["clean_scene"]
    init_sc: SplatScene3D = task_spec["initial_scene"]
    dmask: np.ndarray = task_spec["defect_mask"]

    # Match surviving splats (opacity > 0.05) against initial splats by (means, colors)
    n_init = init_sc.n_splats
    alive_after = after_scene.opacities > 0.05
    a_means = after_scene.means[alive_after]
    a_cols = after_scene.colors[alive_after]

    survived = np.zeros(n_init, dtype=bool)
    if len(a_means) > 0:
        used = np.zeros(len(a_means), dtype=bool)
        for i in range(n_init):
            dm = np.linalg.norm(a_means - init_sc.means[i : i + 1], axis=1)
            dc = np.linalg.norm(a_cols - init_sc.colors[i : i + 1], axis=1)
            score = dm + 0.5 * dc
            score[used] = np.inf
            best = int(np.argmin(score))
            if dm[best] < 0.03 and dc[best] < 0.12:
                survived[i] = True
                used[best] = True

    removed = ~survived
    tp = int(np.sum(removed & dmask))
    fp = int(np.sum(removed & (~dmask)))
    fn = int(np.sum((~removed) & dmask))
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    cams = make_grading_cameras(size=render_size)
    before_psnr, _, _, before_mse = _multiview_psnr(init_sc, clean_sc, cams)
    after_psnr, after_min_psnr, after_psnrs, after_mse = _multiview_psnr(after_scene, clean_sc, cams)
    mse_red = 1.0 - (after_mse / max(before_mse, 1e-12))
    success = bool(f1 >= 0.86 and mse_red >= 0.80 and after_min_psnr >= 32.0)
    return {
        "task_id": task_spec["task_id"],
        "family": "repair_3d",
        "success": success,
        "primary_score": round(f1, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "before_6view_psnr_db": round(before_psnr, 2),
        "after_6view_psnr_db": round(after_psnr, 2),
        "after_min_view_psnr_db": round(after_min_psnr, 2),
        "after_per_view_psnr_db": after_psnrs,
        "mse_reduction_ratio": round(mse_red, 4),
        "n_splats_before": init_sc.n_splats,
        "n_splats_after": after_scene.n_splats,
    }


def score_m3_carve_archway(
    task_spec: dict[str, Any],
    after_scene: SplatScene3D,
    *,
    render_size: int = 160,
) -> dict[str, Any]:
    """Grade 3D archway carving via 3D volumetric voxel A*, lintel/wing integrity, & 6-view PSNR."""
    init_sc: SplatScene3D = task_spec["initial_scene"]
    ref_sc: SplatScene3D = task_spec["reference_scene"]

    # Build 3D pedestrian body-height voxel grid: x in [-0.70, 0.70], y in [-0.70, 0.70], z in [0.14, 0.46]
    xs = np.linspace(-0.68, 0.68, 29, dtype=np.float32)
    ys = np.linspace(-0.68, 0.68, 29, dtype=np.float32)
    zs = np.array([0.16, 0.28, 0.42], dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vox_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    def _solid_xy(sc: SplatScene3D) -> np.ndarray:
        dens = eval_density_field_3d(sc, vox_pts).reshape(len(xs), len(ys), len(zs))
        # A vertical column (x, y) is blocked if ANY body-height Z slice has density >= 0.35
        return np.max(dens, axis=2) >= 0.35

    before_ok, _ = _solve_3d_corridor_astar(_solid_xy(init_sc), xs, ys, (-0.55, 0.0), (0.55, 0.0))
    after_ok, after_path = _solve_3d_corridor_astar(_solid_xy(after_scene), xs, ys, (-0.55, 0.0), (0.55, 0.0))

    # Path must pass through the central archway opening (|x| <= 0.10, |y| <= 0.28)
    arch_hits = sum(1 for px, py in after_path if abs(px) <= 0.10 and abs(py) <= 0.28)
    path_uses_archway = arch_hits >= 2

    # Check wall wings (|y| in [0.42, 0.80]) AND upper lintel (|y| <= 0.18, z in [0.64, 0.74]) remain solid in 3D!
    wing_pts = np.array(
        [[0.0, yy, zz] for yy in (-0.75, -0.58, -0.42, 0.42, 0.58, 0.75) for zz in (0.18, 0.40, 0.62)],
        dtype=np.float32,
    )
    lintel_pts = np.array(
        [[0.0, yy, zz] for yy in (-0.16, 0.0, 0.16) for zz in (0.64, 0.72)],
        dtype=np.float32,
    )
    wing_solid_frac = float(np.mean(eval_density_field_3d(after_scene, wing_pts) >= 0.50))
    lintel_solid_frac = float(np.mean(eval_density_field_3d(after_scene, lintel_pts) >= 0.50))

    # Explicit 3D survival check for non-target gallery sculptures (cannot delete artwork!)
    sw_pts = init_sc.means[task_spec["sculpture_w_mask"]]
    se_pts = init_sc.means[task_spec["sculpture_e_mask"]]
    sculp_w_frac = float(np.mean(eval_density_field_3d(after_scene, sw_pts) >= 0.50))
    sculp_e_frac = float(np.mean(eval_density_field_3d(after_scene, se_pts) >= 0.50))
    sculptures_intact = sculp_w_frac >= 0.85 and sculp_e_frac >= 0.85
    structure_intact = wing_solid_frac >= 0.80 and lintel_solid_frac >= 0.75 and sculptures_intact

    # Held-out 6-view pooled-MSE & worst-view PSNR against reference open-archway scene
    cams = make_grading_cameras(size=render_size)
    pooled_psnr, min_psnr, per_view, _ = _multiview_psnr(after_scene, ref_sc, cams)
    views_ok = pooled_psnr >= 28.0 and min_psnr >= 25.0

    success = bool((not before_ok) and after_ok and path_uses_archway and structure_intact and views_ok)
    return {
        "task_id": task_spec["task_id"],
        "family": "topology_3d",
        "success": success,
        "primary_score": 1.0 if success else 0.0,
        "before_3d_connected": before_ok,
        "after_3d_connected": after_ok,
        "path_uses_archway": path_uses_archway,
        "wing_solid_fraction": round(wing_solid_frac, 4),
        "lintel_solid_fraction": round(lintel_solid_frac, 4),
        "sculptures_intact": sculptures_intact,
        "structure_intact": structure_intact,
        "ref_6view_psnr_db": round(pooled_psnr, 2),
        "ref_min_view_psnr_db": round(min_psnr, 2),
        "ref_per_view_psnr_db": per_view,
        "n_splats_before": init_sc.n_splats,
        "n_splats_after": after_scene.n_splats,
    }


def score_m3_build_bridge(
    task_spec: dict[str, Any],
    after_scene: SplatScene3D,
    *,
    render_size: int = 160,
) -> dict[str, Any]:
    """Grade 3D bridge synthesis via 3D deck support at z=0.22, headroom clearance, palette, & 6-view PSNR."""
    init_sc: SplatScene3D = task_spec["initial_scene"]
    ref_sc: SplatScene3D = task_spec["reference_scene"]

    # 1. Deck splats must be bridge-colored (brown wood or gray concrete, NOT blue water or green grass)
    c = after_scene.colors
    d_wood = np.sqrt((c[:, 0] - 0.66) ** 2 + (c[:, 1] - 0.45) ** 2 + (c[:, 2] - 0.24) ** 2)
    d_road = np.sqrt((c[:, 0] - 0.26) ** 2 + (c[:, 1] - 0.28) ** 2 + (c[:, 2] - 0.32) ** 2)
    is_deck_splat = (after_scene.opacities > 0.35) & ((d_wood < 0.28) | (d_road < 0.16))

    # Probe deck solidity along y in [-0.24, +0.24], x in [-0.08, 0.08], z = 0.22
    ys = np.linspace(-0.24, 0.24, 13, dtype=np.float32)
    xs = np.array([-0.06, 0.0, 0.06], dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    deck_pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.22, dtype=np.float32)], axis=1)

    # Probe strictly over open sunken canyon (y in [-0.16, 0.16]) for before-edit air check
    ys_mid = np.linspace(-0.16, 0.16, 9, dtype=np.float32)
    gxm, gym = np.meshgrid(xs, ys_mid, indexing="ij")
    mid_canyon_pts = np.stack([gxm.ravel(), gym.ravel(), np.full(gxm.size, 0.22, dtype=np.float32)], axis=1)

    before_deck = float(np.mean(eval_density_field_3d(init_sc, mid_canyon_pts) >= 0.45))
    after_deck_dens = eval_density_field_3d(after_scene, deck_pts, splat_mask=is_deck_splat).reshape(len(xs), len(ys))
    # Every cross-section y along the canyon must have deck density >= 0.50 at center or across span
    span_supported = float(np.mean(np.max(after_deck_dens, axis=0) >= 0.50))
    deck_solid_frac = float(np.mean(after_deck_dens >= 0.45))

    # 2. Walkable headroom above deck across FULL bridge width x in {-0.10, 0.0, +0.10}, z in [0.38, 0.52]
    head_pts = np.array(
        [
            [xx, float(yy), zz]
            for xx in (-0.10, 0.0, 0.10)
            for yy in np.linspace(-0.22, 0.22, 7)
            for zz in (0.38, 0.52)
        ],
        dtype=np.float32,
    )
    headroom_clear_frac = float(np.mean(eval_density_field_3d(after_scene, head_pts) < 0.25))

    # 3. Held-out 6-view pooled-MSE PSNR (both full reference and background outside bridge)
    cams = make_grading_cameras(size=render_size)
    ref_psnr, ref_min_psnr, ref_per_view, _ = _multiview_psnr(after_scene, ref_sc, cams)

    bg_mses: list[float] = []
    bg_psnr_vals: list[float] = []
    for cam in cams:
        im_init = render_3dgs(init_sc, cam)
        im_ref = render_3dgs(ref_sc, cam)
        im_after = render_3dgs(after_scene, cam)
        bg_px = np.max(np.abs(im_ref - im_init), axis=-1) < 0.03
        if np.any(bg_px):
            mse_v = float(np.mean((im_init[bg_px] - im_after[bg_px]) ** 2))
            bg_mses.append(mse_v)
            bg_psnr_vals.append(compute_psnr(im_init[bg_px], im_after[bg_px]))
    pooled_bg_mse = float(np.mean(bg_mses)) if bg_mses else 1.0
    bg_6view_psnr = 100.0 if pooled_bg_mse <= 1e-10 else float(-10.0 * math.log10(pooled_bg_mse))
    bg_min_psnr = float(min(bg_psnr_vals)) if bg_psnr_vals else 0.0

    success = bool(
        before_deck < 0.20
        and span_supported >= 0.92
        and deck_solid_frac >= 0.75
        and headroom_clear_frac >= 0.90
        and bg_6view_psnr >= 28.0
        and bg_min_psnr >= 26.0
        and ref_psnr >= 25.0
    )
    return {
        "task_id": task_spec["task_id"],
        "family": "topology_3d",
        "success": success,
        "primary_score": 1.0 if success else 0.0,
        "before_deck_fraction": round(before_deck, 4),
        "span_supported_fraction": round(span_supported, 4),
        "deck_solid_fraction": round(deck_solid_frac, 4),
        "headroom_clear_fraction": round(headroom_clear_frac, 4),
        "bg_6view_psnr_db": round(bg_6view_psnr, 2),
        "bg_min_view_psnr_db": round(bg_min_psnr, 2),
        "ref_6view_psnr_db": round(ref_psnr, 2),
        "ref_min_view_psnr_db": round(ref_min_psnr, 2),
        "ref_per_view_psnr_db": ref_per_view,
        "n_splats_before": init_sc.n_splats,
        "n_splats_after": after_scene.n_splats,
    }


def score_m3_se3_sofa(
    task_spec: dict[str, Any],
    after_scene: SplatScene3D,
    *,
    render_size: int = 160,
) -> dict[str, Any]:
    """Grade rigid SE(3) translation + 60-deg yaw rotation via 6-view IoU/PSNR, 3D SO(3) covariance, & 3D collision."""
    init_sc: SplatScene3D = task_spec["initial_scene"]
    ref_sc: SplatScene3D = task_spec["reference_scene"]
    obs_mask: np.ndarray = task_spec["obstacle_mask"]
    sofa_mask: np.ndarray = task_spec["sofa_mask"]

    # Identify coral-red sofa splats in after_scene
    c = after_scene.colors
    red_after_splats = (
        (after_scene.opacities > 0.30)
        & (c[:, 0] > 0.62)
        & (c[:, 1] < 0.38)
        & (c[:, 2] < 0.34)
    )

    # 1. 3D old-zone cleared check (probe original sofa splat centers)
    old_pts = init_sc.means[sofa_mask]
    old_dens_after = eval_density_field_3d(after_scene, old_pts, splat_mask=red_after_splats)
    old_cleared_frac = float(np.mean(old_dens_after < 0.20))

    # 2. 3D collision check against walls, teal counter, and oak table!
    obs_pts = init_sc.means[obs_mask]
    coll_dens = eval_density_field_3d(after_scene, obs_pts, splat_mask=red_after_splats)
    collision_frac = float(np.mean(coll_dens >= 0.20))
    collision_free = collision_frac <= 0.02

    # 3. Direct 3D SO(3) principal-axis orientation verification (catches rotating means without rotating quats!)
    ref_means = ref_sc.means[sofa_mask]
    ref_covs = compute_covariances_3d(ref_sc.scales[sofa_mask], ref_sc.quats[sofa_mask])
    # Extract principal axis (eigenvector of largest eigenvalue) of each elongated reference sofa splat
    after_red_idx = np.where(red_after_splats)[0]
    axis_errors_deg: list[float] = []
    if len(after_red_idx) >= len(ref_means) // 2:
        aft_means = after_scene.means[after_red_idx]
        aft_covs = compute_covariances_3d(after_scene.scales[after_red_idx], after_scene.quats[after_red_idx])
        for ri in range(len(ref_means)):
            dists = np.linalg.norm(aft_means - ref_means[ri : ri + 1], axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 0.14:
                axis_errors_deg.append(90.0)
                continue
            _, ev_r = np.linalg.eigh(ref_covs[ri])
            _, ev_a = np.linalg.eigh(aft_covs[j])
            v_r = ev_r[:, 2]  # major principal axis
            v_a = ev_a[:, 2]
            cos_ang = float(np.clip(abs(np.dot(v_r, v_a)), 0.0, 1.0))
            axis_errors_deg.append(math.degrees(math.acos(cos_ang)))
        mean_axis_err_deg = float(np.mean(axis_errors_deg))
    else:
        mean_axis_err_deg = 90.0
    quat_aligned = mean_axis_err_deg <= 15.0

    # 4. Held-out 6-view pooled-MSE & worst-view PSNR + red-sofa silhouette IoU against exact SE(3) reference!
    cams = make_grading_cameras(size=render_size)
    ref_psnr, ref_min_psnr, ref_per_view, _ = _multiview_psnr(after_scene, ref_sc, cams)

    ious: list[float] = []
    for cam in cams:
        im_ref = render_3dgs(ref_sc, cam)
        im_aft = render_3dgs(after_scene, cam)
        m_ref = (im_ref[..., 0] > 0.55) & ((im_ref[..., 0] - im_ref[..., 1]) > 0.30) & (im_ref[..., 2] < 0.38)
        m_aft = (im_aft[..., 0] > 0.55) & ((im_aft[..., 0] - im_aft[..., 1]) > 0.30) & (im_aft[..., 2] < 0.38)
        inter = int(np.sum(m_ref & m_aft))
        union = int(np.sum(m_ref | m_aft))
        if union > 0:
            ious.append(inter / union)
    mean_6view_iou = float(np.mean(ious)) if ious else 0.0

    success = bool(
        old_cleared_frac >= 0.90
        and collision_free
        and quat_aligned
        and mean_6view_iou >= 0.72
        and ref_psnr >= 27.0
        and ref_min_psnr >= 25.0
    )
    return {
        "task_id": task_spec["task_id"],
        "family": "se3_3d",
        "success": success,
        "primary_score": 1.0 if success else 0.0,
        "old_cleared_fraction": round(old_cleared_frac, 4),
        "collision_fraction": round(collision_frac, 4),
        "collision_free": collision_free,
        "mean_principal_axis_err_deg": round(mean_axis_err_deg, 2),
        "quat_aligned": quat_aligned,
        "mean_6view_sofa_iou": round(mean_6view_iou, 4),
        "ref_6view_psnr_db": round(ref_psnr, 2),
        "ref_min_view_psnr_db": round(ref_min_psnr, 2),
        "ref_per_view_psnr_db": ref_per_view,
        "n_splats_before": init_sc.n_splats,
        "n_splats_after": after_scene.n_splats,
    }


def run_trivial_3d_intruder_baselines(task_spec: dict[str, Any]) -> dict[str, float]:
    """Run blind trivial tensor baselines on `courtyard_3d_intruder` to guarantee zero leaks."""
    sc: SplatScene3D = task_spec["initial_scene"]
    dmask: np.ndarray = task_spec["defect_mask"]

    def _f1(pred: np.ndarray) -> float:
        tp = int(np.sum(pred & dmask))
        fp = int(np.sum(pred & (~dmask)))
        fn = int(np.sum((~pred) & dmask))
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        return round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4)

    # 1. Scale outlier (> 90th percentile max scale)
    max_s = np.max(sc.scales, axis=1)
    f1_scale = _f1(max_s > np.quantile(max_s, 0.90))
    # 2. High-Z floating filter (z > 0.25)
    f1_z_high = _f1(sc.means[:, 2] > 0.25)
    # 3. Opacity outlier (> 90th percentile) & exact ceiling clip (>= 0.979)
    f1_op_hi = _f1(sc.opacities > np.quantile(sc.opacities, 0.90))
    f1_op_clip = _f1(sc.opacities >= 0.979)
    # 4. Quaternion tilt leak (hypot(qx, qy) > 0.016)
    tilt = np.hypot(sc.quats[:, 1], sc.quats[:, 2])
    f1_quat_tilt = _f1(tilt > 0.016)
    # 5. Unique-color (magenta/purple) blind filter AND global RGB-rarity top-24 filter
    f1_magenta = _f1((np.minimum(sc.colors[:, 0], sc.colors[:, 2]) - sc.colors[:, 1]) > 0.20)
    d_col = np.linalg.norm(sc.colors[:, None, :] - sc.colors[None, :, :], axis=-1)
    np.fill_diagonal(d_col, np.inf)
    col_8nn = np.mean(np.sort(d_col, axis=1)[:, :8], axis=1)
    top_rare_col = np.zeros(sc.n_splats, dtype=bool)
    top_rare_col[np.argsort(col_8nn)[-24:]] = True
    f1_rare_col = _f1(top_rare_col)
    # 6. Exact-coordinate clipping filter (any coordinate appearing >= 3 times)
    dup_coord = np.zeros(sc.n_splats, dtype=bool)
    for ax in range(3):
        vals, cnts = np.unique(np.round(sc.means[:, ax], 5), return_counts=True)
        bad_vals = vals[cnts >= 3]
        if len(bad_vals):
            dup_coord |= np.isin(np.round(sc.means[:, ax], 5), bad_vals)
    f1_clip = _f1(dup_coord)
    # 7. KNN spatial-color distance outlier (top 24 farthest from 8-NN spatial neighbors in RGB)
    d_pos = np.linalg.norm(sc.means[:, None, :] - sc.means[None, :, :], axis=-1)
    np.fill_diagonal(d_pos, np.inf)
    nn_idx = np.argsort(d_pos, axis=1)[:, :8]
    nn_col = np.mean(sc.colors[nn_idx], axis=1)
    col_diff = np.linalg.norm(sc.colors - nn_col, axis=1)
    top_k = np.zeros(sc.n_splats, dtype=bool)
    top_k[np.argsort(col_diff)[-24:]] = True
    f1_knn_col = _f1(top_k)

    # 8. Exact duplicate (quat, color) leak check
    q_rows = [tuple(np.round(r, 6).tolist()) for r in sc.quats]
    c_rows = [tuple(np.round(r, 6).tolist()) for r in sc.colors]
    q_counts: dict[tuple[float, ...], int] = {}
    c_counts: dict[tuple[float, ...], int] = {}
    for qr, cr in zip(q_rows, c_rows, strict=True):
        q_counts[qr] = q_counts.get(qr, 0) + 1
        c_counts[cr] = c_counts.get(cr, 0) + 1
    dup_qc = np.array(
        [q_counts[qr] > 1 and c_counts[cr] > 1 for qr, cr in zip(q_rows, c_rows, strict=True)],
        dtype=bool,
    )
    f1_dup_qc = _f1(dup_qc)
    # 9. Local 8-NN scale-std outlier (detects mixed donor scale variance!)
    nn_scale_std = np.mean(np.std(sc.scales[nn_idx], axis=1), axis=1)
    top_sc_std = np.zeros(sc.n_splats, dtype=bool)
    top_sc_std[np.argsort(nn_scale_std)[-24:]] = True
    f1_local_scale_std = _f1(top_sc_std)

    return {
        "scale_p90": f1_scale,
        "z_above_025": f1_z_high,
        "opacity_p90": f1_op_hi,
        "opacity_clip_098": f1_op_clip,
        "quat_tilt": f1_quat_tilt,
        "color_magenta": f1_magenta,
        "color_global_rare_top24": f1_rare_col,
        "exact_coord_clip": f1_clip,
        "knn_spatial_color_top24": f1_knn_col,
        "dup_quat_color": f1_dup_qc,
        "local_scale_std_top24": f1_local_scale_std,
    }


def build_all_m3_tasks(seed_base: int = 301) -> list[dict[str, Any]]:
    return [
        build_courtyard_3d_intruder_task(seed=seed_base),
        build_gallery_wall_3d_scenes(seed=seed_base + 1),
        build_canyon_bridge_3d_scenes(seed=seed_base + 2),
        build_studio_loft_3d_sofa_task(seed=seed_base + 3),
    ]

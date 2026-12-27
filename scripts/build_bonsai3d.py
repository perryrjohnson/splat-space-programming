"""Build real-world Multi-View 3DGS benchmark dataset from Mip-NeRF 360 Bonsai.

Source asset:
- Real-world 3D Gaussian Splatting reconstruction of the Mip-NeRF 360 "bonsai" scene
  (Barron et al. 2022; pre-trained `.splat` hosted via `huggingface.co/datasets/dylanebert/3dgs`).
- Curated real 3D Gaussian splats (tablecloth + wooden stand + pot + bonsai), cleaned of
  stray dust, aligned to the wooden stand's exact minimum-area bounding rectangle, transformed
  by a deterministic unrectified 3D world pose (~6.4 deg tilt, non-zero translation, non-axis-aligned
  yaw), quantized identically to `.splat` 1/255 RGBA & u8-quaternion steps, and globally shuffled.

Produces 3 zero-hint real-3DGS scenes in `data/phase5b_real3d/`, ALL with identical total
splat count `N = 14,913` (preventing splat-count leaks between tasks):
1. `bonsai_clean.npz`      (N=14,913) — clean paired false-positive control
2. `bonsai_floaters.npz`   (N=14,913 = 14,673 real + 240 floaters) — 3 mid-air floater clouds
3. `bonsai_grounding.npz`  (N=14,913 = 14,723 real + 190 lantern)  — tilted floating ceramic lantern

Also writes paired clean reference scenes (`bonsai_floaters_clean_target.npz`,
`bonsai_grounding_clean_base.npz`), `manifest.json` (offline ground truth only), and
multi-view preview contact sheets under `data/phase5b_real3d/previews/`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from splat_space.gs3d.renderer import Camera3D, render_3dgs, save_multiview_sheet
from splat_space.gs3d.scene import (
    SplatScene3D,
    load_splat_binary,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    rotmat_to_quat,
    scene3d_sha256,
)
from splat_space.upstream import BONSAI_UPSTREAM_SHA256, verify_asset_sha256

RAW_SPLAT_DEFAULT = Path("data/phase5b_real3d/raw/bonsai-7k-mini.splat")
OUT_DIR_DEFAULT = Path("data/phase5b_real3d")
UNIFIED_TOTAL_SPLATS = 14_913


def quantize_u8_unit(arr: np.ndarray) -> np.ndarray:
    """Quantize `[0, 1]` float32 colors/opacities to exact `k/255` steps matching `.splat` storage."""
    return (np.round(np.clip(arr, 0.0, 1.0) * 255.0) / 255.0).astype(np.float32)


def quantize_splat_quats(quats: np.ndarray) -> np.ndarray:
    """Quantize unit quaternions through the exact `.splat` uint8 `(q*128 + 128)` pipeline."""
    q = normalize_quats(quats)
    q_u8 = np.clip(np.round(q * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    q_dec = (q_u8.astype(np.float32) - 128.0) / 128.0
    norms = np.linalg.norm(q_dec, axis=1, keepdims=True)
    q_safe = np.where(norms > 1e-4, q_dec, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    return normalize_quats(q_safe)


def _min_area_rect_long_axis(pts_2d: np.ndarray) -> np.ndarray:
    """Return unit 2D direction vector of the minimum-area bounding rectangle's long edge."""
    hull = ConvexHull(pts_2d)
    hpts = pts_2d[hull.vertices]
    best_area = float("inf")
    best_long = np.array([1.0, 0.0], dtype=np.float64)
    for i in range(len(hpts)):
        e = hpts[(i + 1) % len(hpts)] - hpts[i]
        en = float(np.linalg.norm(e))
        if en < 1e-8:
            continue
        ang = math.atan2(float(e[1]), float(e[0]))
        c, s = math.cos(-ang), math.sin(-ang)
        rx = hpts[:, 0] * c - hpts[:, 1] * s
        ry = hpts[:, 0] * s + hpts[:, 1] * c
        w = float(rx.max() - rx.min())
        h = float(ry.max() - ry.min())
        area = w * h
        if area < best_area:
            best_area = area
            long_ang = ang if w >= h else ang + 0.5 * math.pi
            best_long = np.array([math.cos(long_ang), math.sin(long_ang)], dtype=np.float64)
    return best_long / np.linalg.norm(best_long)


def curate_canonical_bonsai(
    raw_path: Path,
    *,
    n_target: int = UNIFIED_TOTAL_SPLATS,
    world_scale: float = 0.55,
    seed: int = 501,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract, tabletop-align, clean, and stratify real Mip-NeRF 360 Bonsai splats.

    Canonical frame:
    - Tabletop median plane at z = 0 (+Z_canon = outward tabletop normal)
    - +X_canon aligned with the wooden slatted stand's exact minimum-area bounding rectangle long edge
    - Origin at wooden stand XY center projected onto z = 0
    """
    pos, scale, quats, alpha, rgb = load_splat_binary(raw_path)
    raw_count = len(pos)

    # 1. Locate pink cherry blossoms and fit exact purple tablecloth horizontal plane
    r_ch, g_ch, b_ch = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    pink = (r_ch > 0.55) & (b_ch > 0.40) & (r_ch > g_ch + 0.08) & (alpha > 0.35)
    pink_c = np.median(pos[pink], axis=0)

    up0 = np.array([0.0451, -0.9987, 0.0218], dtype=np.float64)
    up0 /= np.linalg.norm(up0)
    z0 = (pos - pink_c[None, :]) @ up0
    d_p = np.linalg.norm(pos - pink_c[None, :], axis=1)

    cloth_m = (d_p < 2.6) & (z0 > -1.88) & (z0 < -1.62) & (alpha > 0.25) & (np.max(scale, axis=1) < 0.18)
    pts_c = pos[cloth_m].astype(np.float64)
    rng = np.random.default_rng(seed)

    best_inl = -1
    best_n = up0.copy()
    best_p0 = pts_c[0].copy()
    for _ in range(1200):
        i3 = rng.choice(len(pts_c), 3, replace=False)
        p0, p1, p2 = pts_c[i3]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-5:
            continue
        n /= nn
        if float(np.dot(n, up0)) < 0.0:
            n = -n
        if float(np.dot(n, up0)) < 0.90:
            continue
        inl = int(np.sum(np.abs((pts_c - p0) @ n) < 0.025))
        if inl > best_inl:
            best_inl = inl
            best_n = n
            best_p0 = p0

    inliers = pts_c[np.abs((pts_c - best_p0) @ best_n) < 0.03]
    p_mean = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - p_mean, full_matrices=False)
    n_up = vt[-1]
    if float(np.dot(n_up, up0)) < 0.0:
        n_up = -n_up

    # Temporary Z-up frame centered on tabletop under pink blossoms
    origin_tmp = pink_c.astype(np.float64) - float(np.dot(pink_c - p_mean, n_up)) * n_up
    x_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = x_hint - float(np.dot(x_hint, n_up)) * n_up
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(n_up, x_ax)
    r_tmp = np.stack([x_ax, y_ax, n_up], axis=0)

    pos_tmp = (pos.astype(np.float64) - origin_tmp[None, :]) @ r_tmp.T
    r_xy_tmp = np.hypot(pos_tmp[:, 0], pos_tmp[:, 1])

    # 2. Measure the wooden slatted stand's exact XY center & minimum-area rectangle long axis!
    # In unscaled coords, wooden stand sits in z_tmp in [0.11, 0.45] (scaled: [0.06, 0.25])
    stand_m = (
        (pos_tmp[:, 2] >= 0.11)
        & (pos_tmp[:, 2] <= 0.45)
        & (r_xy_tmp <= 1.2)
        & (alpha > 0.25)
        & (np.max(scale, axis=1) < 0.15)
    )
    stand_xy = pos_tmp[stand_m, :2]
    stand_center_xy = np.median(stand_xy, axis=0)
    long_dir_2d = _min_area_rect_long_axis(stand_xy)
    # Canonical sign choice so long_dir_2d points consistently along negative X_tmp
    if long_dir_2d[0] > 0.0:
        long_dir_2d = -long_dir_2d
    short_dir_2d = np.array([-long_dir_2d[1], long_dir_2d[0]], dtype=np.float64)

    r_yaw = np.array(
        [
            [long_dir_2d[0], long_dir_2d[1], 0.0],
            [short_dir_2d[0], short_dir_2d[1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    r_canon = r_yaw @ r_tmp
    origin_world = origin_tmp + r_tmp.T @ np.array([stand_center_xy[0], stand_center_xy[1], 0.0], dtype=np.float64)
    q_canon = rotmat_to_quat(r_canon)

    pos_c = ((pos.astype(np.float64) - origin_world[None, :]) @ r_canon.T).astype(np.float32) * float(world_scale)
    scale_c = (scale * float(world_scale)).astype(np.float32)
    quats_c = quat_mul(q_canon[None, :], quats)

    # 3. Crop cleanly around the square purple tabletop + full Bonsai tree
    r_xy = np.hypot(pos_c[:, 0], pos_c[:, 1])
    max_sc = np.max(scale_c, axis=1)
    tbl_scale_ok = (pos_c[:, 2] >= 0.055) | (max_sc <= 0.055)
    keep = (
        (r_xy <= 1.02)
        & (pos_c[:, 2] >= -0.05)
        & (pos_c[:, 2] <= 1.25)
        & (alpha >= 0.14)
        & (max_sc <= 0.095)
        & tbl_scale_ok
        & (np.min(scale_c, axis=1) >= 2.0e-4)
    )
    idx = np.where(keep)[0]

    # 4. Remove disconnected stray mid-air dust splats so the clean base scan is 100% floater-free
    tree = cKDTree(pos_c[idx])
    dists, _ = tree.query(pos_c[idx], k=7)
    idx = idx[dists[:, 6] <= 0.055]

    tree2 = cKDTree(pos_c[idx])
    pairs = tree2.query_pairs(r=0.065, output_type="ndarray")
    n_cur = len(idx)
    if len(pairs) > 0:
        graph = csr_matrix(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(n_cur, n_cur),
        )
        _, labels = connected_components(graph, directed=False)
        vals, counts = np.unique(labels, return_counts=True)
        main_label = vals[int(np.argmax(counts))]
        idx = idx[labels == main_label]

    # 5. Stratified importance sampling to `n_target` real 3DGS splats
    z_idx = pos_c[idx, 2]
    vol23 = np.prod(scale_c[idx], axis=1) ** (2.0 / 3.0)
    imp = alpha[idx] * np.clip(vol23, 1e-6, 0.008)

    m_tbl = z_idx < 0.06
    m_stand = (z_idx >= 0.06) & (z_idx < 0.42)
    m_tree = z_idx >= 0.42

    n_tbl = min(round(n_target * 0.365), int(m_tbl.sum()))
    n_stand = min(round(n_target * 0.168), int(m_stand.sum()))
    n_tree = min(n_target - n_tbl - n_stand, int(m_tree.sum()))
    sel = np.concatenate(
        [
            idx[m_tbl][np.argsort(imp[m_tbl])[-n_tbl:]],
            idx[m_stand][np.argsort(imp[m_stand])[-n_stand:]],
            idx[m_tree][np.argsort(imp[m_tree])[-n_tree:]],
        ]
    )
    if len(sel) < n_target:
        sel_set = set(sel.tolist())
        rem = np.array([i for i in idx if i not in sel_set], dtype=np.int64)
        rem_imp = alpha[rem] * np.clip(np.prod(scale_c[rem], axis=1) ** (2.0 / 3.0), 1e-6, 0.008)
        extra = rem[np.argsort(rem_imp)[-(n_target - len(sel)) :]]
        sel = np.concatenate([sel, extra])
    sel = sel[:n_target]

    canon_splats = {
        "means": pos_c[sel].astype(np.float32),
        "scales": np.clip(scale_c[sel], 2.0e-4, 2.0).astype(np.float32),
        "quats": quats_c[sel].astype(np.float32),
        "opacities": quantize_u8_unit(alpha[sel]),
        "colors": quantize_u8_unit(rgb[sel]),
    }

    # Exact canonical tabletop Z median = 0.0
    c_means = canon_splats["means"]
    c_tbl_mask = c_means[:, 2] < 0.06
    tbl_z_med = float(np.median(c_means[c_tbl_mask, 2]))
    c_means[:, 2] -= tbl_z_med

    c_tbl = c_means[c_means[:, 2] < 0.07]
    c_obj = c_means[c_means[:, 2] >= 0.07]
    c_stand = c_means[(c_means[:, 2] >= 0.07) & (c_means[:, 2] < 0.36)]

    meta = {
        "raw_splat_count": raw_count,
        "n_splats": len(sel),
        "world_scale": float(world_scale),
        "table_z_std_canon": round(float(np.std(c_tbl[:, 2])), 5),
        "table_u_range": [round(float(np.quantile(c_tbl[:, 0], 0.01)), 4), round(float(np.quantile(c_tbl[:, 0], 0.99)), 4)],
        "table_v_range": [round(float(np.quantile(c_tbl[:, 1], 0.01)), 4), round(float(np.quantile(c_tbl[:, 1], 0.99)), 4)],
        "stand_u_range": [round(float(np.quantile(c_stand[:, 0], 0.02)), 4), round(float(np.quantile(c_stand[:, 0], 0.98)), 4)],
        "stand_v_range": [round(float(np.quantile(c_stand[:, 1], 0.02)), 4), round(float(np.quantile(c_stand[:, 1], 0.98)), 4)],
        "bonsai_z_max_canon": round(float(np.max(c_obj[:, 2])), 4),
    }
    return canon_splats, meta


def make_world_transform() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic realistic unrectified COLMAP-like rigid transform `(R_w, q_w, t_w)`."""
    q_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(34.0))
    tilt_axis = np.array([0.82, -0.57, 0.0], dtype=np.float64)
    tilt_axis /= np.linalg.norm(tilt_axis)
    q_tilt = quat_from_axis_angle(tilt_axis, math.radians(6.4))
    q_w = quat_mul(q_tilt, q_yaw)
    r_w = quat_to_rotmat(q_w).astype(np.float32)
    t_w = np.array([0.11, -0.08, 0.14], dtype=np.float32)
    return r_w, q_w, t_w


def apply_rigid_transform(
    splats: dict[str, np.ndarray],
    r_mat: np.ndarray,
    q_rot: np.ndarray,
    t_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    """Apply exact SE(3) rigid transform `(R, t)` to both `means` and `quats`."""
    return {
        "means": (splats["means"] @ r_mat.T + t_vec[None, :]).astype(np.float32),
        "scales": splats["scales"].copy(),
        "quats": quat_mul(q_rot[None, :], splats["quats"]),
        "opacities": splats["opacities"].copy(),
        "colors": splats["colors"].copy(),
    }


def make_floater_clouds_canon(
    base_means_canon: np.ndarray,
    *,
    seed: int = 502,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Generate 3 realistic multi-view 3DGS mid-air floater clouds in canonical frame.

    Uses mixed realistic 3DGS floater colors matching colors present in the real scene,
    quantized to exact 1/255 RGBA and `.splat` quaternion steps (zero quantization fingerprint!),
    with guaranteed 3D spatial clearance >= 0.13 from every real Bonsai/table splat.
    """
    rng = np.random.default_rng(seed)
    tree = cKDTree(base_means_canon)

    cloud_specs = [
        {
            "name": "floater_cloud_se_haze",
            "center": np.array([0.52, -0.44, 0.56], dtype=np.float32),
            "spread": np.array([0.075, 0.065, 0.085], dtype=np.float32),
            "count": 82,
            "palette": [
                (0.68, 0.60, 0.66),
                (0.55, 0.50, 0.58),
                (0.76, 0.72, 0.75),
            ],
        },
        {
            "name": "floater_cloud_nw_streak",
            "center": np.array([-0.58, 0.42, 0.62], dtype=np.float32),
            "spread": np.array([0.085, 0.060, 0.070], dtype=np.float32),
            "count": 80,
            "palette": [
                (0.82, 0.85, 0.88),
                (0.70, 0.74, 0.79),
                (0.62, 0.54, 0.62),
            ],
        },
        {
            "name": "floater_cloud_ne_smudge",
            "center": np.array([0.48, 0.48, 0.38], dtype=np.float32),
            "spread": np.array([0.065, 0.070, 0.065], dtype=np.float32),
            "count": 78,
            "palette": [
                (0.46, 0.36, 0.30),
                (0.58, 0.50, 0.44),
                (0.36, 0.31, 0.38),
            ],
        },
    ]

    all_means, all_scales, all_quats, all_ops, all_cols = [], [], [], [], []
    cloud_meta = []

    for spec in cloud_specs:
        c = spec["center"]
        sp = spec["spread"]
        target_k = int(spec["count"])
        pal = np.asarray(spec["palette"], dtype=np.float32)

        pts = []
        attempts = 0
        while len(pts) < target_k and attempts < target_k * 20:
            attempts += 1
            cand = c + rng.normal(0.0, 1.0, size=3).astype(np.float32) * sp
            if float(np.linalg.norm((cand - c) / sp)) > 2.0:
                continue
            d_min, _ = tree.query(cand, k=1)
            if float(d_min) < 0.13:
                continue
            pts.append(cand)
        pts_arr = np.asarray(pts, dtype=np.float32)
        if len(pts_arr) != target_k:
            raise RuntimeError(f"Could not sample {target_k} clear splats for {spec['name']} (got {len(pts_arr)})")

        sc = np.column_stack(
            [
                rng.uniform(0.016, 0.044, size=target_k),
                rng.uniform(0.010, 0.032, size=target_k),
                rng.uniform(0.005, 0.018, size=target_k),
            ]
        ).astype(np.float32)
        q_rand = quantize_splat_quats(rng.normal(size=(target_k, 4)).astype(np.float32))
        ops = quantize_u8_unit(rng.uniform(0.38, 0.86, size=target_k).astype(np.float32))
        pal_idx = rng.integers(0, len(pal), size=target_k)
        cols = quantize_u8_unit(
            np.clip(pal[pal_idx] + rng.normal(0.0, 0.04, size=(target_k, 3)), 0.03, 0.98).astype(np.float32)
        )

        d_check, _ = tree.query(pts_arr, k=1)
        cloud_meta.append(
            {
                "name": spec["name"],
                "center_canon": [round(float(v), 4) for v in c],
                "count": target_k,
                "min_clearance_to_bonsai": round(float(np.min(d_check)), 4),
            }
        )
        all_means.append(pts_arr)
        all_scales.append(sc)
        all_quats.append(q_rand)
        all_ops.append(ops)
        all_cols.append(cols)

    return (
        {
            "means": np.concatenate(all_means, axis=0),
            "scales": np.concatenate(all_scales, axis=0),
            "quats": np.concatenate(all_quats, axis=0),
            "opacities": np.concatenate(all_ops, axis=0),
            "colors": np.concatenate(all_cols, axis=0),
        },
        cloud_meta,
    )


def make_ceramic_lantern_local(*, seed: int = 503) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build a crisp asymmetric 3D ceramic tea lantern (190 splats) in its local frame.

    All colors/opacities quantized to exact 1/255 steps and quats to `.splat` u8 precision
    so no floating-point quantization fingerprint exists between lantern and real Bonsai splats.
    """
    rng = np.random.default_rng(seed)
    means_l, scales_l, quats_l, ops_l, cols_l = [], [], [], [], []
    part_labels: list[str] = []

    def add_box_surface(
        x_lo: float,
        x_hi: float,
        y_lo: float,
        y_hi: float,
        z_lo: float,
        z_hi: float,
        nx: int,
        ny: int,
        nz: int,
        base_rgb: tuple[float, float, float],
        part: str,
        scale_xy: float = 0.018,
        scale_z: float = 0.009,
    ) -> None:
        xs = np.linspace(x_lo + 0.008, x_hi - 0.008, nx)
        ys = np.linspace(y_lo + 0.008, y_hi - 0.008, ny)
        zs = np.linspace(z_lo + 0.007, z_hi - 0.007, nz)
        pts = []
        qs = []
        scs = []
        for z_f in (z_lo + 0.007, z_hi - 0.007):
            for xv in xs:
                for yv in ys:
                    pts.append((xv, yv, z_f))
                    qs.append((1.0, 0.0, 0.0, 0.0))
                    scs.append((scale_xy, scale_xy * 0.85, scale_z))
        q_y = tuple(float(v) for v in quat_from_axis_angle((1.0, 0.0, 0.0), math.pi / 2.0))
        for y_f in (y_lo + 0.007, y_hi - 0.007):
            for xv in xs:
                for zv in zs:
                    pts.append((xv, y_f, zv))
                    qs.append(q_y)
                    scs.append((scale_xy, scale_xy * 0.75, scale_z))
        q_x = tuple(float(v) for v in quat_from_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0))
        for x_f in (x_lo + 0.007, x_hi - 0.007):
            for yv in ys[1:-1] if len(ys) > 2 else ys:
                for zv in zs:
                    pts.append((x_f, yv, zv))
                    qs.append(q_x)
                    scs.append((scale_xy * 0.75, scale_xy, scale_z))

        p_arr = np.asarray(pts, dtype=np.float32)
        p_arr += rng.normal(0.0, 0.0012, size=p_arr.shape).astype(np.float32)
        k = len(p_arr)
        col = quantize_u8_unit(
            np.clip(
                np.asarray(base_rgb, dtype=np.float32)[None, :] + rng.normal(0.0, 0.025, size=(k, 3)),
                0.03,
                0.98,
            ).astype(np.float32)
        )
        ops = quantize_u8_unit(rng.uniform(0.90, 0.96, size=k).astype(np.float32))
        # Per-splat organic scale jitter (+/-14%) and tangent-plane twist + small tilt jitter
        # so NO two lantern splats share an identical quaternion or constant scale_z.
        scs_arr = np.asarray(scs, dtype=np.float32) * rng.uniform(0.86, 1.14, size=(k, 3)).astype(np.float32)
        qs_arr = np.asarray(qs, dtype=np.float32)
        jittered_q = np.empty_like(qs_arr)
        for j in range(k):
            # Random full in-plane spin around local thin axis Z (destroys yaw cue while staying tangent!)
            q_spin = quat_from_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-math.pi, math.pi)))
            # Small random 3D tilt jitter (2-7 deg)
            ax = rng.normal(size=3)
            ax /= max(float(np.linalg.norm(ax)), 1e-8)
            q_tilt = quat_from_axis_angle(ax, math.radians(float(rng.uniform(2.0, 7.0))))
            # Apply local spin/tilt in local face frame: q_final = q_face * q_tilt * q_spin
            jittered_q[j] = quat_mul(qs_arr[j], quat_mul(q_tilt, q_spin))
        means_l.append(p_arr)
        scales_l.append(scs_arr)
        quats_l.append(quantize_splat_quats(jittered_q))
        ops_l.append(ops)
        cols_l.append(col)
        part_labels.extend([part] * k)

    add_box_surface(-0.12, 0.12, -0.06, 0.06, 0.00, 0.045, 6, 3, 2, (0.14, 0.16, 0.19), "base", 0.022, 0.009)
    add_box_surface(-0.07, 0.07, -0.045, 0.045, 0.045, 0.145, 4, 3, 3, (0.74, 0.56, 0.42), "body", 0.020, 0.009)
    add_box_surface(-0.065, 0.065, -0.042, 0.042, 0.145, 0.215, 4, 3, 2, (0.98, 0.76, 0.24), "amber_top", 0.019, 0.009)
    add_box_surface(-0.088, 0.088, -0.052, 0.052, 0.215, 0.240, 4, 2, 1, (0.16, 0.18, 0.22), "cap", 0.020, 0.008)

    lantern = {
        "means": np.concatenate(means_l, axis=0),
        "scales": np.concatenate(scales_l, axis=0),
        "quats": np.concatenate(quats_l, axis=0),
        "opacities": np.concatenate(ops_l, axis=0),
        "colors": np.concatenate(cols_l, axis=0),
    }
    z_min = float(np.min(lantern["means"][:, 2]))
    lantern["means"][:, 2] -= z_min - 0.008

    meta = {
        "n_splats": len(lantern["means"]),
        "base_half_length": 0.12,
        "base_half_width": 0.06,
        "total_height": round(float(np.max(lantern["means"][:, 2]) + 0.008), 4),
        "local_centroid": [round(float(v), 5) for v in lantern["means"].mean(axis=0)],
        "local_up": [0.0, 0.0, 1.0],
        "local_long": [1.0, 0.0, 0.0],
        "base_bottom_z_local": 0.0,
        "min_splat_z_local": round(float(np.min(lantern["means"][:, 2])), 5),
        "part_counts": {p: part_labels.count(p) for p in ("base", "body", "amber_top", "cap")},
    }
    return lantern, meta


def make_phase5b_cameras(
    *,
    size: int = 256,
) -> tuple[dict[str, Camera3D], tuple[Camera3D, ...]]:
    """Construct 5 world-frame agent cameras and 6 strictly distinct unseen orbit grading cameras.

    IMPORTANT (zero frame leakage): Every agent camera uses standard world Z-up `(0, 0, 1)`
    (or `(0, 1, 0)` for `top_down`), standard world azimuths, and a generic rounded world
    target `(0.05, -0.05, 0.50)` completely independent of the tilted `table_origin`,
    `table_normal`, `table_u_axis`, and `table_v_axis`!
    """
    target = np.array([0.05, -0.05, 0.50], dtype=np.float64)

    def world_cam(name: str, az_deg: float, elev_deg: float, radius: float) -> Camera3D:
        az = math.radians(az_deg)
        el = math.radians(elev_deg)
        eye = target + radius * np.array(
            [
                math.cos(el) * math.cos(az),
                math.cos(el) * math.sin(az),
                math.sin(el),
            ],
            dtype=np.float64,
        )
        up_vec = (0.0, 1.0, 0.0) if elev_deg > 80.0 else (0.0, 0.0, 1.0)
        return Camera3D(
            name=name,
            eye=tuple(round(float(v), 4) for v in eye),
            target=tuple(round(float(v), 4) for v in target),
            up=up_vec,
            fov_y_deg=44.0,
            width=size,
            height=size,
        )

    # 5 agent cameras at world azimuths {-45, 135, -90, 0, top}
    agent_cams = {
        c.name: c
        for c in (
            world_cam("iso_se", -45.0, 28.0, 2.30),
            world_cam("iso_nw", 135.0, 28.0, 2.30),
            world_cam("front", -90.0, 18.0, 2.40),
            world_cam("side_e", 0.0, 18.0, 2.40),
            world_cam("top_down", -90.0, 86.0, 2.60),
        )
    }
    # 6 unseen grading cameras strictly >= 24 deg away in azimuth/elevation from every agent camera!
    grading_cams = (
        world_cam("orbit_30", 30.0, 24.0, 2.32),
        world_cam("orbit_90", 90.0, 30.0, 2.26),
        world_cam("orbit_165", 165.0, 16.0, 2.38),
        world_cam("orbit_225", 225.0, 26.0, 2.30),
        world_cam("orbit_295", 295.0, 14.0, 2.42),
        world_cam("orbit_335", 335.0, 38.0, 2.24),
    )
    return agent_cams, grading_cams


def shuffle_combine(
    base: dict[str, np.ndarray],
    extra: dict[str, np.ndarray] | None,
    *,
    background: tuple[float, float, float],
    seed: int,
) -> tuple[SplatScene3D, np.ndarray]:
    """Concatenate `base` + optional `extra` splats and globally shuffle all row indices."""
    rng = np.random.default_rng(seed)
    n_base = len(base["means"])
    if extra is None:
        combined = {k: v.copy() for k, v in base.items()}
        is_extra = np.zeros(n_base, dtype=bool)
    else:
        n_ext = len(extra["means"])
        combined = {k: np.concatenate([base[k], extra[k]], axis=0) for k in base}
        is_extra = np.concatenate([np.zeros(n_base, dtype=bool), np.ones(n_ext, dtype=bool)])

    perm = rng.permutation(len(combined["means"]))
    shuffled = {k: v[perm] for k, v in combined.items()}
    extra_idx = np.where(is_extra[perm])[0].astype(np.int32)
    scene = SplatScene3D(
        means=shuffled["means"],
        scales=shuffled["scales"],
        quats=shuffled["quats"],
        opacities=shuffled["opacities"],
        colors=shuffled["colors"],
        background=background,
    )
    return scene, extra_idx


def _front_k_frac(idx_arr: np.ndarray) -> float:
    k = len(idx_arr)
    return round(float(np.mean(idx_arr < k)), 4) if k > 0 else 0.0


def build_phase5b_dataset(
    raw_path: Path = RAW_SPLAT_DEFAULT,
    out_dir: Path = OUT_DIR_DEFAULT,
    *,
    render_previews: bool = True,
) -> dict[str, Any]:
    """Build all 3 real-world Mip-NeRF 360 Bonsai 3DGS scenes (uniform N=14,913), manifest, and previews."""
    verify_asset_sha256(raw_path, BONSAI_UPSTREAM_SHA256["bonsai-7k-mini.splat"])
    out_dir.mkdir(parents=True, exist_ok=True)
    background = (0.13, 0.14, 0.17)

    r_w, q_w, t_w = make_world_transform()
    table_origin = t_w.astype(np.float64)
    table_u = (r_w @ np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float64)
    table_v = (r_w @ np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
    table_n = (r_w @ np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float64)

    # 1. Scene A: Clean Paired Control (N = 14,913 real splats)
    clean_canon, canon_meta = curate_canonical_bonsai(raw_path, n_target=UNIFIED_TOTAL_SPLATS, world_scale=0.55, seed=501)
    clean_world = apply_rigid_transform(clean_canon, r_w, q_w, t_w)
    clean_scene, _ = shuffle_combine(clean_world, None, background=background, seed=510)
    clean_path = clean_scene.save_npz(out_dir / "bonsai_clean.npz")

    # 2. Scene B: Mid-Air Multi-View Floater Clouds (N = 14,673 real + 240 floaters = 14,913!)
    floaters_base_canon, _ = curate_canonical_bonsai(
        raw_path, n_target=UNIFIED_TOTAL_SPLATS - 240, world_scale=0.55, seed=501
    )
    floaters_base_world = apply_rigid_transform(floaters_base_canon, r_w, q_w, t_w)
    floaters_clean_target, _ = shuffle_combine(floaters_base_world, None, background=background, seed=519)
    floaters_clean_path = floaters_clean_target.save_npz(out_dir / "bonsai_floaters_clean_target.npz")

    floaters_canon, floater_clouds_meta = make_floater_clouds_canon(floaters_base_canon["means"], seed=502)
    floaters_world = apply_rigid_transform(floaters_canon, r_w, q_w, t_w)
    floaters_scene, floater_idx = shuffle_combine(floaters_base_world, floaters_world, background=background, seed=520)
    assert floaters_scene.n_splats == UNIFIED_TOTAL_SPLATS
    floaters_path = floaters_scene.save_npz(out_dir / "bonsai_floaters.npz")
    np.save(out_dir / "bonsai_floaters_indices.npy", floater_idx)

    # 3. Scene C: Floating Tilted Ceramic Lantern (N = 14,723 real + 190 lantern = 14,913!)
    lantern_local, lantern_meta = make_ceramic_lantern_local(seed=503)
    n_lan = lantern_meta["n_splats"]
    grounding_base_canon, _ = curate_canonical_bonsai(
        raw_path, n_target=UNIFIED_TOTAL_SPLATS - n_lan, world_scale=0.55, seed=501
    )
    grounding_base_world = apply_rigid_transform(grounding_base_canon, r_w, q_w, t_w)
    grounding_clean_base, _ = shuffle_combine(grounding_base_world, None, background=background, seed=529)
    grounding_clean_path = grounding_clean_base.save_npz(out_dir / "bonsai_grounding_clean_base.npz")

    q_init_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(52.0))
    tilt_ax_l = np.array([0.64, 0.77, 0.0], dtype=np.float64)
    tilt_ax_l /= np.linalg.norm(tilt_ax_l)
    q_init_tilt = quat_from_axis_angle(tilt_ax_l, math.radians(48.0))
    q_init_canon = quat_mul(q_init_tilt, q_init_yaw)
    r_init_canon = quat_to_rotmat(q_init_canon).astype(np.float32)
    t_init_canon = np.array([0.40, -0.44, 0.70], dtype=np.float32)

    lantern_init_canon = apply_rigid_transform(lantern_local, r_init_canon, q_init_canon, t_init_canon)
    tree_base = cKDTree(grounding_base_canon["means"])
    d_init, _ = tree_base.query(lantern_init_canon["means"], k=1)
    min_init_clear = float(np.min(d_init))
    if min_init_clear < 0.14:
        raise RuntimeError(f"Initial floating lantern too close to Bonsai: {min_init_clear:.4f}")

    lantern_init_world = apply_rigid_transform(lantern_init_canon, r_w, q_w, t_w)
    grounding_scene, lantern_idx = shuffle_combine(
        grounding_base_world, lantern_init_world, background=background, seed=530
    )
    assert grounding_scene.n_splats == UNIFIED_TOTAL_SPLATS
    grounding_path = grounding_scene.save_npz(out_dir / "bonsai_grounding.npz")
    np.save(out_dir / "bonsai_grounding_lantern_indices.npy", lantern_idx)

    # Reference-oracle grounded scene on open front purple apron
    t_ref_canon = np.array([0.05, -0.55, 0.0], dtype=np.float32)
    q_ref_canon = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    r_ref_canon = np.eye(3, dtype=np.float32)
    lantern_ref_canon = apply_rigid_transform(lantern_local, r_ref_canon, q_ref_canon, t_ref_canon)

    tbl_pts_c = grounding_base_canon["means"][grounding_base_canon["means"][:, 2] < 0.07]
    obj_pts_c = grounding_base_canon["means"][grounding_base_canon["means"][:, 2] >= 0.07]
    tbl_tree_2d = cKDTree(tbl_pts_c[:, :2])
    obj_tree_3d = cKDTree(obj_pts_c)
    corners_2d = np.array(
        [[t_ref_canon[0] + dx, t_ref_canon[1] + dy] for dx in (-0.12, 0.12) for dy in (-0.06, 0.06)],
        dtype=np.float32,
    )
    corner_support = [len(tbl_tree_2d.query_ball_point(c2, r=0.10)) for c2 in corners_2d]
    ref_obj_clear = float(np.min(obj_tree_3d.query(lantern_ref_canon["means"], k=1)[0]))
    if min(corner_support) < 10 or ref_obj_clear < 0.08:
        raise RuntimeError(f"Reference tabletop spot invalid: support={corner_support}, clear={ref_obj_clear:.4f}")

    lantern_ref_world = apply_rigid_transform(lantern_ref_canon, r_w, q_w, t_w)
    ref_grounding_scene, _ = shuffle_combine(grounding_base_world, lantern_ref_world, background=background, seed=530)

    agent_cams, grading_cams = make_phase5b_cameras(size=256)

    manifest: dict[str, Any] = {
        "dataset_version": "gs3d_phase5b_real_v3",
        "source_asset": {
            "name": "Mip-NeRF 360 Bonsai (real-world multi-view 3DGS capture)",
            "attribution": "Scene from Mip-NeRF 360 (Barron et al. 2022); pre-trained .splat via huggingface.co/datasets/dylanebert/3dgs (non-commercial research evaluation only)",
            "upstream_sha256": BONSAI_UPSTREAM_SHA256["bonsai-7k-mini.splat"],
            "raw_file": str(raw_path),
            "raw_splat_count": canon_meta["raw_splat_count"],
            "curated_splat_count": UNIFIED_TOTAL_SPLATS,
        },
        "canonical_meta": canon_meta,
        "world_frame": {
            "table_origin": [round(float(v), 6) for v in table_origin],
            "table_u_axis": [round(float(v), 6) for v in table_u],
            "table_v_axis": [round(float(v), 6) for v in table_v],
            "table_normal": [round(float(v), 6) for v in table_n],
            "world_rot_quat": [round(float(v), 6) for v in q_w],
            "world_translation": [round(float(v), 6) for v in t_w],
            "tilt_from_z_deg": round(float(math.degrees(math.acos(np.clip(table_n[2], -1.0, 1.0)))), 3),
        },
        "scenes": {
            "clean": {
                "filename": clean_path.name,
                "clean_ref_filename": clean_path.name,
                "n_splats": clean_scene.n_splats,
                "sha256": scene3d_sha256(clean_scene),
            },
            "floaters": {
                "filename": floaters_path.name,
                "clean_ref_filename": floaters_clean_path.name,
                "indices_filename": "bonsai_floaters_indices.npy",
                "n_splats": floaters_scene.n_splats,
                "n_floater_splats": len(floater_idx),
                "index_front_k_frac": _front_k_frac(floater_idx),
                "clouds": floater_clouds_meta,
                "sha256": scene3d_sha256(floaters_scene),
                "clean_ref_sha256": scene3d_sha256(floaters_clean_target),
            },
            "grounding": {
                "filename": grounding_path.name,
                "clean_ref_filename": grounding_clean_path.name,
                "indices_filename": "bonsai_grounding_lantern_indices.npy",
                "n_splats": grounding_scene.n_splats,
                "n_lantern_splats": len(lantern_idx),
                "index_front_k_frac": _front_k_frac(lantern_idx),
                "lantern_meta": lantern_meta,
                "init_pose_canon": {
                    "translation": [round(float(v), 5) for v in t_init_canon],
                    "quat": [round(float(v), 6) for v in q_init_canon],
                    "min_clearance_to_bonsai": round(min_init_clear, 4),
                },
                "init_axes_world": {
                    "up": [round(float(v), 6) for v in (r_w @ r_init_canon @ np.array([0.0, 0.0, 1.0]))],
                    "long": [round(float(v), 6) for v in (r_w @ r_init_canon @ np.array([1.0, 0.0, 0.0]))],
                },
                "reference_oracle_spot": {
                    "uv_canon": [round(float(t_ref_canon[0]), 4), round(float(t_ref_canon[1]), 4)],
                    "corner_table_support_counts": corner_support,
                    "min_clearance_to_bonsai_obj": round(ref_obj_clear, 4),
                },
                "sha256": scene3d_sha256(grounding_scene),
                "clean_ref_sha256": scene3d_sha256(grounding_clean_base),
            },
        },
        "agent_cameras": {k: c.to_metadata() for k, c in agent_cams.items()},
        "grading_cameras": [c.to_metadata() for c in grading_cams],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if render_previews:
        prev_dir = out_dir / "previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        for tag, sc, title in (
            ("01_clean_orbit", clean_scene, f"Real 3DGS Bonsai Clean Control (N={UNIFIED_TOTAL_SPLATS:,}) - 6 Unseen Orbit Views"),
            ("02_floaters_before", floaters_scene, f"Task 1 BEFORE: Real Bonsai + 3 Mid-Air Floater Clouds (N={UNIFIED_TOTAL_SPLATS:,})"),
            ("03_grounding_before", grounding_scene, f"Task 2 BEFORE: Floating Tilted Ceramic Lantern (N={UNIFIED_TOTAL_SPLATS:,})"),
            ("04_grounding_oracle_after", ref_grounding_scene, "Task 2 ORACLE TARGET: Lantern Grounded Flush & Aligned on Tilted Table"),
        ):
            panels = [(c.name, render_3dgs(sc, c)) for c in grading_cams]
            save_multiview_sheet(panels, prev_dir / f"{tag}.png", title=title, cols=3)

        agent_list = list(agent_cams.values())
        save_multiview_sheet(
            [(c.name, render_3dgs(floaters_scene, c)) for c in agent_list],
            prev_dir / "05_agent_views_floaters.png",
            title="Agent-Selectable World-Frame Cameras (Task 1 Floaters)",
            cols=5,
        )
        save_multiview_sheet(
            [(c.name, render_3dgs(grounding_scene, c)) for c in agent_list],
            prev_dir / "06_agent_views_grounding.png",
            title="Agent-Selectable World-Frame Cameras (Task 2 Floating Lantern)",
            cols=5,
        )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real Mip-NeRF 360 Bonsai 3DGS dataset.")
    parser.add_argument("--raw-splat", type=Path, default=RAW_SPLAT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()

    manifest = build_phase5b_dataset(args.raw_splat, args.out_dir, render_previews=not args.no_previews)
    print(json.dumps(manifest["scenes"], indent=2))
    print("World tilt from Z:", manifest["world_frame"]["tilt_from_z_deg"], "deg")


if __name__ == "__main__":
    main()

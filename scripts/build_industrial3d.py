"""Build Real-World Industrial 3DGS dataset (Tanks & Temples, Zero Synthetic Insertions).

Source captures (Tanks & Temples benchmark, Knapitsch et al., SIGGRAPH 2017;
pretrained `.splat` conversions via `huggingface.co/cakewalk/splat-data`;
official FARO laser-scan metric alignment `Truck_trans.txt` & `Truck.json`
from `tanksandtemples.org` — non-commercial research/evaluation use only):
- `truck.splat`  (2,541,226 raw splats -> 28,000 curated splats in FARO real meters)
- `train.splat`  (1,026,508 raw splats -> 28,000 curated splats of locomotive + ballast + native cone)

Strict anti-leak curation rules:
1. ZERO synthetic object insertions — every splat is natively captured real geometry.
2. Blind single-rule prominence curation per scene — no extra splat density around targets.
3. Whole-scene rigid transforms ONLY when generating task inputs (no partial edits that
   could knock a subset of splats off `.splat`'s uint8 quantization grid) + seeded global
   row shuffle.
4. T2 (edit) and T4 (clean control) receive the IDENTICAL `train_yard.npz` input file.
5. Offline parameter-space core / don't-care / clearly-background masks stored strictly
   in `manifest.json` (never exposed to the agent).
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
from scipy.spatial import cKDTree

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
from splat_space.upstream import INDUSTRIAL_UPSTREAM_SHA256, verify_asset_sha256

RAW_DIR_DEFAULT = Path("data/phase6_industrial/raw")
OUT_DIR_DEFAULT = Path("data/phase6_industrial")
N_TRUCK_CURATED = 28_000
N_TRAIN_CURATED = 28_000

UPSTREAM_SHA256 = INDUSTRIAL_UPSTREAM_SHA256


def _point_in_polygon(pts_xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    n = len(poly_xy)
    inside = np.zeros(len(pts_xy), dtype=bool)
    px1, py1 = float(poly_xy[0, 0]), float(poly_xy[0, 1])
    for i in range(1, n + 1):
        px2, py2 = float(poly_xy[i % n, 0]), float(poly_xy[i % n, 1])
        cond = ((py1 > y) != (py2 > y)) & (x < (px2 - px1) * (y - py1) / (py2 - py1 + 1e-12) + px1)
        inside ^= cond
        px1, py1 = px2, py2
    return inside


def _ransac_plane(
    pts: np.ndarray,
    *,
    thresh: float = 0.04,
    n_iter: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a ground plane `(normal_z_up, mean_point, inlier_mask)` via deterministic RANSAC + SVD."""
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    best_inliers = np.zeros(n_pts, dtype=bool)
    for _ in range(n_iter):
        tri = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nn = float(np.linalg.norm(n))
        if nn < 1e-7:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        inliers = np.abs((pts - tri[0]) @ n) < thresh
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    inlier_pts = pts[best_inliers]
    mean_pt = inlier_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_pts - mean_pt, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    normal = normal / np.linalg.norm(normal)
    return normal.astype(np.float64), mean_pt.astype(np.float64), best_inliers


def _apply_rigid_scene(
    scene: SplatScene3D,
    r_mat: np.ndarray,
    t_vec: np.ndarray,
    *,
    shuffle_seed: int | None = None,
) -> tuple[SplatScene3D, np.ndarray]:
    """Apply a single whole-scene rigid SE(3) transform `(R, t)` + optional global row shuffle.

    Returns `(transformed_scene, perm)` where `transformed_scene[i]` came from `scene[perm[i]]`.
    """
    r64 = np.asarray(r_mat, dtype=np.float64)
    t64 = np.asarray(t_vec, dtype=np.float64)
    if abs(float(np.linalg.det(r64)) - 1.0) > 1e-5:
        raise ValueError(f"Expected proper rotation det=+1, got det={np.linalg.det(r64):.6f}")
    means = (scene.means.astype(np.float64) @ r64.T + t64).astype(np.float32)
    q_rot = rotmat_to_quat(r64)
    quats = normalize_quats(quat_mul(np.broadcast_to(q_rot, scene.quats.shape), scene.quats))
    n = scene.n_splats
    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(n)
    else:
        perm = np.arange(n, dtype=np.int64)
    out = SplatScene3D(
        means=means[perm],
        scales=scene.scales[perm].copy(),
        quats=quats[perm],
        opacities=scene.opacities[perm].copy(),
        colors=scene.colors[perm].copy(),
        background=scene.background,
    )
    return out, perm


def _invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def _prominence_select(
    scale: np.ndarray,
    opacities: np.ndarray,
    idx: np.ndarray,
    n_target: int,
) -> np.ndarray:
    """Single blind visual-prominence selection rule across the whole scene."""
    if len(idx) <= n_target:
        return idx
    s_sorted = np.sort(scale[idx], axis=1)
    aspect = s_sorted[:, 2] / np.clip(s_sorted[:, 1], 1e-5, None)
    area = s_sorted[:, 1] * s_sorted[:, 2]
    score = (
        opacities[idx]
        * np.sqrt(np.clip(area, 1e-10, None))
        / (1.0 + 0.08 * np.clip(aspect - 4.0, 0.0, 50.0))
    )
    top = np.argpartition(score, -n_target)[-n_target:]
    return idx[top]


def curate_canonical_truck(
    raw_dir: Path,
    *,
    n_target: int = N_TRUCK_CURATED,
) -> tuple[SplatScene3D, dict[str, Any]]:
    """Curate Tanks & Temples `Truck` into canonical FARO metric coordinates (lot plane z=0, +X front)."""
    for fname in ("truck.splat", "Truck_trans.txt", "Truck.json"):
        verify_asset_sha256(raw_dir / fname, UPSTREAM_SHA256[fname])
    pos, scale, quats, opacities, colors = load_splat_binary(raw_dir / "truck.splat")
    t_faro_mat = np.loadtxt(raw_dir / "Truck_trans.txt")
    crop = json.loads((raw_dir / "Truck.json").read_text())
    poly = np.asarray(crop["bounding_polygon"], dtype=np.float64)[:, :2]

    # Exact uniform similarity transform from COLMAP -> FARO real meters
    s_faro = float(np.linalg.norm(t_faro_mat[:3, 0]))
    r_faro = t_faro_mat[:3, :3] / s_faro
    t_faro = t_faro_mat[:3, 3]
    p_faro = (pos.astype(np.float64) @ t_faro_mat[:3, :3].T + t_faro).astype(np.float64)
    sc_faro = (scale.astype(np.float64) * s_faro).astype(np.float64)
    q_faro = normalize_quats(quat_mul(np.broadcast_to(rotmat_to_quat(r_faro), quats.shape), quats))

    # Measure full-density FARO ground truth inside Truck.json before subsampling
    valid_dense = (
        np.all(np.isfinite(p_faro), axis=1)
        & np.all(np.isfinite(sc_faro), axis=1)
        & np.all(sc_faro > 1e-5, axis=1)
        & (opacities >= 0.45)
        & (sc_faro.max(axis=1) <= 0.12)
    )
    in_crop = (
        valid_dense
        & (p_faro[:, 2] >= float(crop["axis_min"]))
        & (p_faro[:, 2] <= float(crop["axis_max"]))
        & _point_in_polygon(p_faro[:, :2], poly)
    )
    pts_crop = p_faro[in_crop]
    z_p10 = float(np.quantile(pts_crop[:, 2], 0.10))
    low_crop = pts_crop[pts_crop[:, 2] < z_p10 + 0.35]
    n_lot, g_mean, _ = _ransac_plane(low_crop, thresh=0.04, n_iter=500, seed=42)
    faro_lot_slope_deg = float(math.degrees(math.acos(np.clip(float(n_lot[2]), -1.0, 1.0))))

    h_all = (p_faro - g_mean) @ n_lot
    teal = (
        in_crop
        & (h_all > 0.40)
        & (h_all < 2.30)
        & (colors[:, 1] > 0.45)
        & (colors[:, 2] > 0.50)
        & ((colors[:, 2] - colors[:, 0]) > 0.15)
    )
    cab_mean = p_faro[teal].mean(axis=0)
    body_crop = in_crop & (h_all > 0.35) & (h_all < 2.35)
    bp = p_faro[body_crop]
    bp_proj = bp - ((bp - g_mean) @ n_lot)[:, None] * n_lot
    b_mean = bp_proj.mean(axis=0)
    _, _, vh_b = np.linalg.svd(bp_proj - b_mean, full_matrices=False)
    u_long = vh_b[0]
    if float((cab_mean - b_mean) @ u_long) < 0.0:
        u_long = -u_long
    u_lat = np.cross(n_lot, u_long)
    u_lat /= np.linalg.norm(u_lat)
    u_long = np.cross(u_lat, n_lot)
    u_long /= np.linalg.norm(u_long)

    # Canonical lot-leveled metric frame: first rough alignment, then refine strictly on truck body!
    r_canon = np.vstack([u_long, u_lat, n_lot])
    if float(np.linalg.det(r_canon)) < 0.0:
        u_lat = -u_lat
        r_canon = np.vstack([u_long, u_lat, n_lot])
    origin_faro = b_mean - float((b_mean - g_mean) @ n_lot) * n_lot
    p_rough = (p_faro - origin_faro) @ r_canon.T

    # Refine truck long axis strictly on dense connected truck body (excluding outer stanchions!)
    dense_body = (
        valid_dense
        & (p_rough[:, 2] > 0.45)
        & (p_rough[:, 2] < 2.35)
        & (np.linalg.norm(p_rough[:, :2], axis=1) < 4.5)
    )
    db_idx = np.flatnonzero(dense_body)
    # Keep largest 3D connected component (= the truck itself, zero stanchions!)
    tree_db = cKDTree(p_rough[db_idx])
    pairs_db = tree_db.query_pairs(0.25, output_type="ndarray")
    adj_db = csr_matrix(
        (np.ones(len(pairs_db) * 2), (np.r_[pairs_db[:, 0], pairs_db[:, 1]], np.r_[pairs_db[:, 1], pairs_db[:, 0]])),
        shape=(len(db_idx), len(db_idx)),
    )
    n_cc_db, lab_db = connected_components(adj_db, directed=False)
    truck_cc = max(range(n_cc_db), key=lambda k: int((lab_db == k).sum()))
    truck_only_faro = p_faro[db_idx[lab_db == truck_cc]]
    to_proj = truck_only_faro - ((truck_only_faro - g_mean) @ n_lot)[:, None] * n_lot
    to_mean = to_proj.mean(axis=0)
    _, _, vh_to = np.linalg.svd(to_proj - to_mean, full_matrices=False)
    u_long = vh_to[0]
    if float((cab_mean - to_mean) @ u_long) < 0.0:
        u_long = -u_long
    u_lat = np.cross(n_lot, u_long)
    u_lat /= np.linalg.norm(u_lat)
    u_long = np.cross(u_lat, n_lot)
    u_long /= np.linalg.norm(u_long)
    r_canon = np.vstack([u_long, u_lat, n_lot])
    if float(np.linalg.det(r_canon)) < 0.0:
        u_lat = -u_lat
        r_canon = np.vstack([u_long, u_lat, n_lot])

    origin_faro = to_mean - float((to_mean - g_mean) @ n_lot) * n_lot
    p_canon_all = (p_faro - origin_faro) @ r_canon.T
    q_canon_all = normalize_quats(quat_mul(np.broadcast_to(rotmat_to_quat(r_canon), q_faro.shape), q_faro))

    # Re-center X, Y cleanly onto the exact truck-only bounding box midpoint
    truck_only_canon = p_canon_all[db_idx[lab_db == truck_cc]]
    x_shift = float(0.5 * (np.quantile(truck_only_canon[:, 0], 0.005) + np.quantile(truck_only_canon[:, 0], 0.995)))
    y_shift = float(0.5 * (np.quantile(truck_only_canon[:, 1], 0.01) + np.quantile(truck_only_canon[:, 1], 0.99)))
    p_canon_all[:, 0] -= x_shift
    p_canon_all[:, 1] -= y_shift
    truck_only_canon = p_canon_all[db_idx[lab_db == truck_cc]]

    # Measure high-density FARO metric ground truth (4 individual wheel hubs + flatbed deck height)
    dense_near = (
        valid_dense
        & (np.abs(p_canon_all[:, 0]) < 5.2)
        & (np.abs(p_canon_all[:, 1]) < 4.5)
        & (p_canon_all[:, 2] > -0.25)
        & (p_canon_all[:, 2] < 2.80)
    )
    dn_pts = p_canon_all[dense_near]
    dn_cols = colors[dense_near]
    dark_wheel = (dn_cols.mean(axis=1) < 0.28) & (dn_pts[:, 2] > 0.06) & (dn_pts[:, 2] < 0.85)
    wheel_boxes = {
        "FL": (2.05, 3.05, 0.60, 1.25),
        "FR": (2.05, 3.05, -1.25, -0.60),
        "RL": (-1.92, -0.92, 0.60, 1.25),
        "RR": (-1.92, -0.92, -1.25, -0.60),
    }
    wheel_centers: dict[str, tuple[float, float, float]] = {}
    for wname, (x0, x1, y0, y1) in wheel_boxes.items():
        wm = (
            dark_wheel
            & (dn_pts[:, 0] > x0)
            & (dn_pts[:, 0] < x1)
            & (dn_pts[:, 1] > y0)
            & (dn_pts[:, 1] < y1)
        )
        wq = dn_pts[wm]
        xm, zm = float(np.median(wq[:, 0])), float(np.median(wq[:, 2]))
        for _ in range(3):
            in_r = np.hypot(wq[:, 0] - xm, wq[:, 2] - zm) < 0.50
            xm = 0.5 * (float(np.quantile(wq[in_r, 0], 0.03)) + float(np.quantile(wq[in_r, 0], 0.97)))
            zm = 0.5 * (float(np.quantile(wq[in_r, 2], 0.03)) + float(np.quantile(wq[in_r, 2], 0.97)))
        ym = float(np.median(wq[in_r, 1]))
        wheel_centers[wname] = (xm, ym, zm)

    front_axle_x = 0.5 * (wheel_centers["FL"][0] + wheel_centers["FR"][0])
    rear_axle_x = 0.5 * (wheel_centers["RL"][0] + wheel_centers["RR"][0])
    rear_axle_y = 0.5 * (wheel_centers["RL"][1] + wheel_centers["RR"][1])
    wheelbase_m = float(front_axle_x - rear_axle_x)
    rear_axle_mid = np.array([rear_axle_x, rear_axle_y, 0.0], dtype=np.float64)

    # Flatbed interior deck floor height above z=0 (dense FARO measurement)
    bed_floor_mask = (
        (dn_pts[:, 0] > -3.40)
        & (dn_pts[:, 0] < -0.20)
        & (np.abs(dn_pts[:, 1]) < 0.85)
        & (dn_pts[:, 2] > 0.90)
        & (dn_pts[:, 2] < 1.22)
    )
    flatbed_deck_height_m = float(np.median(dn_pts[bed_floor_mask, 2]))

    # Now curate N_TRUCK_CURATED splats with ONE blind prominence rule across an 11m x 11m lot + full truck!
    keep_roi = (
        np.all(np.isfinite(p_canon_all), axis=1)
        & np.all(np.isfinite(sc_faro), axis=1)
        & np.all(sc_faro > 1e-5, axis=1)
        & (opacities >= 0.28)
        & (sc_faro.max(axis=1) <= 0.16)
        & (np.abs(p_canon_all[:, 0]) <= 5.50)
        & (np.abs(p_canon_all[:, 1]) <= 5.50)
        & (p_canon_all[:, 2] >= -0.18)
        & (p_canon_all[:, 2] <= 2.75)
    )
    idx_roi = np.flatnonzero(keep_roi)
    idx_sel = _prominence_select(sc_faro, opacities, idx_roi, n_target=n_target)

    p_cur = p_canon_all[idx_sel].astype(np.float32)
    sc_cur = np.clip(sc_faro[idx_sel], 2e-3, 0.18).astype(np.float32)
    q_cur = normalize_quats(q_canon_all[idx_sel])
    op_cur = opacities[idx_sel].astype(np.float32)
    col_cur = colors[idx_sel].astype(np.float32)

    # Exact truck bounding box from connected truck body!
    tx_min = float(np.quantile(truck_only_canon[:, 0], 0.002)) - 0.12
    tx_max = float(np.quantile(truck_only_canon[:, 0], 0.998)) + 0.12
    ty_abs = float(max(abs(np.quantile(truck_only_canon[:, 1], 0.005)), abs(np.quantile(truck_only_canon[:, 1], 0.995)))) + 0.14

    # Re-fit lot plane strictly on curated ground splats outside dilated truck footprint so z=0 is exact!
    outside_fp = (p_cur[:, 0] < tx_min - 0.25) | (p_cur[:, 0] > tx_max + 0.25) | (np.abs(p_cur[:, 1]) > ty_abs + 0.25)
    lot_cand = outside_fp & (p_cur[:, 2] > -0.15) & (p_cur[:, 2] < 0.18)
    z_lot_med = float(np.median(p_cur[lot_cand, 2]))
    p_cur[:, 2] -= z_lot_med
    flatbed_deck_height_m -= z_lot_med

    scene = SplatScene3D(
        means=p_cur,
        scales=sc_cur,
        quats=q_cur,
        opacities=op_cur,
        colors=col_cur,
        background=np.array([0.92, 0.94, 0.97], dtype=np.float32),
    )

    # Offline Core / Don't-Care / Clearly-Background parameter masks in canonical frame
    in_truck_xy = (p_cur[:, 0] >= tx_min) & (p_cur[:, 0] <= tx_max) & (np.abs(p_cur[:, 1]) <= ty_abs)
    dilated_truck_xy = (p_cur[:, 0] >= tx_min - 0.22) & (p_cur[:, 0] <= tx_max + 0.22) & (np.abs(p_cur[:, 1]) <= ty_abs + 0.22)

    truck_core_mask = in_truck_xy & (p_cur[:, 2] >= 0.25) & (p_cur[:, 2] <= 2.55)
    truck_oracle_mask = in_truck_xy & (p_cur[:, 2] >= 0.07) & (p_cur[:, 2] <= 2.55)
    ground_lot_mask = (~dilated_truck_xy) & (p_cur[:, 2] >= -0.14) & (p_cur[:, 2] <= 0.14)
    background_clear_mask = (~dilated_truck_xy) | (p_cur[:, 2] < -0.05)
    dont_care_mask = ~(truck_core_mask | background_clear_mask)

    # Cross-check wheelbase & deck height on the curated 28K subset too!
    cur_bed = (
        (p_cur[:, 0] > -3.30)
        & (p_cur[:, 0] < -0.20)
        & (np.abs(p_cur[:, 1]) < 0.80)
        & (p_cur[:, 2] > 0.90)
        & (p_cur[:, 2] < 1.22)
    )
    cur_deck_med = float(np.median(p_cur[cur_bed, 2])) if int(cur_bed.sum()) > 10 else flatbed_deck_height_m
    truck_body_pts = p_cur[truck_core_mask]
    truck_length_m = float(np.quantile(truck_body_pts[:, 0], 0.995) - np.quantile(truck_body_pts[:, 0], 0.005))
    truck_width_m = float(np.quantile(truck_body_pts[:, 1], 0.99) - np.quantile(truck_body_pts[:, 1], 0.01))

    meta = {
        "raw_splats": len(pos),
        "roi_splats_before_cap": len(idx_roi),
        "curated_splats": len(idx_sel),
        "subsample_ratio": round(len(idx_sel) / len(pos), 5),
        "faro_scale_m_per_colmap_unit": round(s_faro, 6),
        "faro_lot_slope_deg": round(faro_lot_slope_deg, 3),
        "truck_length_m": round(truck_length_m, 4),
        "truck_width_m": round(truck_width_m, 4),
        "front_axle_x_m": round(front_axle_x, 4),
        "rear_axle_x_m": round(rear_axle_x, 4),
        "rear_axle_mid_canon": [round(float(v), 5) for v in rear_axle_mid],
        "wheelbase_m": round(wheelbase_m, 4),
        "flatbed_deck_height_m": round(flatbed_deck_height_m, 4),
        "curated_flatbed_deck_height_m": round(cur_deck_med, 4),
        "counts": {
            "truck_core": int(truck_core_mask.sum()),
            "ground_lot": int(ground_lot_mask.sum()),
            "background_clear": int(background_clear_mask.sum()),
            "dont_care": int(dont_care_mask.sum()),
        },
        "masks_canon": {
            "truck_core": np.flatnonzero(truck_core_mask),
            "truck_oracle": np.flatnonzero(truck_oracle_mask),
            "ground_lot": np.flatnonzero(ground_lot_mask),
            "background_clear": np.flatnonzero(background_clear_mask),
            "dont_care": np.flatnonzero(dont_care_mask),
        },
    }
    return scene, meta


def curate_canonical_train(
    raw_dir: Path,
    *,
    n_target: int = N_TRAIN_CURATED,
) -> tuple[SplatScene3D, dict[str, Any]]:
    """Curate Tanks & Temples `Train` into canonical ballast-leveled frame (+X loco axis, +Y toward cone)."""
    verify_asset_sha256(raw_dir / "train.splat", UPSTREAM_SHA256["train.splat"])
    pos, scale, quats, opacities, colors = load_splat_binary(raw_dir / "train.splat")
    r_zup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    pos = (pos.astype(np.float64) @ r_zup.T).astype(np.float64)
    quats = normalize_quats(quat_mul(np.broadcast_to(rotmat_to_quat(r_zup), quats.shape), quats))

    valid = (
        np.all(np.isfinite(pos), axis=1)
        & np.all(np.isfinite(scale), axis=1)
        & np.all(scale > 1e-5, axis=1)
        & (opacities >= 0.30)
    )
    compact = valid & (opacities >= 0.60)
    center = np.median(pos[compact], axis=0)
    dists = np.linalg.norm(pos - center, axis=1)
    r_core = float(np.quantile(dists[compact], 0.42))
    max_s = scale.max(axis=1)
    keep = valid & (dists <= r_core) & (max_s <= r_core * 0.045)

    # Filter distant high sky wisps cleanly
    z_hi = float(np.quantile(pos[keep, 2], 0.88))
    is_sky = (colors[:, 2] > 0.68) & ((colors[:, 2] - colors[:, 0]) > 0.08)
    is_wisp = (colors.min(axis=1) > 0.78) & (opacities < 0.75) & (max_s > r_core * 0.02)
    keep &= ~((pos[:, 2] > z_hi) & (is_sky | is_wisp))
    keep &= pos[:, 2] <= float(np.quantile(pos[keep, 2], 0.985))

    idx_roi = np.flatnonzero(keep)
    idx_sel = _prominence_select(scale, opacities, idx_roi, n_target=n_target)

    p = pos[idx_sel] - center
    norm_r = float(np.quantile(np.linalg.norm(p, axis=1), 0.90))
    p = (p / norm_r).astype(np.float64)
    sc = np.clip(scale[idx_sel] / norm_r, 8e-4, 0.10).astype(np.float32)
    q = normalize_quats(quats[idx_sel])
    op = opacities[idx_sel].astype(np.float32)
    col = colors[idx_sel].astype(np.float32)

    # Fit ballast ground plane on lowest points via RANSAC
    z_p15 = float(np.quantile(p[:, 2], 0.15))
    low_pts = p[p[:, 2] < z_p15 + 0.12]
    n_ground, g_mean, _ = _ransac_plane(low_pts, thresh=0.025, n_iter=500, seed=43)

    # Fit locomotive green-teal body long axis in ground plane
    h = (p - g_mean) @ n_ground
    loco_mask = (h > 0.25) & (h < 0.65) & (col[:, 1] > col[:, 0] + 0.05) & (col[:, 1] > 0.25)
    lp = p[loco_mask]
    lp_proj = lp - ((lp - g_mean) @ n_ground)[:, None] * n_ground
    lp_mean = lp_proj.mean(axis=0)
    _, _, vh_l = np.linalg.svd(lp_proj - lp_mean, full_matrices=False)
    u_long = vh_l[0]
    u_out = np.cross(n_ground, u_long)
    u_out /= np.linalg.norm(u_out)

    # Locate native orange safety cone (low z, distinct from nose stripes at high z)
    orange_low = (col[:, 0] > 0.65) & (col[:, 1] > 0.15) & (col[:, 1] < 0.55) & (col[:, 2] < 0.25) & (h < 0.20)
    oi = np.flatnonzero(orange_low)
    tree_o = cKDTree(p[oi])
    pairs_o = tree_o.query_pairs(0.06, output_type="ndarray")
    if len(pairs_o):
        adj_o = csr_matrix(
            (np.ones(len(pairs_o) * 2), (np.r_[pairs_o[:, 0], pairs_o[:, 1]], np.r_[pairs_o[:, 1], pairs_o[:, 0]])),
            shape=(len(oi), len(oi)),
        )
        n_cc_o, lab_o = connected_components(adj_o, directed=False)
        best_cc = max(range(n_cc_o), key=lambda k: int((lab_o == k).sum()))
        cone_seed_idx = oi[lab_o == best_cc]
    else:
        cone_seed_idx = oi

    cone_center_raw = p[cone_seed_idx].mean(axis=0)
    # Orient +Y (u_out) pointing from locomotive side wall OUTWARD toward the cone!
    if float((cone_center_raw - lp_mean) @ u_out) < 0.0:
        u_out = -u_out
        u_long = -u_long
    r_canon = np.vstack([u_long, u_out, n_ground])
    if float(np.linalg.det(r_canon)) < 0.0:
        u_long = -u_long
        r_canon = np.vstack([u_long, u_out, n_ground])

    origin_raw = lp_mean - float((lp_mean - g_mean) @ n_ground) * n_ground
    p_canon = ((p - origin_raw) @ r_canon.T).astype(np.float32)
    q_canon = normalize_quats(quat_mul(np.broadcast_to(rotmat_to_quat(r_canon), q.shape), q))

    # Re-zero ground ballast z right next to the cone & track
    cone_pts = p_canon[cone_seed_idx]
    cone_xy = cone_pts[:, :2].mean(axis=0)
    near_ballast = (
        (np.linalg.norm(p_canon[:, :2] - cone_xy, axis=1) > 0.07)
        & (np.linalg.norm(p_canon[:, :2] - cone_xy, axis=1) < 0.35)
        & (p_canon[:, 1] > float(cone_xy[1]) - 0.05)
        & (p_canon[:, 2] < 0.08)
    )
    z_ballast_med = float(np.median(p_canon[near_ballast, 2]))
    p_canon[:, 2] -= z_ballast_med

    # Refine cone_core_mask: include all orange/white-collar splats within tight cylinder of cone
    cone_pts = p_canon[cone_seed_idx]
    cone_centroid = cone_pts.mean(axis=0)
    r_xy_cone = np.linalg.norm(p_canon[:, :2] - cone_centroid[:2], axis=1)
    cone_core_mask = np.zeros(len(p_canon), dtype=bool)
    cone_core_mask[cone_seed_idx] = True
    # Also include tightly attached cone splats above ballast skirt (z >= 0.025, r_xy <= 0.035)
    cone_core_mask |= (r_xy_cone <= 0.035) & (p_canon[:, 2] >= 0.025) & (p_canon[:, 2] <= 0.16)
    dont_care_mask = (~cone_core_mask) & (r_xy_cone <= 0.065) & (p_canon[:, 2] >= -0.04) & (p_canon[:, 2] <= 0.05)
    background_clear_mask = ~(cone_core_mask | dont_care_mask)

    # Measure exact locomotive flat side wall (+Y face) in canonical frame!
    loco_canon = p_canon[loco_mask]
    side_wall_y = float(np.quantile(loco_canon[:, 1], 0.96))
    cone_centroid = p_canon[cone_core_mask].mean(axis=0)
    d0 = float(cone_centroid[1] - side_wall_y)

    # Check ballast height at target position (y_target = side_wall_y + 2 * d0)
    target_xy = np.array([float(cone_centroid[0]), side_wall_y + 2.0 * d0], dtype=np.float64)
    target_ballast = (
        (np.linalg.norm(p_canon[:, :2] - target_xy, axis=1) < 0.12)
        & (p_canon[:, 2] > -0.10)
        & (p_canon[:, 2] < 0.12)
    )
    target_ballast_z = float(np.median(p_canon[target_ballast, 2])) if int(target_ballast.sum()) > 5 else 0.0
    cone_base_z = float(np.quantile(p_canon[cone_core_mask, 2], 0.05))
    delta_y = d0
    delta_z = target_ballast_z - max(0.0, cone_base_z - 0.02)

    # Also verify locomotive nose orange hazard stripes exist in background_clear!
    nose_orange = (
        background_clear_mask
        & (col[:, 0] > 0.65)
        & (col[:, 1] > 0.15)
        & (col[:, 1] < 0.55)
        & (col[:, 2] < 0.25)
    )

    scene = SplatScene3D(
        means=p_canon,
        scales=sc,
        quats=q_canon,
        opacities=op,
        colors=col,
        background=np.array([0.91, 0.93, 0.96], dtype=np.float32),
    )

    meta = {
        "raw_splats": len(pos),
        "roi_splats_before_cap": len(idx_roi),
        "curated_splats": len(idx_sel),
        "subsample_ratio": round(len(idx_sel) / len(pos), 5),
        "loco_body_splats": int(loco_mask.sum()),
        "nose_orange_splats_in_bg": int(nose_orange.sum()),
        "side_wall_y_canon": round(side_wall_y, 5),
        "cone_centroid_canon": [round(float(v), 5) for v in cone_centroid],
        "d0_to_side_wall": round(d0, 5),
        "target_clearance": round(2.0 * d0, 5),
        "clean_control_min_clearance": round(0.55 * d0, 5),
        "target_delta_canon": [0.0, round(delta_y, 5), round(delta_z, 5)],
        "target_ballast_z_canon": round(target_ballast_z, 5),
        "counts": {
            "cone_core": int(cone_core_mask.sum()),
            "dont_care": int(dont_care_mask.sum()),
            "background_clear": int(background_clear_mask.sum()),
        },
        "masks_canon": {
            "cone_core": np.flatnonzero(cone_core_mask),
            "dont_care": np.flatnonzero(dont_care_mask),
            "background_clear": np.flatnonzero(background_clear_mask),
        },
    }
    return scene, meta


def _make_orbit_cameras(
    center: tuple[float, float, float],
    radius: float,
    elev_deg: float,
    azimuths: tuple[float, ...],
    *,
    fov_y_deg: float = 44.0,
    size: int = 256,
) -> list[Camera3D]:
    cams: list[Camera3D] = []
    elev = math.radians(elev_deg)
    cx, cy, cz = center
    for az_deg in azimuths:
        az = math.radians(az_deg)
        eye = (
            cx + radius * math.cos(elev) * math.cos(az),
            cy + radius * math.cos(elev) * math.sin(az),
            cz + radius * math.sin(elev),
        )
        cams.append(Camera3D(name=f"az{int(az_deg)}", eye=eye, target=center, up=(0.0, 0.0, 1.0), fov_y_deg=fov_y_deg, width=size, height=size))
    cams.append(
        Camera3D(
            name="top",
            eye=(cx + 0.15 * radius, cy - 0.15 * radius, cz + radius * 1.25),
            target=center,
            up=(0.0, 0.0, 1.0),
            fov_y_deg=fov_y_deg,
            width=size,
            height=size,
        )
    )
    return cams


def build_dataset(raw_dir: Path = RAW_DIR_DEFAULT, out_dir: Path = OUT_DIR_DEFAULT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_dir = out_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build canonical FARO metric Truck + tasks T1 (tilted) & T3 (metric leveled, random yaw)
    truck_canon, truck_meta = curate_canonical_truck(raw_dir, n_target=N_TRUCK_CURATED)

    # T1 global unrectified pose: 7.8 deg tilt about non-axis-aligned axis + 37 deg yaw + non-zero offset
    q_yaw_t1 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(37.0))
    tilt_axis = np.array([0.62, -0.7846, 0.0], dtype=np.float64)
    tilt_axis /= np.linalg.norm(tilt_axis)
    q_tilt_t1 = quat_from_axis_angle(tilt_axis, math.radians(7.8))
    r_t1 = quat_to_rotmat(quat_mul(q_tilt_t1, q_yaw_t1)).astype(np.float64)
    t_t1 = np.array([0.42, -0.31, 0.28], dtype=np.float64)
    truck_tilted, perm_t1 = _apply_rigid_scene(truck_canon, r_t1, t_t1, shuffle_seed=601)
    inv_t1 = _invert_perm(perm_t1)

    truck_tilted_path = out_dir / "truck_tilted.npz"
    truck_tilted.save_npz(truck_tilted_path)

    # T3 metric read-only pose: lot plane stays horizontal z=0, random yaw = -53 deg + XY offset
    r_t3 = quat_to_rotmat(quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(-53.0))).astype(np.float64)
    t_t3 = np.array([-0.35, 0.48, 0.0], dtype=np.float64)
    truck_metric, _ = _apply_rigid_scene(truck_canon, r_t3, t_t3, shuffle_seed=603)
    truck_metric_path = out_dir / "truck_metric.npz"
    truck_metric.save_npz(truck_metric_path)

    # 2. Build canonical Train + shared T2/T4 scene (`train_yard.npz`, identical file for both!)
    train_canon, train_meta = curate_canonical_train(raw_dir, n_target=N_TRAIN_CURATED)
    r_t2 = quat_to_rotmat(quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(41.0))).astype(np.float64)
    t_t2 = np.array([0.18, -0.24, 0.0], dtype=np.float64)
    train_yard, perm_t2 = _apply_rigid_scene(train_canon, r_t2, t_t2, shuffle_seed=602)
    inv_t2 = _invert_perm(perm_t2)
    train_yard_path = out_dir / "train_yard.npz"
    train_yard.save_npz(train_yard_path)

    # Save index masks in compact .npz sidecar (keeps manifest.json small & human-readable!)
    masks_path = out_dir / "offline_masks.npz"
    np.savez_compressed(
        masks_path,
        t1_truck_core=inv_t1[truck_meta["masks_canon"]["truck_core"]].astype(np.int32),
        t1_truck_oracle=inv_t1[truck_meta["masks_canon"]["truck_oracle"]].astype(np.int32),
        t1_ground_lot=inv_t1[truck_meta["masks_canon"]["ground_lot"]].astype(np.int32),
        t1_background_clear=inv_t1[truck_meta["masks_canon"]["background_clear"]].astype(np.int32),
        t1_dont_care=inv_t1[truck_meta["masks_canon"]["dont_care"]].astype(np.int32),
        t2_cone_core=inv_t2[train_meta["masks_canon"]["cone_core"]].astype(np.int32),
        t2_dont_care=inv_t2[train_meta["masks_canon"]["dont_care"]].astype(np.int32),
        t2_background_clear=inv_t2[train_meta["masks_canon"]["background_clear"]].astype(np.int32),
    )

    # Render crystal-clear Before vs. Oracle preview sheets for user review!
    # (a) Truck T1 Before (tilted) & Oracle (leveled + 90 deg CCW about rear axle midpoint)
    q90 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(90.0))
    r90 = quat_to_rotmat(q90).astype(np.float64)
    pivot_canon = np.asarray(truck_meta["rear_axle_mid_canon"], dtype=np.float64)
    truck_oracle = truck_canon.copy()
    o_idx = truck_meta["masks_canon"]["truck_oracle"]
    truck_oracle.means[o_idx] = ((truck_oracle.means[o_idx].astype(np.float64) - pivot_canon) @ r90.T + pivot_canon).astype(np.float32)
    truck_oracle.quats[o_idx] = normalize_quats(quat_mul(np.broadcast_to(q90, (len(o_idx), 4)), truck_oracle.quats[o_idx]))

    t1_cams_before = _make_orbit_cameras(tuple(t_t1 + np.array([0.0, 0.0, 0.85])), radius=9.2, elev_deg=22.0, azimuths=(35, 125, 215, 305), fov_y_deg=44.0)
    t1_cams_oracle = _make_orbit_cameras((0.0, 0.0, 0.85), radius=9.5, elev_deg=24.0, azimuths=(35, 125, 215, 305), fov_y_deg=44.0)
    save_multiview_sheet(
        [(f"before_{c.name}", render_3dgs(truck_tilted, c)) for c in t1_cams_before[:3]]
        + [(f"oracle_{c.name}", render_3dgs(truck_oracle, c)) for c in t1_cams_oracle[:3]]
        + [("before_top", render_3dgs(truck_tilted, t1_cams_before[-1])), ("oracle_top", render_3dgs(truck_oracle, t1_cams_oracle[-1]))],
        prev_dir / "truck_t1_before_vs_oracle.png",
        title="T1 Truck: Crooked Scan (7.8° tilt) vs. Oracle (Leveled + 90° CCW Around Rear Axle)",
        cols=4,
    )

    # (b) Truck T3 Metric
    t3_cams = _make_orbit_cameras((float(t_t3[0]), float(t_t3[1]), 0.85), radius=8.8, elev_deg=20.0, azimuths=(20, 110, 200, 290), fov_y_deg=44.0)
    save_multiview_sheet(
        [(c.name, render_3dgs(truck_metric, c)) for c in t3_cams],
        prev_dir / "truck_t3_metric.png",
        title=f"T3 Truck Metric (FARO Meters): wheelbase={truck_meta['wheelbase_m']:.2f}m, deck_h={truck_meta['flatbed_deck_height_m']:.2f}m",
        cols=3,
    )

    # (c) Train T2 Before vs. Oracle (cone doubled outward perpendicular to locomotive side wall)
    train_oracle = train_canon.copy()
    c_idx = train_meta["masks_canon"]["cone_core"]
    delta_c = np.asarray(train_meta["target_delta_canon"], dtype=np.float32)
    train_oracle.means[c_idx] = train_oracle.means[c_idx] + delta_c
    # Apply same global T2 pose to oracle so side-by-side cameras match identically!
    train_oracle_world, _ = _apply_rigid_scene(train_oracle, r_t2, t_t2, shuffle_seed=None)
    # Focus cameras on the cone side of the locomotive!
    cone_world_before = (np.asarray(train_meta["cone_centroid_canon"]) @ r_t2.T + t_t2).astype(np.float64)
    u_out_world = (np.array([0.0, 1.0, 0.0]) @ r_t2.T).astype(np.float64)
    u_long_world = (np.array([1.0, 0.0, 0.0]) @ r_t2.T).astype(np.float64)
    t2_cams = [
        Camera3D(
            name="cone_side_oblique",
            eye=tuple((cone_world_before + 0.95 * u_out_world - 0.70 * u_long_world + np.array([0, 0, 0.55])).tolist()),
            target=tuple((cone_world_before + np.array([0, 0, 0.12])).tolist()),
            up=(0.0, 0.0, 1.0),
            fov_y_deg=42.0,
            width=256,
            height=256,
        ),
        Camera3D(
            name="cone_closeup",
            eye=tuple((cone_world_before + 0.65 * u_out_world + 0.45 * u_long_world + np.array([0, 0, 0.35])).tolist()),
            target=tuple((cone_world_before + 0.06 * u_out_world + np.array([0, 0, 0.05])).tolist()),
            up=(0.0, 0.0, 1.0),
            fov_y_deg=40.0,
            width=256,
            height=256,
        ),
        Camera3D(
            name="cone_top",
            eye=tuple((cone_world_before + 0.15 * u_out_world + np.array([0, 0, 1.15])).tolist()),
            target=tuple((cone_world_before + 0.05 * u_out_world).tolist()),
            up=(0.0, 0.0, 1.0),
            fov_y_deg=42.0,
            width=256,
            height=256,
        ),
    ]
    save_multiview_sheet(
        [(f"before_{c.name}", render_3dgs(train_yard, c)) for c in t2_cams]
        + [(f"oracle_{c.name}", render_3dgs(train_oracle_world, c)) for c in t2_cams],
        prev_dir / "train_t2_before_vs_oracle.png",
        title=f"T2 Train Native Cone: d0={train_meta['d0_to_side_wall']:.3f} -> 2*d0={train_meta['target_clearance']:.3f} (Zero Synthetic Splats)",
        cols=3,
    )

    manifest = {
        "schema_version": "phase6_industrial_v1",
        "license_notice": (
            "Derived locally from Tanks & Temples (Knapitsch et al., SIGGRAPH 2017) and Inria-format "
            "pretrained 3DGS .splat reconstructions for non-commercial research & evaluation only."
        ),
        "upstream_sha256": UPSTREAM_SHA256,
        "scenes": {
            "truck_tilted": {
                "path": str(truck_tilted_path),
                "sha256": scene3d_sha256(truck_tilted),
                "num_splats": truck_tilted.n_splats,
                "global_tilt_deg": 7.8,
                "global_yaw_deg": 37.0,
                "R_world_from_canon": [[round(float(v), 8) for v in row] for row in r_t1],
                "t_world_from_canon": [round(float(v), 8) for v in t_t1],
                "lot_normal_world": [round(float(v), 8) for v in (r_t1 @ np.array([0.0, 0.0, 1.0]))],
                **{k: v for k, v in truck_meta.items() if k != "masks_canon"},
            },
            "truck_metric": {
                "path": str(truck_metric_path),
                "sha256": scene3d_sha256(truck_metric),
                "num_splats": truck_metric.n_splats,
                "global_yaw_deg": -53.0,
                "R_world_from_canon": [[round(float(v), 8) for v in row] for row in r_t3],
                "t_world_from_canon": [round(float(v), 8) for v in t_t3],
                "wheelbase_m": truck_meta["wheelbase_m"],
                "flatbed_deck_height_m": truck_meta["flatbed_deck_height_m"],
                "truck_length_m": truck_meta["truck_length_m"],
                "truck_width_m": truck_meta["truck_width_m"],
            },
            "train_yard": {
                "path": str(train_yard_path),
                "sha256": scene3d_sha256(train_yard),
                "num_splats": train_yard.n_splats,
                "global_yaw_deg": 41.0,
                "R_world_from_canon": [[round(float(v), 8) for v in row] for row in r_t2],
                "t_world_from_canon": [round(float(v), 8) for v in t_t2],
                "u_long_world": [round(float(v), 8) for v in u_long_world],
                "u_out_world": [round(float(v), 8) for v in u_out_world],
                "cone_centroid_world": [round(float(v), 8) for v in cone_world_before],
                "target_cone_centroid_world": [
                    round(float(v), 8)
                    for v in ((np.asarray(train_meta["cone_centroid_canon"]) + np.asarray(train_meta["target_delta_canon"])) @ r_t2.T + t_t2)
                ],
                **{k: v for k, v in train_meta.items() if k != "masks_canon"},
            },
        },
        "offline_masks_npz": str(masks_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Real-World Industrial Tanks & Temples 3DGS dataset.")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = ap.parse_args()
    m = build_dataset(args.raw_dir, args.out_dir)
    t1 = m["scenes"]["truck_tilted"]
    t2 = m["scenes"]["train_yard"]
    print(f"Built Industrial Tanks & Temples 3DGS dataset in {args.out_dir}:")
    print(
        f"  Truck (T1/T3): {t1['curated_splats']:,} / {t1['raw_splats']:,} splats ({100*t1['subsample_ratio']:.2f}%) | "
        f"len={t1['truck_length_m']:.2f}m, wid={t1['truck_width_m']:.2f}m, wheelbase={t1['wheelbase_m']:.3f}m, "
        f"deck_h={t1['flatbed_deck_height_m']:.3f}m | masks={t1['counts']}"
    )
    print(
        f"  Train (T2/T4): {t2['curated_splats']:,} / {t2['raw_splats']:,} splats ({100*t2['subsample_ratio']:.2f}%) | "
        f"cone={t2['counts']['cone_core']} splats, d0={t2['d0_to_side_wall']:.4f} -> 2*d0={t2['target_clearance']:.4f}, "
        f"clean_X={t2['clean_control_min_clearance']:.4f} | nose_orange_in_bg={t2['nose_orange_splats_in_bg']}"
    )


if __name__ == "__main__":
    main()

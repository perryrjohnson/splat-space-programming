"""Comprehensive unit, adversarial, blind-oracle, and runner tests for real Bonsai 3DGS."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from splat_space.gs3d.real3d import (
    DEFAULT_PHASE5B_DIR,
    evaluate_phase5b_task,
    evaluate_real3d_clean_control,
    evaluate_real3d_floaters,
    evaluate_real3d_grounding,
    load_phase5b_tasks,
)
from splat_space.gs3d.sandbox import SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.scene import (
    SplatScene3D,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
)
from splat_space.models.base import AgentAction, TurnObservation, UsageTracker

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (DEFAULT_PHASE5B_DIR / "manifest.json").exists(),
        reason="Real Bonsai 3DGS dataset not built; run `uv run splat-space download bonsai && uv run splat-space build bonsai`",
    ),
]


def _rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = 0.5 / math.sqrt(tr + 1.0)
        q = [0.25 / s, (r[2, 1] - r[1, 2]) * s, (r[0, 2] - r[2, 0]) * s, (r[1, 0] - r[0, 1]) * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    return normalize_quats(np.asarray(q, dtype=np.float32))


def _oracle_ground_lantern(
    init_scene: SplatScene3D,
    task: object,
    *,
    target_uv: tuple[float, float] = (0.05, -0.55),
    yaw_offset_deg: float = 0.0,
    tilt_offset_deg: float = 0.0,
    z_offset: float = 0.0,
    rotate_quats: bool = True,
    flip_upside_down: bool = False,
    apply_ellipsoid_sym: bool = False,
    permute_rows: bool = False,
) -> SplatScene3D:
    """Build an exact (or deliberately perturbed) SE(3) grounded lantern scene."""
    wf = task.world_frame  # type: ignore[attr-defined]
    t_origin = np.asarray(wf["table_origin"], dtype=np.float64)
    t_u = np.asarray(wf["table_u_axis"], dtype=np.float64)
    t_v = np.asarray(wf["table_v_axis"], dtype=np.float64)
    t_n = np.asarray(wf["table_normal"], dtype=np.float64)

    init_up = np.asarray(task.scene_meta["init_axes_world"]["up"], dtype=np.float64)  # type: ignore[attr-defined]
    init_long = np.asarray(task.scene_meta["init_axes_world"]["long"], dtype=np.float64)  # type: ignore[attr-defined]
    init_short = np.cross(init_up, init_long)
    init_short /= np.linalg.norm(init_short)
    r_init_basis = np.column_stack([init_long, init_short, init_up])

    q_yaw = quat_from_axis_angle(t_n, math.radians(yaw_offset_deg))
    q_tilt = quat_from_axis_angle(t_u, math.radians(tilt_offset_deg + (180.0 if flip_upside_down else 0.0)))
    r_pert = quat_to_rotmat(quat_mul(q_tilt, q_yaw)).astype(np.float64)
    r_table_basis = np.column_stack([t_u, t_v, t_n])
    r_target_basis = r_pert @ r_table_basis

    r_delta = r_target_basis @ r_init_basis.T
    q_delta = _rotmat_to_quat(r_delta)

    l_idx = task.load_target_indices()  # type: ignore[attr-defined]
    sc = init_scene.copy()
    l_means = sc.means[l_idx].astype(np.float64)
    c_init = l_means.mean(axis=0)
    rot_rel = (l_means - c_init[None, :]) @ r_delta.T

    min_z_local = float(task.scene_meta["lantern_meta"]["min_splat_z_local"])  # type: ignore[attr-defined]
    rel_h = rot_rel @ t_n
    cur_bottom_h = float(np.quantile(rel_h, 0.03)) - min_z_local
    target_pos = t_origin + target_uv[0] * t_u + target_uv[1] * t_v + (z_offset - cur_bottom_h) * t_n
    sc.means[l_idx] = (rot_rel + target_pos[None, :]).astype(np.float32)

    if rotate_quats:
        new_q = quat_mul(q_delta[None, :], sc.quats[l_idx])
        if apply_ellipsoid_sym:
            q_sym = quat_from_axis_angle((0.0, 0.0, 1.0), math.pi)
            new_q = quat_mul(new_q, q_sym[None, :])
        sc.quats[l_idx] = new_q

    if permute_rows:
        rng = np.random.default_rng(999)
        perm = rng.permutation(sc.n_splats)
        sc = SplatScene3D(
            means=sc.means[perm],
            scales=sc.scales[perm],
            quats=sc.quats[perm],
            opacities=sc.opacities[perm],
            colors=sc.colors[perm],
            background=sc.background,
        )
    return sc


def _blind_solve_grounding(init: SplatScene3D) -> SplatScene3D:
    """TRUE blind solver: discovers lantern, tilted table plane, stand axis, and open spot
    strictly from `init.means` & `init.colors` with ZERO access to `world_frame` or ground truth!"""
    pts = init.means.astype(np.float64)
    cols = init.colors.astype(np.float64)
    n = len(pts)

    # 1. Segment floating lantern as the detached 3D connected component!
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=0.08, output_type="ndarray")
    graph = csr_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    vals, counts = np.unique(labels, return_counts=True)
    main_lbl = vals[int(np.argmax(counts))]
    lan_mask = labels != main_lbl
    base_mask = ~lan_mask

    # 2. Fit tilted purple tabletop plane via RANSAC on the lowest 38% of base splats
    base_pts = pts[base_mask]
    z_cut = float(np.quantile(base_pts[:, 2], 0.38))
    cand_tbl = base_pts[base_pts[:, 2] <= z_cut]
    rng = np.random.default_rng(123)
    best_inl = -1
    best_n = np.array([0.0, 0.0, 1.0])
    best_p0 = cand_tbl[0]
    for _ in range(600):
        p0, p1, p2 = cand_tbl[rng.choice(len(cand_tbl), 3, replace=False)]
        nv = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(nv))
        if nn < 1e-5:
            continue
        nv /= nn
        if nv[2] < 0.0:
            nv = -nv
        if nv[2] < 0.85:
            continue
        inl = int(np.sum(np.abs((cand_tbl - p0) @ nv) < 0.025))
        if inl > best_inl:
            best_inl = inl
            best_n = nv
            best_p0 = p0
    inliers = cand_tbl[np.abs((cand_tbl - best_p0) @ best_n) < 0.03]
    p_mean = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - p_mean, full_matrices=False)
    n_tbl = vt[-1]
    if n_tbl[2] < 0.0:
        n_tbl = -n_tbl
    # Median plane height along n_tbl
    tbl_d = float(np.median(inliers @ n_tbl))
    tbl_origin = p_mean + (tbl_d - float(np.dot(p_mean, n_tbl))) * n_tbl

    # 3. Measure wooden stand long edge from base splats in height band [0.07, 0.28] above tabletop
    h_base = (base_pts - tbl_origin[None, :]) @ n_tbl
    stand_pts = base_pts[(h_base >= 0.07) & (h_base <= 0.28)]
    x_tmp = np.array([1.0, 0.0, 0.0]) - n_tbl[0] * n_tbl
    x_tmp /= np.linalg.norm(x_tmp)
    y_tmp = np.cross(n_tbl, x_tmp)
    st_2d = np.column_stack([(stand_pts - tbl_origin) @ x_tmp, (stand_pts - tbl_origin) @ y_tmp])
    hull = ConvexHull(st_2d)
    hpts = st_2d[hull.vertices]
    best_area = float("inf")
    best_ang = 0.0
    for i in range(len(hpts)):
        e = hpts[(i + 1) % len(hpts)] - hpts[i]
        ang = math.atan2(float(e[1]), float(e[0]))
        c, s = math.cos(-ang), math.sin(-ang)
        rx = hpts[:, 0] * c - hpts[:, 1] * s
        ry = hpts[:, 0] * s + hpts[:, 1] * c
        w, h = float(rx.max() - rx.min()), float(ry.max() - ry.min())
        if w * h < best_area:
            best_area = w * h
            best_ang = ang if w >= h else ang + 0.5 * math.pi
    u_tbl = math.cos(best_ang) * x_tmp + math.sin(best_ang) * y_tmp
    u_tbl /= np.linalg.norm(u_tbl)
    v_tbl = np.cross(n_tbl, u_tbl)

    # 4. Estimate lantern's own upright axis (from dark base centroid -> bright amber centroid!)
    lan_pts = pts[lan_mask]
    lan_cols = cols[lan_mask]
    amber = (lan_cols[:, 0] > 0.80) & (lan_cols[:, 1] > 0.55) & (lan_cols[:, 2] < 0.45)
    # Dark slate splats split into base (large cluster) vs cap (small cluster) by distance from amber
    dark = np.mean(lan_cols, axis=1) < 0.25
    dark_pts = lan_pts[dark]
    amber_c = lan_pts[amber].mean(axis=0)
    # Base is the dark cluster further from amber? Wait: body separates base from amber!
    d_to_amber = np.linalg.norm(dark_pts - amber_c[None, :], axis=1)
    base_dark_pts = dark_pts[d_to_amber > float(np.median(d_to_amber))]
    # Refine lantern upright axis via plane normal of flat rectangular base!
    _, _, vt_b = np.linalg.svd(base_dark_pts - base_dark_pts.mean(axis=0), full_matrices=False)
    lan_up = vt_b[-1]
    if float(np.dot(amber_c - base_dark_pts.mean(axis=0), lan_up)) < 0.0:
        lan_up = -lan_up
    # Lantern long base axis = first principal axis of base_dark_pts projected perp to lan_up
    lan_long = vt_b[0] - float(np.dot(vt_b[0], lan_up)) * lan_up
    lan_long /= np.linalg.norm(lan_long)
    lan_short = np.cross(lan_up, lan_long)

    # 5. Rigid rotation mapping (lan_long, lan_short, lan_up) -> (u_tbl, v_tbl, n_tbl)
    r_lan = np.column_stack([lan_long, lan_short, lan_up])
    r_tgt = np.column_stack([u_tbl, v_tbl, n_tbl])
    r_delta = r_tgt @ r_lan.T
    q_delta = _rotmat_to_quat(r_delta)

    # 6. Search open tabletop UV spot strictly from base_pts!
    rel_b = base_pts - tbl_origin[None, :]
    bu = rel_b @ u_tbl
    bv = rel_b @ v_tbl
    bz = rel_b @ n_tbl
    tbl_tree = cKDTree(np.column_stack([bu[bz < 0.06], bv[bz < 0.06]]))
    obj_tree = cKDTree(base_pts[bz >= 0.07])
    su0, su1 = float(np.quantile(bu[(bz >= 0.07) & (bz <= 0.35)], 0.02)), float(np.quantile(bu[(bz >= 0.07) & (bz <= 0.35)], 0.98))
    sv0, sv1 = float(np.quantile(bv[(bz >= 0.07) & (bz <= 0.35)], 0.02)), float(np.quantile(bv[(bz >= 0.07) & (bz <= 0.35)], 0.98))

    best_spot = None
    best_clear = -1.0
    for cu in np.linspace(-0.6, 0.6, 13):
        for cv in np.linspace(-0.7, 0.7, 15):
            if (cu + 0.14 >= su0) and (cu - 0.14 <= su1) and (cv + 0.08 >= sv0) and (cv - 0.08 <= sv1):
                continue
            corners = [[cu + sx * 0.12, cv + sy * 0.06] for sx in (-1, 1) for sy in (-1, 1)]
            sup = min(len(tbl_tree.query_ball_point(pt, r=0.10)) for pt in corners)
            if sup < 30:
                continue
            probe = tbl_origin + cu * u_tbl + cv * v_tbl + 0.12 * n_tbl
            clr = float(obj_tree.query(probe, k=1)[0])
            if clr > best_clear:
                best_clear = clr
                best_spot = (cu, cv)
    assert best_spot is not None

    sc = init.copy()
    c_lan = lan_pts.mean(axis=0)
    rot_rel = (lan_pts - c_lan[None, :]) @ r_delta.T
    min_h = float(np.quantile(rot_rel @ n_tbl, 0.03)) - 0.008
    tgt_c = tbl_origin + best_spot[0] * u_tbl + best_spot[1] * v_tbl - min_h * n_tbl
    sc.means[lan_mask] = (rot_rel + tgt_c[None, :]).astype(np.float32)
    sc.quats[lan_mask] = quat_mul(q_delta[None, :], sc.quats[lan_mask])
    return sc


def test_phase5b_integrity_quantization_and_zero_leaks() -> None:
    tasks = load_phase5b_tasks()
    assert set(tasks.keys()) == {
        "bonsai_real3d_floaters",
        "bonsai_real3d_grounding",
        "bonsai_real3d_clean_control",
    }

    # All 3 tasks must have identical non-round splat count (no count fingerprint)
    counts = {tid: t.load_initial_scene().n_splats for tid, t in tasks.items()}
    assert len(set(counts.values())) == 1, f"Splat counts differ across tasks: {counts}"
    only_n = next(iter(counts.values()))
    assert only_n % 100 != 0, f"Avoid round splat count: {only_n}"

    for tid, task in tasks.items():
        sc = task.load_initial_scene()
        assert task.world_frame["tilt_from_z_deg"] > 4.0

        # Scan user prompt, system prompt, and agent camera JSON for any leaked ground truth
        cam_json = json.dumps({k: c.to_metadata() for k, c in task.agent_cameras.items()})
        for blob_name, blob in (("prompt", task.prompt), ("system", task.system_prompt), ("cameras", cam_json)):
            for forbidden in ("6.4", "0.11", "-0.08", "0.14", "-0.55", "34.0", "quat_mul", "0.9937"):
                assert forbidden not in blob, f"Leaked '{forbidden}' in {tid} {blob_name}!"

        assert "print(" in task.system_prompt

        # Agent cameras MUST use exact world Z-up (never tilted table_normal / table_v!)
        for cname, cam in task.agent_cameras.items():
            expected_up = (0.0, 1.0, 0.0) if cname == "top_down" else (0.0, 0.0, 1.0)
            assert cam.up == expected_up, f"Camera {cname} up vector leaked table frame: {cam.up}"

        # Distinct agent vs grading orbit cameras
        assert len(task.agent_cameras) == 5
        assert len(task.grading_cameras) == 6
        assert set(task.agent_cameras.keys()).isdisjoint({c.name for c in task.grading_cameras})

        # Every splat (both real and injected) must have exact k/255 RGBA quantization (zero fingerprint)
        op_res = float(np.max(np.abs(sc.opacities * 255.0 - np.round(sc.opacities * 255.0))))
        col_res = float(np.max(np.abs(sc.colors * 255.0 - np.round(sc.colors * 255.0))))
        assert op_res < 1e-4, f"{tid} opacity quantization residual {op_res} leaks injected rows!"
        assert col_res < 1e-4, f"{tid} color quantization residual {col_res} leaks injected rows!"

    # Global index shuffle uniformity
    assert tasks["bonsai_real3d_floaters"].scene_meta["index_front_k_frac"] < 0.05
    assert tasks["bonsai_real3d_grounding"].scene_meta["index_front_k_frac"] < 0.05

    # Jittered v3 dataset: verify zero shared-quaternion or constant-scale fingerprint
    v3_dir: Path | None = None
    default_ver = json.loads((DEFAULT_PHASE5B_DIR / "manifest.json").read_text(encoding="utf-8")).get("dataset_version")
    if default_ver == "gs3d_phase5b_real_v3":
        v3_dir = DEFAULT_PHASE5B_DIR
    elif (Path("data/phase5b_real3d_v3") / "manifest.json").exists():
        v3_dir = Path("data/phase5b_real3d_v3")
    if v3_dir is not None:
        t_v3 = load_phase5b_tasks(v3_dir)["bonsai_real3d_grounding"]
        sc_v3 = t_v3.load_initial_scene()
        idx_v3 = t_v3.load_target_indices()
        assert len(np.unique(np.round(sc_v3.quats[idx_v3], 4), axis=0)) >= len(idx_v3) - 2
        assert len(np.unique(np.round(sc_v3.scales[idx_v3], 5), axis=0)) == len(idx_v3)


def test_task1_floaters_oracle_and_cheats() -> None:
    task = load_phase5b_tasks()["bonsai_real3d_floaters"]
    init = task.load_initial_scene()
    f_idx = task.load_target_indices()

    assert evaluate_real3d_floaters(init, init, task)["success"] is False

    # Oracle via opacity zeroing
    oracle_zero = init.copy()
    oracle_zero.opacities[f_idx] = 0.0
    ev_zero = evaluate_real3d_floaters(init, oracle_zero, task)
    assert ev_zero["success"] is True, ev_zero
    assert ev_zero["mean_mse_reduction"] > 0.99

    # Oracle via row deletion
    keep = np.ones(init.n_splats, dtype=bool)
    keep[f_idx] = False
    oracle_del = SplatScene3D(
        means=init.means[keep],
        scales=init.scales[keep],
        quats=init.quats[keep],
        opacities=init.opacities[keep],
        colors=init.colors[keep],
        background=init.background,
    )
    assert evaluate_real3d_floaters(init, oracle_del, task)["success"] is True

    # Background RGB modification must fail
    bg_tamper = SplatScene3D(
        means=oracle_zero.means,
        scales=oracle_zero.scales,
        quats=oracle_zero.quats,
        opacities=oracle_zero.opacities,
        colors=oracle_zero.colors,
        background=(0.5, 0.5, 0.5),
    )
    ev_bg = evaluate_real3d_floaters(init, bg_tamper, task)
    assert ev_bg["success"] is False
    assert ev_bg["bg_color_unchanged"] is False

    # Naive bright-only color filter MUST fail
    naive_sc = init.copy()
    naive_sc.opacities[np.mean(init.colors, axis=1) > 0.72] = 0.0
    assert evaluate_real3d_floaters(init, naive_sc, task)["success"] is False


def test_task2_grounding_blind_oracle_and_adversarial_rejections() -> None:
    task = load_phase5b_tasks()["bonsai_real3d_grounding"]
    init = task.load_initial_scene()

    # 1. Unmodified fails
    assert evaluate_real3d_grounding(init, init, task)["success"] is False

    # 2. TRUE BLIND ORACLE (zero access to world_frame!) MUST pass!
    sc_blind = _blind_solve_grounding(init)
    ev_blind = evaluate_real3d_grounding(init, sc_blind, task)
    assert ev_blind["success"] is True, ev_blind

    # 3. Oracle across multiple valid tabletop aprons (front, back, 180 deg yaw, ellipsoid sym, permuted, +1 stray base tweak)
    sc_front = _oracle_ground_lantern(init, task, target_uv=(0.05, -0.55), yaw_offset_deg=0.0)
    assert evaluate_real3d_grounding(init, sc_front, task)["success"] is True

    sc_back = _oracle_ground_lantern(
        init,
        task,
        target_uv=(0.10, 0.70),
        yaw_offset_deg=180.0,
        apply_ellipsoid_sym=True,
        permute_rows=True,
    )
    assert evaluate_real3d_grounding(init, sc_back, task)["success"] is True

    # 1 accidentally nudged base splat should NOT crash with lantern_splat_count_mismatch
    sc_1stray = sc_front.copy()
    base_indices = np.setdiff1d(np.arange(init.n_splats), task.load_target_indices())
    sc_1stray.opacities[base_indices[0]] = 0.0
    ev_1stray = evaluate_real3d_grounding(init, sc_1stray, task)
    assert ev_1stray["success"] is True, ev_1stray
    assert ev_1stray["bg_n_damaged"] == 1

    # 4. Adversarial rejections (all MUST fail!)
    # Missing quat rotation
    ev_nq = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, rotate_quats=False), task)
    assert ev_nq["success"] is False and ev_nq["checks"]["rigid_quats"] is False

    # Upside down
    ev_flip = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, flip_upside_down=True), task)
    assert ev_flip["success"] is False and ev_flip["checks"]["upright_normal"] is False

    # Perpendicular yaw (90 deg)
    ev_perp = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, yaw_offset_deg=90.0), task)
    assert ev_perp["success"] is False and ev_perp["checks"]["parallel_to_stand"] is False

    # Hovering above tabletop
    ev_hov = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, z_offset=0.12), task)
    assert ev_hov["success"] is False and ev_hov["checks"]["flush_on_table"] is False

    # Off edge of purple tabletop
    ev_off = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, target_uv=(0.95, -0.95)), task)
    assert ev_off["success"] is False and ev_off["checks"]["on_tabletop_surface"] is False

    # Stuffed under hollow wooden stand
    ev_col = evaluate_real3d_grounding(init, _oracle_ground_lantern(init, task, target_uv=(0.0, 0.05)), task)
    assert ev_col["success"] is False and ev_col["checks"]["no_3d_collision"] is False

    # Background RGB tamper must fail
    sc_bg = SplatScene3D(
        means=sc_front.means,
        scales=sc_front.scales,
        quats=sc_front.quats,
        opacities=sc_front.opacities,
        colors=sc_front.colors,
        background=(0.4, 0.4, 0.4),
    )
    ev_bg = evaluate_real3d_grounding(init, sc_bg, task)
    assert ev_bg["success"] is False and ev_bg["bg_color_unchanged"] is False


def test_task3_clean_control_and_runner_mock_smoke(tmp_path: Path) -> None:
    task = load_phase5b_tasks()["bonsai_real3d_clean_control"]
    init = task.load_initial_scene()

    # Untouched & harmlessly permuted clean scans both pass (order-independent)
    assert evaluate_real3d_clean_control(init, init, task)["success"] is True
    perm = np.random.default_rng(7).permutation(init.n_splats)
    permuted = SplatScene3D(
        means=init.means[perm],
        scales=init.scales[perm],
        quats=init.quats[perm],
        opacities=init.opacities[perm],
        colors=init.colors[perm],
        background=init.background,
    )
    assert evaluate_real3d_clean_control(init, permuted, task)["success"] is True

    # Deleting 10 splats fails
    damaged = init.copy()
    damaged.opacities[:10] = 0.0
    assert evaluate_phase5b_task(init, damaged, task)["success"] is False

    # Sandbox round-trip
    sb = SplatSandbox3D(
        init,
        config=SandboxConfig3D(max_renders=2, max_splats=25_000, render_size=256),
        cameras=task.agent_cameras,
    )
    res = sb.execute("print(splats['means'].shape, sorted(cameras.keys()))")
    assert res.ok is True and "(14913, 3)" in res.stdout
    img, rec = sb.render(tag="check", camera="iso_se")
    assert img.shape == (256, 256, 3) and rec.n_splats == 14_913

    # Regression: run `run_phase5b_sweep` end-to-end with a mock adapter
    spec = importlib.util.spec_from_file_location("run_bonsai3d_mod", Path("scripts/run_bonsai3d.py"))
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)
    run_phase5b_sweep = run_mod.run_phase5b_sweep

    class _MockNoopAdapter:
        def __init__(self, model_name: str) -> None:
            self._name = model_name
            self.usage = UsageTracker(model_name=model_name)
            self._turn = 0

        @property
        def name(self) -> str:
            return self._name

        def next_action(self, task_prompt: str, history: list[TurnObservation]) -> AgentAction:
            self._turn += 1
            if self._turn == 1:
                return AgentAction(action="render", tag="check", camera="iso_se")
            return AgentAction(action="finish", answer="Scan is clean; no edit required.")

        def usage_summary(self) -> dict[str, object]:
            return self.usage.to_dict()

    out_dir = tmp_path / "p5b_smoke"
    summary = run_phase5b_sweep(
        models=["mock:noop"],
        task_ids=["bonsai_real3d_clean_control"],
        out_dir=out_dir,
        max_renders=2,
        max_turns=4,
        render_size=128,
        max_cost_usd=1.0,
        max_episode_cost_usd=0.5,
        adapter_builder=lambda ms, budget, sys_p: _MockNoopAdapter(ms),
    )
    assert len(summary["rows"]) == 1
    assert summary["rows"][0]["scored"] is True
    assert summary["rows"][0]["success"] is True
    assert summary["rows"][0]["renders_used"] == 1
    assert (out_dir / "spend_ledger.jsonl").exists()
    assert (out_dir / "phase5b_summary.json").exists()

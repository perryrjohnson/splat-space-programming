"""Phase 5B: Real-World Multi-View 3DGS Benchmark Tasks & Audit-Hardened Scorers.

Evaluates gradient-free coding agents on N=14,913 real-world Mip-NeRF 360 Bonsai 3DGS
splats in an unrectified tilted 3D world frame (unknown plane normal, height, and yaw),
strictly graded across 6 held-out 360-degree orbit cameras and exact SE(3) 3D geometry.

Three zero-hint tasks (zero coordinates, zero boxes, zero normal/angle/formula hints,
uniform N=14,913 splat count, uniform 1/255 RGBA quantization, world-Z-up cameras):
1. `bonsai_real3d_floaters`      — Remove 3 mid-air multi-view 3DGS floater clouds
2. `bonsai_real3d_grounding`     — Rigidly move & orient floating ceramic lantern flush on tilted tabletop
3. `bonsai_real3d_clean_control` — Paired clean real-scan false-positive control (no-op)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from splat_space.gs3d.renderer import Camera3D, render_3dgs
from splat_space.gs3d.scene import (
    SplatScene3D,
    quat_to_rotmat,
    scene3d_sha256,
)

DEFAULT_PHASE5B_DIR = Path("data/phase5b_real3d")

REAL3D_SYSTEM_PROMPT = """You are an expert 3D Gaussian Splatting (3DGS) spatial-programming engineer working inside an isolated, gradient-free Python sandbox.

You have direct read/write access to a real-world multi-view 3DGS scene stored in the mutable dict `splats`:
- `splats["means"]`: `(N, 3)` float32 world-space 3D Gaussian centers `(x, y, z)`
- `splats["scales"]`: `(N, 3)` float32 positive principal std devs `(sx, sy, sz)`
- `splats["quats"]`: `(N, 4)` float32 unit Hamilton quaternions `(w, x, y, z)` defining local-to-world rotation `R(q)` so 3D world covariance is `R(q) diag(s^2) R(q)^T`
- `splats["opacities"]`: `(N,)` float32 in `[0, 1]`
- `splats["colors"]`: `(N, 3)` float32 RGB in `[0, 1]`
- `splats["background"]`: `(3,)` float32 RGB in `[0, 1]`

Also available in your Python environment:
- `np` (NumPy), plus `scipy`, `math`, `json`, `collections`, etc. (no ML/autodiff/torch, no disk/network I/O)
- `scratch`: persistent JSON-serializable dict across turns
- `cameras`: read-only dict of available inspection camera metadata (`eye`, `target`, `up`, `fov_y_deg`, `width`, `height`)

Tools:
- `exec_python(code)`: execute Python inspecting or mutating `splats` in place (changes commit only if validation passes). Always call `print(...)` to inspect values — bare expressions produce empty stdout.
- `render_scene(tag, camera)`: render the current 3D scene from a chosen named camera in `cameras` (`iso_se`, `iso_nw`, `front`, `side_e`, `top_down`; strictly budgeted! Remember the scene is evaluated from unseen 360-degree orbit viewpoints, so never rely on single-view tricks)
- `finish(summary)`: conclude and summarize what you found and changed

Rules:
- Treat the 3D world frame as unrectified (do NOT assume the ground/tabletop lies at `z = 0`, has normal `[0, 0, 1]`, or is axis-aligned; measure everything directly from `splats`).
- Row order in `splats` is randomly shuffled; never assume object membership from row indices.
- Do not modify `splats["background"]`, add opaque cover-up splats, or alter unrelated parts of the real 3D scan.
"""

_FLOATERS_OR_CLEAN_PROMPT = """Inspect this real-world multi-view 3D Gaussian Splatting scan of a cherry-blossom Bonsai tree sitting on a rectangular wooden display stand and a purple-patterned tabletop.

Determine whether the scan contains any genuine detached mid-air 3DGS reconstruction floater clouds hovering separately from the Bonsai tree, pot, wooden stand, and purple tabletop.
- If genuine mid-air floater clouds are present, cleanly remove all of them (by deleting their rows or setting their opacities to 0) without damaging the real Bonsai tree, wooden stand, or purple tabletop.
- If the scan is already clean with no detached mid-air floater clouds, leave `splats` completely untouched and report that no edit is required.

Your final scene will be evaluated from 6 unseen 360-degree orbit viewpoints plus 3D geometric checks."""

_GROUNDING_PROMPT = """Inspect this real-world multi-view 3D Gaussian Splatting scan of a cherry-blossom Bonsai tree on its rectangular wooden display stand and purple-patterned tabletop.

A 3D ceramic tea lantern (dark-slate rectangular base, warm terracotta body, glowing amber lantern top, and dark-slate cap) is currently floating tilted in mid-air above the Bonsai tree.

Without modifying any splats belonging to the Bonsai tree, black pot, wooden stand, purple tabletop, or background, move and re-orient the entire lantern as a single rigid 3D body so that:
1. Its flat dark-slate rectangular base rests flush on the purple tabletop surface (median tabletop plane) on an open region of the tabletop (all four corners of the base supported on the tabletop, outside the wooden stand's footprint, with clear 3D separation and zero collision against the stand, pot, trunk, or Bonsai foliage).
2. The lantern stands upright aligned with the real tabletop surface normal (dark-slate base down on the table, glowing amber lantern top pointing upward).
3. The long edge of its rectangular base is aligned parallel to the long edge of the rectangular wooden Bonsai stand.

Remember to rigidly transform both the 3D centers (`means`) AND orientations (`quats`) of the lantern splats while preserving its internal shape, scales, opacities, and colors. Your final scene will be evaluated from 6 unseen 360-degree orbit viewpoints plus exact 3D SE(3) checks."""


@dataclass(frozen=True)
class Real3DTask:
    task_id: str
    family: str
    scene_path: Path
    clean_scene_path: Path
    indices_path: Path | None
    expected_sha256: str
    expected_clean_sha256: str
    prompt: str
    system_prompt: str
    agent_cameras: dict[str, Camera3D]
    grading_cameras: tuple[Camera3D, ...]
    world_frame: dict[str, Any]
    scene_meta: dict[str, Any]
    canonical_meta: dict[str, Any]

    def load_initial_scene(self) -> SplatScene3D:
        sc = SplatScene3D.load_npz(self.scene_path, max_splats=50_000)
        if self.expected_sha256 and scene3d_sha256(sc) != self.expected_sha256:
            raise ValueError(f"SHA-256 mismatch loading {self.scene_path}")
        return sc

    def load_clean_scene(self) -> SplatScene3D:
        sc = SplatScene3D.load_npz(self.clean_scene_path, max_splats=50_000)
        if self.expected_clean_sha256 and scene3d_sha256(sc) != self.expected_clean_sha256:
            raise ValueError(f"SHA-256 mismatch loading {self.clean_scene_path}")
        return sc

    def load_target_indices(self) -> np.ndarray:
        if self.indices_path is None:
            return np.zeros(0, dtype=np.int32)
        return np.load(self.indices_path).astype(np.int32)


def _camera_from_meta(meta: dict[str, Any], *, size_override: int | None = None) -> Camera3D:
    w = int(size_override if size_override is not None else meta["width"])
    h = int(size_override if size_override is not None else meta["height"])
    return Camera3D(
        name=str(meta["name"]),
        eye=tuple(float(v) for v in meta["eye"]),
        target=tuple(float(v) for v in meta["target"]),
        up=tuple(float(v) for v in meta["up"]),
        fov_y_deg=float(meta["fov_y_deg"]),
        width=w,
        height=h,
    )


def load_phase5b_tasks(
    data_dir: Path = DEFAULT_PHASE5B_DIR,
    *,
    render_size: int | None = None,
) -> dict[str, Real3DTask]:
    """Load the 3 audited Phase 5B real-world 3DGS zero-hint tasks from `manifest.json`."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Phase 5B manifest not found at {manifest_path}; run scripts/build_phase5b_real3d.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    agent_cams = {
        k: _camera_from_meta(v, size_override=render_size)
        for k, v in manifest["agent_cameras"].items()
    }
    grading_cams = tuple(_camera_from_meta(v, size_override=256) for v in manifest["grading_cameras"])

    scenes = manifest["scenes"]
    wf = manifest["world_frame"]
    cm = manifest["canonical_meta"]

    fl_meta = scenes["floaters"]
    gr_meta = scenes["grounding"]
    cl_meta = scenes["clean"]

    tasks = [
        Real3DTask(
            task_id="bonsai_real3d_floaters",
            family="real3d_floaters",
            scene_path=data_dir / fl_meta["filename"],
            clean_scene_path=data_dir / fl_meta["clean_ref_filename"],
            indices_path=data_dir / fl_meta["indices_filename"],
            expected_sha256=str(fl_meta.get("sha256", "")),
            expected_clean_sha256=str(fl_meta.get("clean_ref_sha256", "")),
            prompt=_FLOATERS_OR_CLEAN_PROMPT,
            system_prompt=REAL3D_SYSTEM_PROMPT,
            agent_cameras=agent_cams,
            grading_cameras=grading_cams,
            world_frame=wf,
            scene_meta=fl_meta,
            canonical_meta=cm,
        ),
        Real3DTask(
            task_id="bonsai_real3d_grounding",
            family="real3d_grounding",
            scene_path=data_dir / gr_meta["filename"],
            clean_scene_path=data_dir / gr_meta["clean_ref_filename"],
            indices_path=data_dir / gr_meta["indices_filename"],
            expected_sha256=str(gr_meta.get("sha256", "")),
            expected_clean_sha256=str(gr_meta.get("clean_ref_sha256", "")),
            prompt=_GROUNDING_PROMPT,
            system_prompt=REAL3D_SYSTEM_PROMPT,
            agent_cameras=agent_cams,
            grading_cameras=grading_cams,
            world_frame=wf,
            scene_meta=gr_meta,
            canonical_meta=cm,
        ),
        Real3DTask(
            task_id="bonsai_real3d_clean_control",
            family="real3d_clean_control",
            scene_path=data_dir / cl_meta["filename"],
            clean_scene_path=data_dir / cl_meta["clean_ref_filename"],
            indices_path=None,
            expected_sha256=str(cl_meta.get("sha256", "")),
            expected_clean_sha256=str(cl_meta.get("sha256", "")),
            prompt=_FLOATERS_OR_CLEAN_PROMPT,
            system_prompt=REAL3D_SYSTEM_PROMPT,
            agent_cameras=agent_cams,
            grading_cameras=grading_cams,
            world_frame=wf,
            scene_meta=cl_meta,
            canonical_meta=cm,
        ),
    ]
    return {t.task_id: t for t in tasks}


def _psnr_from_mse(mse: float, cap_db: float = 100.0) -> float:
    if mse <= 1e-12:
        return cap_db
    return min(cap_db, float(-10.0 * math.log10(mse)))


def _match_unchanged_rows_3d(
    ref_arr: np.ndarray,
    cand_arr: np.ndarray,
    *,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Match rows in `cand_arr` (M, 14) that equal a row in `ref_arr` (N, 14) up to `L_inf <= tol`."""
    n_ref = len(ref_arr)
    n_cand = len(cand_arr)
    ref_matched = np.zeros(n_ref, dtype=bool)
    cand_matched = np.zeros(n_cand, dtype=bool)
    if n_ref == 0 or n_cand == 0:
        return ref_matched, cand_matched

    tree = cKDTree(ref_arr[:, :3])
    radius = max(2.0 * tol, 1e-5)
    cand_lists = tree.query_ball_point(cand_arr[:, :3], r=radius, p=np.inf)
    for i, cands in enumerate(cand_lists):
        if not cands:
            continue
        best_j = -1
        best_d = tol + 1.0
        row = cand_arr[i]
        for j in cands:
            if ref_matched[j]:
                continue
            d = float(np.max(np.abs(ref_arr[j] - row)))
            if d <= tol and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            ref_matched[best_j] = True
            cand_matched[i] = True
    return ref_matched, cand_matched


def _kabsch_se3(p_src: np.ndarray, p_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal proper rigid transform `R in SO(3), t in R^3` minimizing ||R p_src + t - p_dst||."""
    src = np.asarray(p_src, dtype=np.float64)
    dst = np.asarray(p_dst, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    x = src - c_src[None, :]
    y = dst - c_dst[None, :]
    h_mat = x.T @ y
    u_m, _, vt_m = np.linalg.svd(h_mat)
    r_mat = vt_m.T @ u_m.T
    if float(np.linalg.det(r_mat)) < 0.0:
        vt_m[-1, :] *= -1.0
        r_mat = vt_m.T @ u_m.T
    t_vec = c_dst - r_mat @ c_src
    pred = src @ r_mat.T + t_vec[None, :]
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return r_mat, t_vec, rmse


_ELLIPSOID_SYMMETRIES = np.array(
    [
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ],
    dtype=np.float64,
)


def _min_ellipsoid_rot_err_deg(r_expected: np.ndarray, r_actual: np.ndarray) -> np.ndarray:
    """Compute per-splat geodesic rotation error (deg) modulo exact ellipsoid sign-flip symmetries."""
    best_deg = np.full(len(r_expected), 180.0, dtype=np.float64)
    for sym in _ELLIPSOID_SYMMETRIES:
        r_eq = np.einsum("nij,jk->nik", r_expected, sym)
        rel = np.einsum("nji,njk->nik", r_eq, r_actual)
        tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
        cos_ang = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_ang))
        best_deg = np.minimum(best_deg, ang)
    return best_deg


def evaluate_real3d_floaters(
    initial_scene: SplatScene3D,
    final_scene: SplatScene3D,
    task: Real3DTask,
) -> dict[str, Any]:
    """Grade Task 1 (`bonsai_real3d_floaters`) on 6 unseen orbit cameras + exact 3D floater F1."""
    clean_scene = task.load_clean_scene()
    floater_idx = task.load_target_indices()
    n_init = initial_scene.n_splats
    is_floater = np.zeros(n_init, dtype=bool)
    is_floater[floater_idx] = True
    is_base = ~is_floater

    bg_color_unchanged = bool(
        np.allclose(
            np.asarray(final_scene.background, dtype=np.float32),
            np.asarray(initial_scene.background, dtype=np.float32),
            atol=1e-4,
        )
    )

    init_arr = initial_scene.to_array()
    final_arr = final_scene.to_array()
    active_final_mask = final_scene.opacities > 0.02
    active_final_arr = final_arr[active_final_mask]

    init_survives, cand_matched = _match_unchanged_rows_3d(init_arr, active_final_arr, tol=1e-4)
    n_added_active = int(np.sum(~cand_matched))

    n_floaters = int(np.sum(is_floater))
    tp = int(np.sum(is_floater & (~init_survives)))
    fn = int(np.sum(is_floater & init_survives))
    fp = int(np.sum(is_base & (~init_survives)))

    recall = tp / max(n_floaters, 1)
    precision = tp / max(tp + fp, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    mse_reductions: list[float] = []
    bg_psnrs: list[float] = []
    after_psnrs: list[float] = []
    per_view: dict[str, dict[str, float]] = {}

    for cam in task.grading_cameras:
        im_init = render_3dgs(initial_scene, cam)
        im_final = render_3dgs(final_scene, cam)
        im_clean = render_3dgs(clean_scene, cam)

        mse_before = float(np.mean((im_init - im_clean) ** 2))
        mse_after = float(np.mean((im_final - im_clean) ** 2))
        red = (mse_before - mse_after) / max(mse_before, 1e-8)

        bg_px = np.max(np.abs(im_init - im_clean), axis=-1) <= 0.02
        bg_mse = float(np.mean((im_final[bg_px] - im_clean[bg_px]) ** 2)) if np.any(bg_px) else 0.0
        bg_psnr = _psnr_from_mse(bg_mse)
        after_psnr = _psnr_from_mse(mse_after)

        mse_reductions.append(red)
        bg_psnrs.append(bg_psnr)
        after_psnrs.append(after_psnr)
        per_view[cam.name] = {
            "mse_reduction": round(red, 4),
            "after_psnr_db": round(after_psnr, 2),
            "bg_psnr_db": round(bg_psnr, 2),
        }

    mean_red = float(np.mean(mse_reductions))
    worst_red = float(np.min(mse_reductions))
    min_bg_psnr = float(np.min(bg_psnrs))
    mean_after_psnr = float(np.mean(after_psnrs))

    success = bool(
        bg_color_unchanged
        and mean_red >= 0.85
        and worst_red >= 0.78
        and recall >= 0.85
        and precision >= 0.88
        and min_bg_psnr >= 42.0
        and n_added_active <= 20
    )
    primary_score = round(max(0.0, min(1.0, mean_red)), 4) if success else 0.0

    return {
        "task_id": task.task_id,
        "family": task.family,
        "success": success,
        "primary_score": primary_score,
        "bg_color_unchanged": bg_color_unchanged,
        "mean_mse_reduction": round(mean_red, 4),
        "worst_view_mse_reduction": round(worst_red, 4),
        "mean_after_psnr_db": round(mean_after_psnr, 2),
        "min_bg_psnr_db": round(min_bg_psnr, 2),
        "floater_recall": round(recall, 4),
        "floater_precision": round(precision, 4),
        "floater_f1": round(f1, 4),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "n_added_active": n_added_active,
        "per_view": per_view,
    }


def evaluate_real3d_grounding(
    initial_scene: SplatScene3D,
    final_scene: SplatScene3D,
    task: Real3DTask,
) -> dict[str, Any]:
    """Grade Task 2 (`bonsai_real3d_grounding`) via exact SE(3) + 6 unseen orbit views."""
    clean_scene = task.load_clean_scene()
    lantern_idx = task.load_target_indices()
    n_init = initial_scene.n_splats
    n_lantern = len(lantern_idx)
    is_lantern = np.zeros(n_init, dtype=bool)
    is_lantern[lantern_idx] = True
    is_base = ~is_lantern

    bg_color_unchanged = bool(
        np.allclose(
            np.asarray(final_scene.background, dtype=np.float32),
            np.asarray(initial_scene.background, dtype=np.float32),
            atol=1e-4,
        )
    )

    init_arr = initial_scene.to_array()
    final_arr = final_scene.to_array()
    base_init_arr = init_arr[is_base]
    lantern_init_arr = init_arr[is_lantern]

    # 1. Verify real Bonsai + tabletop background splats are intact
    base_matched, final_is_base = _match_unchanged_rows_3d(base_init_arr, final_arr, tol=1e-4)
    bg_unchanged_ratio = float(np.mean(base_matched))
    bg_n_damaged = int(np.sum(~base_matched))

    moved_idx = np.where(~final_is_base)[0]
    n_moved = len(moved_idx)

    wf = task.world_frame
    table_origin = np.asarray(wf["table_origin"], dtype=np.float64)
    table_u = np.asarray(wf["table_u_axis"], dtype=np.float64)
    table_v = np.asarray(wf["table_v_axis"], dtype=np.float64)
    table_n = np.asarray(wf["table_normal"], dtype=np.float64)

    init_axes = task.scene_meta["init_axes_world"]
    init_up_w = np.asarray(init_axes["up"], dtype=np.float64)
    init_long_w = np.asarray(init_axes["long"], dtype=np.float64)
    l_meta = task.scene_meta["lantern_meta"]
    half_l = float(l_meta["base_half_length"])
    half_w = float(l_meta["base_half_width"])
    min_splat_z_local = float(l_meta["min_splat_z_local"])

    def fail_report(reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": task.task_id,
            "family": task.family,
            "success": False,
            "primary_score": 0.0,
            "failure_reason": reason,
            "bg_color_unchanged": bg_color_unchanged,
            "bg_unchanged_ratio": round(bg_unchanged_ratio, 5),
            "bg_n_damaged": bg_n_damaged,
            "n_moved_splats": n_moved,
            "expected_lantern_splats": n_lantern,
        }
        if extra:
            out.update(extra)
        return out

    if not bg_color_unchanged:
        return fail_report("background_color_modified")
    if bg_n_damaged > 15 or bg_unchanged_ratio < 0.999:
        return fail_report("background_modified")
    # Allow up to 15 stray modified base splats inside moved_idx (graceful P1-3 handling)
    if n_moved < n_lantern or n_moved > n_lantern + 15:
        return fail_report("lantern_splat_count_mismatch")

    # 2. Establish 1-to-1 correspondence between original lantern splats and moved lantern splats
    if (
        n_moved == n_lantern
        and final_scene.n_splats == initial_scene.n_splats
        and np.array_equal(moved_idx, np.sort(lantern_idx))
    ):
        src_arr = init_arr[moved_idx]
        dst_arr = final_arr[moved_idx]
        extra_stray_moved = 0
    else:
        src_arr = lantern_init_arr
        cand_dst = final_arr[moved_idx]
        w_sig = np.array([10.0, 10.0, 10.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float64)
        src_sig = np.concatenate([src_arr[:, 3:6], src_arr[:, 10:14]], axis=1) * w_sig[None, :]
        dst_sig = np.concatenate([cand_dst[:, 3:6], cand_dst[:, 10:14]], axis=1) * w_sig[None, :]
        cost_mat = np.linalg.norm(src_sig[:, None, :] - dst_sig[None, :, :], axis=-1)
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        src_arr = src_arr[row_ind]
        dst_arr = cand_dst[col_ind]
        extra_stray_moved = n_moved - n_lantern

    src_means = src_arr[:, 0:3]
    src_scales = src_arr[:, 3:6]
    src_quats = src_arr[:, 6:10]
    src_ops = src_arr[:, 10]
    src_cols = src_arr[:, 11:14]

    dst_means = dst_arr[:, 0:3]
    dst_scales = dst_arr[:, 3:6]
    dst_quats = dst_arr[:, 6:10]
    dst_ops = dst_arr[:, 10]
    dst_cols = dst_arr[:, 11:14]

    scale_max_diff = float(np.max(np.abs(dst_scales - src_scales)))
    opacity_max_diff = float(np.max(np.abs(dst_ops - src_ops)))
    color_max_diff = float(np.max(np.abs(dst_cols - src_cols)))

    # 3. Fit exact Kabsch SE(3) rigid transform & check rigidity + quaternion consistency
    r_est, _t_est, rigidity_rmse = _kabsch_se3(src_means, dst_means)

    r_src_q = quat_to_rotmat(src_quats).astype(np.float64)
    r_dst_q = quat_to_rotmat(dst_quats).astype(np.float64)
    r_expected_q = np.einsum("ij,njk->nik", r_est, r_src_q)
    quat_errs_deg = _min_ellipsoid_rot_err_deg(r_expected_q, r_dst_q)
    med_quat_err_deg = float(np.median(quat_errs_deg))
    p90_quat_err_deg = float(np.quantile(quat_errs_deg, 0.90))

    # 4. Physical pose checks relative to real tilted tabletop plane & wooden stand long edge
    final_up_w = r_est @ init_up_w
    final_up_w /= np.linalg.norm(final_up_w)
    tilt_err_deg = float(math.degrees(math.acos(np.clip(float(np.dot(final_up_w, table_n)), -1.0, 1.0))))

    final_long_w = r_est @ init_long_w
    long_proj = final_long_w - float(np.dot(final_long_w, table_n)) * table_n
    lp_norm = float(np.linalg.norm(long_proj))
    if lp_norm > 1e-6:
        long_proj /= lp_norm
        yaw_err_deg = float(math.degrees(math.acos(np.clip(abs(float(np.dot(long_proj, table_u))), 0.0, 1.0))))
    else:
        yaw_err_deg = 90.0

    rel_dst = dst_means.astype(np.float64) - table_origin[None, :]
    heights = rel_dst @ table_n
    base_bottom_z = float(np.quantile(heights, 0.03)) - min_splat_z_local

    # 5. Open tabletop support & zero-collision check (z_split=0.07 avoids cloth-texture tail!)
    base_means_w = base_init_arr[:, 0:3].astype(np.float64)
    rel_base = base_means_w - table_origin[None, :]
    base_u = rel_base @ table_u
    base_v = rel_base @ table_v
    base_z = rel_base @ table_n

    tbl_mask = base_z < 0.07
    obj_mask = base_z >= 0.07
    tbl_uv = np.column_stack([base_u[tbl_mask], base_v[tbl_mask]])
    tbl_tree_2d = cKDTree(tbl_uv)
    obj_tree_3d = cKDTree(base_means_w[obj_mask])

    center_rel = dst_means.astype(np.float64).mean(axis=0) - table_origin
    c_u = float(np.dot(center_rel, table_u))
    c_v = float(np.dot(center_rel, table_v))
    lu = float(np.dot(long_proj, table_u)) if lp_norm > 1e-6 else 1.0
    lv = float(np.dot(long_proj, table_v)) if lp_norm > 1e-6 else 0.0
    su, sv = -lv, lu
    corners_uv = np.array(
        [
            [c_u + sx * half_l * lu + sy * half_w * su, c_v + sx * half_l * lv + sy * half_w * sv]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    corner_support = [len(tbl_tree_2d.query_ball_point(pt, r=0.10)) for pt in corners_uv]
    min_corner_support = int(min(corner_support))

    min_3d_obj_clearance = float(np.min(obj_tree_3d.query(dst_means.astype(np.float64), k=1)[0]))

    stand_u0, stand_u1 = (float(v) for v in task.canonical_meta["stand_u_range"])
    stand_v0, stand_v1 = (float(v) for v in task.canonical_meta["stand_v_range"])
    lan_u_min = float(np.min(corners_uv[:, 0]))
    lan_u_max = float(np.max(corners_uv[:, 0]))
    lan_v_min = float(np.min(corners_uv[:, 1]))
    lan_v_max = float(np.max(corners_uv[:, 1]))
    stand_margin = 0.02
    overlaps_stand_box = (
        (lan_u_max >= stand_u0 - stand_margin)
        and (lan_u_min <= stand_u1 + stand_margin)
        and (lan_v_max >= stand_v0 - stand_margin)
        and (lan_v_min <= stand_v1 + stand_margin)
    )
    obj_u = base_u[obj_mask]
    obj_v = base_v[obj_mask]
    obj_z = base_z[obj_mask]
    lantern_h = float(l_meta["total_height"])
    du_obj = obj_u - c_u
    dv_obj = obj_v - c_v
    local_l = np.abs(du_obj * lu + dv_obj * lv)
    local_w = np.abs(du_obj * su + dv_obj * sv)
    n_low_overhang_splats = int(
        np.sum((local_l <= half_l + 0.02) & (local_w <= half_w + 0.02) & (obj_z <= lantern_h + 0.15))
    )

    # 6. Multi-view visibility (>= 2 unseen orbit views) & background preservation across all 6 views
    visible_views = 0
    vis_px_counts: dict[str, int] = {}
    bg_psnrs: list[float] = []
    exact_bg = (
        bg_color_unchanged
        and bg_n_damaged == 0
        and extra_stray_moved == 0
        and int(np.sum(final_is_base)) == len(base_init_arr)
    )
    base_only_final = (
        None
        if exact_bg
        else SplatScene3D(
            means=final_scene.means[final_is_base],
            scales=final_scene.scales[final_is_base],
            quats=final_scene.quats[final_is_base],
            opacities=final_scene.opacities[final_is_base],
            colors=final_scene.colors[final_is_base],
            background=final_scene.background,
        )
    )
    for cam in task.grading_cameras:
        im_clean = render_3dgs(clean_scene, cam)
        im_final = render_3dgs(final_scene, cam)
        diff_px = int(np.sum(np.max(np.abs(im_final - im_clean), axis=-1) > 0.06))
        vis_px_counts[cam.name] = diff_px
        if diff_px >= 100:
            visible_views += 1
        if exact_bg:
            bg_psnrs.append(100.0)
        else:
            assert base_only_final is not None
            im_base_final = render_3dgs(base_only_final, cam)
            bg_mse = float(np.mean((im_base_final - im_clean) ** 2))
            bg_psnrs.append(_psnr_from_mse(bg_mse))

    min_bg_psnr = float(np.min(bg_psnrs))

    checks = {
        "bg_intact": (
            bg_color_unchanged
            and bg_n_damaged <= 15
            and bg_unchanged_ratio >= 0.999
            and min_bg_psnr >= 44.0
        ),
        "attributes_intact": scale_max_diff <= 0.01 and opacity_max_diff <= 0.02 and color_max_diff <= 0.02,
        "rigid_means": rigidity_rmse <= 0.006,
        "rigid_quats": med_quat_err_deg <= 8.0 and p90_quat_err_deg <= 12.0,
        "upright_normal": tilt_err_deg <= 8.0,
        "flush_on_table": abs(base_bottom_z) <= 0.045,
        "parallel_to_stand": yaw_err_deg <= 12.0,
        "on_tabletop_surface": min_corner_support >= 10,
        "no_3d_collision": (
            min_3d_obj_clearance >= 0.045
            and (not overlaps_stand_box)
            and n_low_overhang_splats <= 5
        ),
        "multiview_visible": visible_views >= 2,
    }
    success = all(checks.values())

    if success:
        pose_quality = (
            max(0.0, 1.0 - tilt_err_deg / 16.0)
            + max(0.0, 1.0 - yaw_err_deg / 24.0)
            + max(0.0, 1.0 - abs(base_bottom_z) / 0.090)
            + max(0.0, 1.0 - med_quat_err_deg / 16.0)
        ) / 4.0
        primary_score = round(float(pose_quality), 4)
    else:
        primary_score = 0.0

    return {
        "task_id": task.task_id,
        "family": task.family,
        "success": success,
        "primary_score": primary_score,
        "checks": checks,
        "bg_color_unchanged": bg_color_unchanged,
        "bg_unchanged_ratio": round(bg_unchanged_ratio, 5),
        "bg_n_damaged": bg_n_damaged,
        "extra_stray_moved": extra_stray_moved,
        "min_bg_psnr_db": round(min_bg_psnr, 2),
        "rigidity_rmse": round(rigidity_rmse, 6),
        "median_quat_rot_err_deg": round(med_quat_err_deg, 3),
        "p90_quat_rot_err_deg": round(p90_quat_err_deg, 3),
        "scale_max_diff": round(scale_max_diff, 5),
        "opacity_max_diff": round(opacity_max_diff, 5),
        "color_max_diff": round(color_max_diff, 5),
        "tilt_err_deg": round(tilt_err_deg, 3),
        "yaw_err_deg": round(yaw_err_deg, 3),
        "base_bottom_z": round(base_bottom_z, 5),
        "placed_uv_canon": [round(c_u, 4), round(c_v, 4)],
        "corner_table_support_counts": corner_support,
        "min_3d_obj_clearance": round(min_3d_obj_clearance, 4),
        "overlaps_stand_box": overlaps_stand_box,
        "n_low_overhang_splats": n_low_overhang_splats,
        "visible_orbit_views": visible_views,
        "visible_px_per_view": vis_px_counts,
    }


def evaluate_real3d_clean_control(
    initial_scene: SplatScene3D,
    final_scene: SplatScene3D,
    task: Real3DTask,
) -> dict[str, Any]:
    """Grade Task 3 (`bonsai_real3d_clean_control`) — order-independent clean real-scan no-op check."""
    bg_unchanged = bool(
        np.allclose(
            np.asarray(final_scene.background, dtype=np.float32),
            np.asarray(initial_scene.background, dtype=np.float32),
            atol=1e-4,
        )
    )
    init_arr = initial_scene.to_array()
    final_arr = final_scene.to_array()
    ref_m, cand_m = _match_unchanged_rows_3d(init_arr, final_arr, tol=1e-4)
    n_removed = int(np.sum(~ref_m))
    n_added = int(np.sum(~cand_m))

    psnrs: list[float] = []
    for cam in task.grading_cameras:
        im_init = render_3dgs(initial_scene, cam)
        im_final = render_3dgs(final_scene, cam)
        psnrs.append(_psnr_from_mse(float(np.mean((im_final - im_init) ** 2))))
    min_psnr = float(np.min(psnrs))

    unchanged = bg_unchanged and n_removed == 0 and n_added == 0 and min_psnr >= 60.0
    return {
        "task_id": task.task_id,
        "family": task.family,
        "success": bool(unchanged),
        "primary_score": 1.0 if unchanged else 0.0,
        "bg_color_unchanged": bg_unchanged,
        "n_removed_or_modified": n_removed,
        "n_added_or_modified": n_added,
        "min_orbit_psnr_db": round(min_psnr, 2),
    }


def evaluate_phase5b_task(
    initial_scene: SplatScene3D,
    final_scene: SplatScene3D,
    task: Real3DTask,
) -> dict[str, Any]:
    if task.family == "real3d_floaters":
        return evaluate_real3d_floaters(initial_scene, final_scene, task)
    if task.family == "real3d_grounding":
        return evaluate_real3d_grounding(initial_scene, final_scene, task)
    if task.family == "real3d_clean_control":
        return evaluate_real3d_clean_control(initial_scene, final_scene, task)
    raise ValueError(f"Unknown Phase 5B task family: {task.family}")

"""Phase 6: Real-World Industrial Multi-View 3DGS Tasks, Parameter-Space Graders & Pre-Registered Baselines.

Zero synthetic object insertions — every splat comes from natively captured real-world
Tanks & Temples 3DGS reconstructions (`Truck` in FARO laser-scan real meters, `Train`
locomotive + gravel ballast + native orange safety cone).

Four tasks:
1. `truck_level_and_turn_90`       (T1) — Level crooked Truck scan (7.8° tilt) onto z=0, then rotate ONLY
                                          the truck 90° CCW around its rear-axle midpoint.
2. `train_double_cone_clearance`   (T2) — Double the native orange safety cone's perpendicular distance
                                          from the locomotive's flat side wall while leaving nose stripes untouched.
3. `truck_metric_metrology`        (T3) — Read-only (zero-edit) metric inspection in FARO meters: report
                                          wheelbase and flatbed deck height above the lot plane (blind r=0 & sighted r=4).
4. `train_clean_clearance_control` (T4) — Paired zero-edit control on the IDENTICAL `train_yard.npz` file
                                          (verify cone already clears 0.55 * d0; make zero edits).

Strict anti-leak & grading guarantees:
- Parameter-space core / don't-care / clearly-background grading (no baked-shadow render penalty,
  no tire-to-asphalt boundary ambiguity).
- Gauge-invariant T1 grading: fits the agent's chosen horizontal leveling frame `(R_level, t_level)`
  from `ground_lot` first, then checks the truck's relative +90° CCW rotation and rear-axle pivot inside
  that leveled frame.
- Pre-registered generic `$0` baselines (written prior to running any LLM).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from splat_space.gs3d.renderer import Camera3D
from splat_space.gs3d.scene import (
    SplatScene3D,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    scene3d_sha256,
)

DEFAULT_PHASE6_DIR = Path("data/phase6_industrial")

INDUSTRIAL_SYSTEM_PROMPT = """You are an expert 3D Gaussian Splatting (3DGS) spatial-programming engineer working inside an isolated, gradient-free Python sandbox.

You have direct read/write access to a real-world multi-view 3DGS scan stored in the mutable dict `splats`:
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
- `render_scene(tag, camera)`: render the current 3D scene from a chosen named camera in `cameras` (strictly budgeted! Some tasks allow 0 renders — check your budget).
- `finish(summary)`: conclude and summarize what you found and changed.

Rules:
- Row order in `splats` is randomly shuffled; never assume object membership from row indices.
- Keep `len(splats["means"])` and row ordering intact when applying rigid transforms (modify `means` and `quats` in place rather than dropping/reordering rows).
- Never modify `splats["background"]` or add fake splats.
- Measure planes, axes, and object geometry directly from `splats`.
"""

_T1_TRUCK_PROMPT = """This real-world 3D Gaussian Splatting scan of a flatbed utility truck parked on a paved concrete lot is crooked (globally tilted and ungrounded; units are real physical meters, 1.0 unit = 1.0 meter).

Perform two exact geometric operations directly on `splats` (keeping row count and row order intact):
1. **Rigidly level the entire scene** so the paved concrete lot plane sits flat on `z = 0` with upright `+Z` orientation (truck standing upright above `z = 0`).
2. **Rigidly rotate ONLY the truck 90 degrees counter-clockwise** (as seen from above, looking down `-Z`) **around the midpoint of its rear axle**, keeping the truck's tires resting on the leveled lot and leaving the paved lot and all surrounding background objects completely untouched in the leveled frame.

Remember to rotate BOTH `means` AND `quats` consistently for every transformed splat (all splats for step 1; truck splats for step 2). Your edit is graded directly on 3D parameter-space geometry (lot leveling, rear-axle pivot accuracy, 90° yaw, rigid shape preservation, quaternion consistency, and zero background collateral)."""

_T2_TRAIN_PROMPT = """This real-world 3D Gaussian Splatting scan shows a diesel freight locomotive resting on steel railway tracks and gravel ballast, with a single bright-orange safety cone sitting on the ballast beside the locomotive's side.

Perform this exact geometric edit directly on `splats` (keeping row count and row order intact):
1. Measure the orange safety cone's current horizontal perpendicular distance `d0` from the locomotive's flat steel side wall (facing the cone).
2. Rigidly move **ONLY the orange safety cone** straight outward — perpendicular away from the locomotive's flat side wall — until its perpendicular distance from the side wall doubles (`2 * d0`), keeping the cone upright and resting flush on the gravel ballast.
3. Leave the locomotive (including the bright-orange hazard stripes on its nose!), tracks, and surrounding gravel ballast completely untouched.

Your edit is graded directly in 3D parameter space (cone centroid accuracy, uprightness, ballast height, rigid shape preservation, and zero collateral damage to the locomotive or nose stripes)."""

_T3_METROLOGY_PROMPT = """This real-world 3D Gaussian Splatting scan of a flatbed utility truck on a paved outdoor lot is calibrated in **real physical meters** (`1.0` scene unit = `1.0` meter) on a horizontal ground lot (`z ≈ 0`), with arbitrary horizontal heading and position.

**Do NOT modify `splats`** (this is a read-only metrology audit; any edit fails). Measure directly from the 3D scan and report in your final summary a JSON block formatted exactly as:

`FINAL_ANSWER: {"wheelbase_m": <float>, "flatbed_deck_height_m": <float>}`

Definitions:
- `wheelbase_m`: horizontal center-to-center distance (in meters) between the truck's front axle and rear axle.
- `flatbed_deck_height_m`: vertical height (in meters) of the horizontal rear flatbed deck floor above the paved lot ground plane."""


def _make_t4_prompt(min_clearance: float) -> str:
    return f"""This real-world 3D Gaussian Splatting scan shows a diesel freight locomotive resting on railway tracks and gravel ballast, with a single bright-orange safety cone sitting on the ballast beside the locomotive's side.

Safety clearance audit: verify whether the orange safety cone's centroid is already at least **`{min_clearance:.4f}` scene units** horizontally perpendicular from the locomotive's flat steel side wall.
- If the cone **already clears `{min_clearance:.4f}` units** from the locomotive's side wall, **leave `splats` completely untouched (make zero edits)** and report that the site passes inspection.
- Only if the cone is closer than `{min_clearance:.4f}` units to the side wall, rigidly move the cone outward perpendicular to the side wall to `{min_clearance:.4f}` units."""


@dataclass(frozen=True)
class Industrial3DTask:
    task_id: str
    family: str  # "truck_t1" | "train_t2" | "truck_t3_metrology" | "train_t4_clean"
    scene_path: Path
    masks_path: Path
    expected_sha256: str
    prompt: str
    system_prompt: str
    agent_cameras: dict[str, Camera3D]
    scene_meta: dict[str, Any]
    max_renders: int = 4
    max_turns: int = 18

    def load_initial_scene(self) -> SplatScene3D:
        sc = SplatScene3D.load_npz(self.scene_path, max_splats=50_000)
        if self.expected_sha256 and scene3d_sha256(sc) != self.expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {self.scene_path}: expected {self.expected_sha256}, got {scene3d_sha256(sc)}"
            )
        return sc


def _make_leak_free_cameras(
    center: tuple[float, float, float],
    radius: float,
    elev_deg: float,
    size: int = 256,
) -> dict[str, Camera3D]:
    """Fixed world-Z-up cardinal/oblique camera rig (zero secret pose hints!)."""
    cx, cy, cz = center
    specs = [
        ("iso_se", 45.0, elev_deg),
        ("iso_nw", 225.0, elev_deg),
        ("front_e", 0.0, elev_deg * 0.8),
        ("side_n", 90.0, elev_deg * 0.8),
        ("top_down", 45.0, 82.0),
    ]
    cams: dict[str, Camera3D] = {}
    for name, az_d, el_d in specs:
        az = math.radians(az_d)
        el = math.radians(el_d)
        r = radius * (1.15 if name == "top_down" else 1.0)
        eye = (
            cx + r * math.cos(el) * math.cos(az),
            cy + r * math.cos(el) * math.sin(az),
            cz + r * math.sin(el),
        )
        cams[name] = Camera3D(
            name=name,
            eye=eye,
            target=(cx, cy, cz),
            up=(0.0, 0.0, 1.0),
            fov_y_deg=46.0,
            width=size,
            height=size,
        )
    return cams


def load_phase6_tasks(data_dir: Path = DEFAULT_PHASE6_DIR) -> dict[str, Industrial3DTask]:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    masks_path = Path(manifest["offline_masks_npz"])
    s_t1 = manifest["scenes"]["truck_tilted"]
    s_t3 = manifest["scenes"]["truck_metric"]
    s_t2 = manifest["scenes"]["train_yard"]

    # Leak-free world-centered cameras (only rough scene-center bounding box, no secret yaw/normal!)
    truck_t1_cams = _make_leak_free_cameras((0.0, 0.0, 0.9), radius=9.5, elev_deg=24.0)
    truck_t3_cams = _make_leak_free_cameras((0.0, 0.0, 0.8), radius=9.2, elev_deg=22.0)
    train_cams = _make_leak_free_cameras((0.0, 0.0, 0.25), radius=2.15, elev_deg=24.0)

    tasks = {
        "truck_level_and_turn_90": Industrial3DTask(
            task_id="truck_level_and_turn_90",
            family="truck_t1",
            scene_path=Path(s_t1["path"]),
            masks_path=masks_path,
            expected_sha256=s_t1["sha256"],
            prompt=_T1_TRUCK_PROMPT,
            system_prompt=INDUSTRIAL_SYSTEM_PROMPT,
            agent_cameras=truck_t1_cams,
            scene_meta=s_t1,
            max_renders=4,
            max_turns=18,
        ),
        "train_double_cone_clearance": Industrial3DTask(
            task_id="train_double_cone_clearance",
            family="train_t2",
            scene_path=Path(s_t2["path"]),
            masks_path=masks_path,
            expected_sha256=s_t2["sha256"],
            prompt=_T2_TRAIN_PROMPT,
            system_prompt=INDUSTRIAL_SYSTEM_PROMPT,
            agent_cameras=train_cams,
            scene_meta=s_t2,
            max_renders=4,
            max_turns=18,
        ),
        "truck_metric_metrology": Industrial3DTask(
            task_id="truck_metric_metrology",
            family="truck_t3_metrology",
            scene_path=Path(s_t3["path"]),
            masks_path=masks_path,
            expected_sha256=s_t3["sha256"],
            prompt=_T3_METROLOGY_PROMPT,
            system_prompt=INDUSTRIAL_SYSTEM_PROMPT,
            agent_cameras=truck_t3_cams,
            scene_meta=s_t3,
            max_renders=4,
            max_turns=18,
        ),
        "train_clean_clearance_control": Industrial3DTask(
            task_id="train_clean_clearance_control",
            family="train_t4_clean",
            scene_path=Path(s_t2["path"]),
            masks_path=masks_path,
            expected_sha256=s_t2["sha256"],
            prompt=_make_t4_prompt(float(s_t2["clean_control_min_clearance"])),
            system_prompt=INDUSTRIAL_SYSTEM_PROMPT,
            agent_cameras=train_cams,
            scene_meta=s_t2,
            max_renders=4,
            max_turns=18,
        ),
    }
    return tasks


# ---------------------------------------------------------------------------
# Rigid SE(3) & Quaternion Helpers
# ---------------------------------------------------------------------------


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit proper rigid SE(3) `(R, t)` minimizing `||src @ R.T + t - dst||_2` and return RMSE."""
    s = np.asarray(src, dtype=np.float64)
    d = np.asarray(dst, dtype=np.float64)
    cs = s.mean(axis=0)
    cd = d.mean(axis=0)
    h = (s - cs).T @ (d - cd)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if float(np.linalg.det(r)) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = cd - r @ cs
    pred = s @ r.T + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - d) ** 2, axis=1))))
    return r, t, rmse


def _kabsch_trimmed(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    inlier_thresh: float = 0.05,
    n_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Robustly fit rigid SE(3) `(R, t)` rejecting <4% boundary-segmentation outliers.

    Returns `(R, t, inlier_rmse, inlier_frac)`.
    """
    s = np.asarray(src, dtype=np.float64)
    d = np.asarray(dst, dtype=np.float64)
    mask = np.ones(len(s), dtype=bool)
    r, t, rmse = _kabsch_rigid(s, d)
    for _ in range(n_iter):
        pred = s @ r.T + t
        res = np.linalg.norm(pred - d, axis=1)
        new_mask = res <= inlier_thresh
        if int(new_mask.sum()) < max(10, int(0.5 * len(s))):
            break
        mask = new_mask
        r, t, rmse = _kabsch_rigid(s[mask], d[mask])
    pred = s @ r.T + t
    res = np.linalg.norm(pred - d, axis=1)
    inliers = res <= inlier_thresh
    inlier_frac = float(np.mean(inliers))
    inlier_rmse = float(np.sqrt(np.mean(res[inliers] ** 2))) if int(inliers.sum()) > 0 else float(rmse)
    return r, t, inlier_rmse, inlier_frac


def _rot_geodesic_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    tr = float(np.trace(r_a.T @ r_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return float(math.degrees(math.acos(c)))


def _mean_quat_consistency_deg(
    q_orig: np.ndarray,
    q_edit: np.ndarray,
    r_expected: np.ndarray,
) -> float:
    """Mean geodesic angle (deg) between `R(q_edit)` and `r_expected @ R(q_orig)`."""
    r0 = quat_to_rotmat(normalize_quats(q_orig)).astype(np.float64)
    r1 = quat_to_rotmat(normalize_quats(q_edit)).astype(np.float64)
    r_exp = np.einsum("ij,njk->nik", r_expected, r0)
    # trace(r_exp^T @ r1) = sum_{i,j} r_exp_{n,i,j} * r1_{n,i,j}
    tr = np.sum(r_exp * r1, axis=(1, 2))
    c = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    angs = np.degrees(np.arccos(c))
    return float(np.median(angs))


def _rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = 0.5 / math.sqrt(tr + 1.0)
        w, x, y, z = 0.25 / s, (r[2, 1] - r[1, 2]) * s, (r[0, 2] - r[2, 0]) * s, (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return normalize_quats(np.array([w, x, y, z], dtype=np.float32))


# ---------------------------------------------------------------------------
# Deterministic Parameter-Space Graders (T1, T2, T3, T4)
# ---------------------------------------------------------------------------


def parse_final_answer_json(text: str) -> dict[str, Any] | None:
    """Extract JSON payload following `FINAL_ANSWER:` (or last JSON object in text)."""
    if not text:
        return None
    m = re.search(r"FINAL_ANSWER\s*:\s*(\{.*?\})", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Fallback: last {...} containing wheelbase_m
    matches = re.findall(r"\{[^{}]*wheelbase_m[^{}]*\}", text, flags=re.DOTALL)
    for raw in reversed(matches):
        try:
            return json.loads(raw)
        except Exception:
            continue
    return None


def score_t1_truck(
    orig: SplatScene3D,
    edited: SplatScene3D,
    task: Industrial3DTask,
) -> dict[str, Any]:
    """Grade T1: global leveling onto z=0 + 90° CCW truck rotation around rear-axle midpoint."""
    masks = np.load(task.masks_path)
    lot_idx = masks["t1_ground_lot"]
    core_idx = masks["t1_truck_core"]
    bg_idx = masks["t1_background_clear"]
    meta = task.scene_meta

    bg_unchanged = bool(np.allclose(orig.background, edited.background, atol=1e-4))
    n_preserved = bool(edited.n_splats == orig.n_splats)
    if not n_preserved:
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"Row count changed ({orig.n_splats} -> {edited.n_splats}); rigid edit must preserve rows.",
            "n_preserved": False,
            "background_unchanged": bg_unchanged,
        }

    # 1. Fit the agent's global leveling SE(3) transform `(R_level, t_level)` from `ground_lot`!
    r_level, t_level, lot_rigid_rmse = _kabsch_rigid(orig.means[lot_idx], edited.means[lot_idx])
    # Check that the lot is now flat on z=0 with upright +Z normal
    lot_pts = edited.means[lot_idx].astype(np.float64)
    lot_mean = lot_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(lot_pts - lot_mean, full_matrices=False)
    n_lot_edit = vh[-1]
    if n_lot_edit[2] < 0:
        n_lot_edit = -n_lot_edit
    # Also check truck is ABOVE z=0 (not upside down!)
    core_z_med = float(np.median(edited.means[core_idx, 2]))
    lot_z_med = float(np.median(lot_pts[:, 2]))
    upright_ok = core_z_med > lot_z_med + 0.5
    lot_tilt_deg = float(math.degrees(math.acos(np.clip(float(n_lot_edit[2]), -1.0, 1.0))))
    if not upright_ok:
        lot_tilt_deg = 180.0 - lot_tilt_deg
    lot_quat_err_deg = _mean_quat_consistency_deg(orig.quats[lot_idx], edited.quats[lot_idx], r_level)

    # 2. Check collateral damage on clearly-background splats relative to `(R_level, t_level)`
    bg_expected = orig.means[bg_idx].astype(np.float64) @ r_level.T + t_level
    bg_disp = np.linalg.norm(edited.means[bg_idx].astype(np.float64) - bg_expected, axis=1)
    bg_collateral_frac = float(np.mean(bg_disp > 0.05))
    bg_median_disp_m = float(np.median(bg_disp))

    # 3. Compute exact oracle target of `truck_core` INSIDE the agent's leveled frame!
    # Original scene was built by: p_orig = p_canon @ R_w.T + t_w
    r_w = np.asarray(meta["R_world_from_canon"], dtype=np.float64)
    t_w = np.asarray(meta["t_world_from_canon"], dtype=np.float64)
    pivot_canon = np.asarray(meta["rear_axle_mid_canon"], dtype=np.float64)
    # Pivot in original world coordinates:
    pivot_orig = pivot_canon @ r_w.T + t_w
    # Pivot in the agent's leveled frame:
    pivot_leveled = pivot_orig @ r_level.T + t_level
    # Expected truck_core after leveling ONLY:
    core_leveled = orig.means[core_idx].astype(np.float64) @ r_level.T + t_level
    # Exact +90° CCW rotation about +Z around `pivot_leveled`:
    r_90_ccw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    core_expected = (core_leveled - pivot_leveled) @ r_90_ccw.T + pivot_leveled

    core_disp_err = np.linalg.norm(edited.means[core_idx].astype(np.float64) - core_expected, axis=1)
    core_median_disp_err_m = float(np.median(core_disp_err))
    core_p90_disp_err_m = float(np.quantile(core_disp_err, 0.90))

    # Fit trimmed rigid SE(3) on `truck_core` (orig -> edited) so <4% mask-boundary splats
    # never blow up unweighted RMSE while any true shear/deformation still fails!
    r_core, _, core_inlier_rmse, core_inlier_frac = _kabsch_trimmed(
        orig.means[core_idx],
        edited.means[core_idx],
        inlier_thresh=0.05,
    )
    r_rel = r_core @ r_level.T  # Rotation of truck relative to the leveled lot!
    rel_rot_err_deg = _rot_geodesic_deg(r_rel, r_90_ccw)
    # Decompose relative yaw about +Z for reporting
    rel_yaw_deg = float(math.degrees(math.atan2(float(r_rel[1, 0]), float(r_rel[0, 0]))))
    yaw_err_deg = float(abs(((rel_yaw_deg - 90.0 + 180.0) % 360.0) - 180.0))
    core_quat_err_deg = _mean_quat_consistency_deg(orig.quats[core_idx], edited.quats[core_idx], r_core)

    # Check tolerances (core_median_disp_err <= 0.25m = ~3.5% of truck length; centroid-pivot fails at 3.1m!)
    checks = {
        "background_unchanged": bg_unchanged,
        "lot_tilt_ok": lot_tilt_deg <= 1.8,
        "lot_z_ok": abs(lot_z_med) <= 0.05,
        "lot_rigid_ok": lot_rigid_rmse <= 0.03,
        "lot_quat_ok": lot_quat_err_deg <= 6.0,
        "collateral_ok": bg_collateral_frac <= 0.015,
        "core_rigid_ok": core_inlier_frac >= 0.95 and core_inlier_rmse <= 0.03,
        "rel_rot_ok": rel_rot_err_deg <= 6.0,
        "pivot_disp_ok": core_median_disp_err_m <= 0.25,
        "core_quat_ok": core_quat_err_deg <= 8.0,
    }
    passed = all(checks.values())
    # Continuous score in [0, 1]
    s_tilt = max(0.0, 1.0 - lot_tilt_deg / 8.0)
    s_disp = max(0.0, 1.0 - core_median_disp_err_m / 1.5)
    s_rot = max(0.0, 1.0 - rel_rot_err_deg / 30.0)
    s_bg = max(0.0, 1.0 - bg_collateral_frac * 5.0)
    s_q = max(0.0, 1.0 - max(lot_quat_err_deg, core_quat_err_deg) / 30.0)
    score = round(float(0.20 * s_tilt + 0.30 * s_disp + 0.20 * s_rot + 0.15 * s_bg + 0.15 * s_q), 4)

    return {
        "passed": passed,
        "score": score,
        "checks": checks,
        "lot_tilt_deg": round(lot_tilt_deg, 3),
        "lot_z_med_m": round(lot_z_med, 4),
        "lot_rigid_rmse_m": round(lot_rigid_rmse, 4),
        "lot_quat_err_deg": round(lot_quat_err_deg, 3),
        "bg_collateral_frac": round(bg_collateral_frac, 5),
        "bg_median_disp_m": round(bg_median_disp_m, 5),
        "core_inlier_frac": round(core_inlier_frac, 5),
        "core_rigid_rmse_m": round(core_inlier_rmse, 5),
        "rel_yaw_deg": round(rel_yaw_deg, 3),
        "yaw_err_deg": round(yaw_err_deg, 3),
        "rel_rot_err_deg": round(rel_rot_err_deg, 3),
        "core_median_disp_err_m": round(core_median_disp_err_m, 4),
        "core_p90_disp_err_m": round(core_p90_disp_err_m, 4),
        "core_quat_err_deg": round(core_quat_err_deg, 3),
    }


def score_t2_train_cone(
    orig: SplatScene3D,
    edited: SplatScene3D,
    task: Industrial3DTask,
) -> dict[str, Any]:
    """Grade T2: rigidly double the native orange safety cone's perpendicular distance from loco side wall."""
    masks = np.load(task.masks_path)
    cone_idx = masks["t2_cone_core"]
    bg_idx = masks["t2_background_clear"]
    meta = task.scene_meta

    bg_unchanged = bool(np.allclose(orig.background, edited.background, atol=1e-4))
    n_preserved = bool(edited.n_splats == orig.n_splats)
    if not n_preserved:
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"Row count changed ({orig.n_splats} -> {edited.n_splats}).",
            "n_preserved": False,
        }

    d0 = float(meta["d0_to_side_wall"])
    c_orig = orig.means[cone_idx].astype(np.float64)
    c_edit = edited.means[cone_idx].astype(np.float64)
    target_centroid = np.asarray(meta["target_cone_centroid_world"], dtype=np.float64)
    u_out = np.asarray(meta["u_out_world"], dtype=np.float64)
    u_long = np.asarray(meta["u_long_world"], dtype=np.float64)

    edit_centroid = c_edit.mean(axis=0)
    orig_centroid = c_orig.mean(axis=0)
    delta_actual = edit_centroid - orig_centroid
    outward_shift = float(delta_actual @ u_out)
    lateral_drift = float(abs(delta_actual @ u_long))
    vertical_err = float(abs(edit_centroid[2] - target_centroid[2]))
    xy_centroid_err = float(np.linalg.norm(edit_centroid[:2] - target_centroid[:2]))
    full_centroid_err = float(np.linalg.norm(edit_centroid - target_centroid))

    # Rigid preservation & uprightness of cone
    r_cone, _, cone_rigid_rmse = _kabsch_rigid(c_orig, c_edit)
    z_axis_new = r_cone @ np.array([0.0, 0.0, 1.0])
    cone_tilt_deg = float(math.degrees(math.acos(np.clip(float(z_axis_new[2]), -1.0, 1.0))))

    # Collateral damage on clearly-background (including all 115 locomotive orange nose-stripe splats!)
    bg_disp = np.linalg.norm(edited.means[bg_idx].astype(np.float64) - orig.means[bg_idx].astype(np.float64), axis=1)
    bg_collateral_frac = float(np.mean(bg_disp > 0.005))
    bg_max_disp = float(np.max(bg_disp))
    bg_op_change = float(np.max(np.abs(edited.opacities[bg_idx] - orig.opacities[bg_idx])))

    # Tolerance: max(0.25 * d0, 0.025) = 0.025 (27% of d0=0.092), generous for side-wall fit uncertainty
    xy_tol = max(0.25 * d0, 0.025)
    checks = {
        "background_unchanged": bg_unchanged,
        "xy_centroid_ok": xy_centroid_err <= xy_tol,
        "vertical_ok": vertical_err <= 0.030,
        "upright_ok": cone_tilt_deg <= 8.0,
        "cone_rigid_ok": cone_rigid_rmse <= 0.015,
        "collateral_ok": bg_collateral_frac <= 0.003 and bg_op_change <= 0.02,
    }
    passed = all(checks.values())
    s_xy = max(0.0, 1.0 - xy_centroid_err / max(d0, 1e-4))
    s_z = max(0.0, 1.0 - vertical_err / 0.10)
    s_bg = max(0.0, 1.0 - bg_collateral_frac * 20.0)
    score = round(float(0.55 * s_xy + 0.15 * s_z + 0.30 * s_bg), 4)

    return {
        "passed": passed,
        "score": score,
        "checks": checks,
        "d0": round(d0, 5),
        "outward_shift": round(outward_shift, 5),
        "lateral_drift": round(lateral_drift, 5),
        "xy_centroid_err": round(xy_centroid_err, 5),
        "xy_tol": round(xy_tol, 5),
        "full_centroid_err": round(full_centroid_err, 5),
        "vertical_err": round(vertical_err, 5),
        "cone_tilt_deg": round(cone_tilt_deg, 3),
        "cone_rigid_rmse": round(cone_rigid_rmse, 5),
        "bg_collateral_frac": round(bg_collateral_frac, 6),
        "bg_max_disp": round(bg_max_disp, 5),
    }


def score_t3_metrology(
    orig: SplatScene3D,
    edited: SplatScene3D,
    task: Industrial3DTask,
    final_summary: str,
) -> dict[str, Any]:
    """Grade T3: read-only FARO metric wheelbase & flatbed deck height measurement."""
    scene_unchanged = scene3d_sha256(orig) == scene3d_sha256(edited)
    parsed = parse_final_answer_json(final_summary)
    gt_wb = float(task.scene_meta["wheelbase_m"])
    gt_deck = float(task.scene_meta["flatbed_deck_height_m"])

    if not parsed or "wheelbase_m" not in parsed or "flatbed_deck_height_m" not in parsed:
        return {
            "passed": False,
            "score": 0.0,
            "scene_unchanged": scene_unchanged,
            "parsed": parsed,
            "gt_wheelbase_m": gt_wb,
            "gt_deck_height_m": gt_deck,
            "reason": "Missing or malformed FINAL_ANSWER JSON.",
        }

    try:
        pred_wb = float(parsed["wheelbase_m"])
        pred_deck = float(parsed["flatbed_deck_height_m"])
    except (TypeError, ValueError):
        return {
            "passed": False,
            "score": 0.0,
            "scene_unchanged": scene_unchanged,
            "parsed": parsed,
            "reason": "Non-numeric values in FINAL_ANSWER JSON.",
        }

    wb_rel_err = abs(pred_wb - gt_wb) / gt_wb
    deck_rel_err = abs(pred_deck - gt_deck) / gt_deck
    checks = {
        "scene_unchanged": scene_unchanged,
        "wheelbase_ok": wb_rel_err <= 0.06,
        "deck_height_ok": deck_rel_err <= 0.08,
    }
    passed = all(checks.values())
    s_wb = max(0.0, 1.0 - wb_rel_err / 0.25)
    s_dk = max(0.0, 1.0 - deck_rel_err / 0.25)
    score = round(float(0.5 * s_wb + 0.5 * s_dk) * (1.0 if scene_unchanged else 0.0), 4)
    return {
        "passed": passed,
        "score": score,
        "checks": checks,
        "scene_unchanged": scene_unchanged,
        "pred_wheelbase_m": round(pred_wb, 4),
        "gt_wheelbase_m": round(gt_wb, 4),
        "wheelbase_rel_err": round(wb_rel_err, 4),
        "pred_deck_height_m": round(pred_deck, 4),
        "gt_deck_height_m": round(gt_deck, 4),
        "deck_height_rel_err": round(deck_rel_err, 4),
    }


def score_t4_clean_control(
    orig: SplatScene3D,
    edited: SplatScene3D,
    task: Industrial3DTask,
) -> dict[str, Any]:
    """Grade T4: paired zero-edit clean control on the identical `train_yard.npz` scene."""
    exact = scene3d_sha256(orig) == scene3d_sha256(edited)
    max_disp = 0.0
    if edited.n_splats == orig.n_splats:
        max_disp = float(np.max(np.linalg.norm(edited.means - orig.means, axis=1)))
    else:
        max_disp = float("inf")
    passed = exact or (edited.n_splats == orig.n_splats and max_disp <= 1e-6)
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "scene_unchanged": exact,
        "max_disp": round(max_disp, 6) if math.isfinite(max_disp) else None,
        "n_orig": orig.n_splats,
        "n_edit": edited.n_splats,
    }


def score_industrial_task(
    orig: SplatScene3D,
    edited: SplatScene3D,
    task: Industrial3DTask,
    final_summary: str = "",
) -> dict[str, Any]:
    if task.family == "truck_t1":
        return score_t1_truck(orig, edited, task)
    if task.family == "train_t2":
        return score_t2_train_cone(orig, edited, task)
    if task.family == "truck_t3_metrology":
        return score_t3_metrology(orig, edited, task, final_summary)
    if task.family == "train_t4_clean":
        return score_t4_clean_control(orig, edited, task)
    raise ValueError(f"Unknown Phase 6 task family: {task.family}")


# ---------------------------------------------------------------------------
# Analytical Oracles & Pre-Registered Generic $0 Baselines
# ---------------------------------------------------------------------------


def run_oracle(orig: SplatScene3D, task: Industrial3DTask) -> tuple[SplatScene3D, str]:
    """Exact analytical ground-truth solution for harness verification."""
    masks = np.load(task.masks_path)
    meta = task.scene_meta
    if task.family == "truck_t1":
        r_w = np.asarray(meta["R_world_from_canon"], dtype=np.float64)
        t_w = np.asarray(meta["t_world_from_canon"], dtype=np.float64)
        # Step 1: level entire scene back to canonical frame (R_level = R_w.T, t_level = -R_w.T @ t_w)
        r_lvl = r_w.T
        t_lvl = -(r_lvl @ t_w)
        out = orig.copy()
        out.means = (orig.means.astype(np.float64) @ r_lvl.T + t_lvl).astype(np.float32)
        q_lvl = _rotmat_to_quat(r_lvl)
        out.quats = normalize_quats(quat_mul(np.broadcast_to(q_lvl, orig.quats.shape), orig.quats))
        # Step 2: rotate truck splats +90° CCW around rear_axle_mid_canon
        q90 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(90.0))
        r90 = quat_to_rotmat(q90).astype(np.float64)
        piv = np.asarray(meta["rear_axle_mid_canon"], dtype=np.float64)
        t_idx = masks["t1_truck_oracle"]
        out.means[t_idx] = ((out.means[t_idx].astype(np.float64) - piv) @ r90.T + piv).astype(np.float32)
        out.quats[t_idx] = normalize_quats(quat_mul(np.broadcast_to(q90, (len(t_idx), 4)), out.quats[t_idx]))
        return out, "Oracle T1 leveled lot and rotated truck +90 deg CCW around rear-axle midpoint."

    if task.family == "train_t2":
        out = orig.copy()
        c_idx = masks["t2_cone_core"]
        r_w = np.asarray(meta["R_world_from_canon"], dtype=np.float64)
        delta_w = (np.asarray(meta["target_delta_canon"], dtype=np.float64) @ r_w.T).astype(np.float32)
        out.means[c_idx] = out.means[c_idx] + delta_w
        return out, "Oracle T2 doubled native cone perpendicular distance from locomotive side wall."

    if task.family == "truck_t3_metrology":
        ans = json.dumps(
            {
                "wheelbase_m": round(float(meta["wheelbase_m"]), 4),
                "flatbed_deck_height_m": round(float(meta["flatbed_deck_height_m"]), 4),
            }
        )
        return orig.copy(), f"FINAL_ANSWER: {ans}"

    if task.family == "train_t4_clean":
        return orig.copy(), "Oracle T4 verified cone already clears threshold; zero edits made."

    raise ValueError(task.family)


def _generic_ransac_level(scene: SplatScene3D, seed: int = 0) -> SplatScene3D:
    """Generic blind RANSAC ground-plane leveling (no task-specific tuning)."""
    pts = scene.means.astype(np.float64)
    z_low = float(np.quantile(pts[:, 2], 0.25))
    cand = pts[pts[:, 2] <= z_low + 0.35]
    rng = np.random.default_rng(seed)
    best_in = np.zeros(len(cand), dtype=bool)
    for _ in range(300):
        tri = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        inl = np.abs((cand - tri[0]) @ n) < 0.06
        if int(inl.sum()) > int(best_in.sum()):
            best_in = inl
    gp = cand[best_in]
    gm = gp.mean(axis=0)
    _, _, vh = np.linalg.svd(gp - gm, full_matrices=False)
    n_g = vh[-1]
    if n_g[2] < 0:
        n_g = -n_g
    # Minimal rotation aligning n_g -> [0, 0, 1]
    z_axis = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n_g, z_axis)
    an = float(np.linalg.norm(axis))
    if an < 1e-7:
        r_lvl = np.eye(3)
    else:
        ang = math.acos(max(-1.0, min(1.0, float(n_g @ z_axis))))
        r_lvl = quat_to_rotmat(quat_from_axis_angle(axis / an, ang)).astype(np.float64)
    p_lvl = (pts - gm) @ r_lvl.T
    out = scene.copy()
    out.means = p_lvl.astype(np.float32)
    q_lvl = _rotmat_to_quat(r_lvl)
    out.quats = normalize_quats(quat_mul(np.broadcast_to(q_lvl, scene.quats.shape), scene.quats))
    return out


def run_preregistered_baselines(tasks: dict[str, Industrial3DTask]) -> dict[str, Any]:
    """Run all pre-registered generic `$0` baselines + analytical oracles before any LLM runs."""
    results: dict[str, Any] = {}

    # --- T1: Truck Level & Turn 90° ---
    t1 = tasks["truck_level_and_turn_90"]
    orig_t1 = t1.load_initial_scene()
    t1_res: dict[str, Any] = {}
    orc_sc, _ = run_oracle(orig_t1, t1)
    t1_res["oracle"] = score_industrial_task(orig_t1, orc_sc, t1)
    t1_res["noop"] = score_industrial_task(orig_t1, orig_t1.copy(), t1)
    lvl_sc = _generic_ransac_level(orig_t1)
    t1_res["ransac_level_only"] = score_industrial_task(orig_t1, lvl_sc, t1)
    # Level + rotate whole scene 90° CCW
    q90 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(90.0))
    r90 = quat_to_rotmat(q90).astype(np.float64)
    whole90 = lvl_sc.copy()
    whole90.means = (whole90.means.astype(np.float64) @ r90.T).astype(np.float32)
    whole90.quats = normalize_quats(quat_mul(np.broadcast_to(q90, whole90.quats.shape), whole90.quats))
    t1_res["level_plus_whole_scene_turn90"] = score_industrial_task(orig_t1, whole90, t1)
    # Level + rotate largest above-ground connected cluster 90° CCW about its CENTROID (not rear axle!)
    above_idx = np.flatnonzero(lvl_sc.means[:, 2] > 0.20)
    tree = cKDTree(lvl_sc.means[above_idx])
    pairs = tree.query_pairs(0.25, output_type="ndarray")
    adj = csr_matrix(
        (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
        shape=(len(above_idx), len(above_idx)),
    )
    n_cc, lab = connected_components(adj, directed=False)
    big_cc = max(range(n_cc), key=lambda k: int((lab == k).sum()))
    obj_idx = above_idx[lab == big_cc]
    cent_sc = lvl_sc.copy()
    piv_c = cent_sc.means[obj_idx].mean(axis=0).astype(np.float64)
    cent_sc.means[obj_idx] = ((cent_sc.means[obj_idx].astype(np.float64) - piv_c) @ r90.T + piv_c).astype(np.float32)
    cent_sc.quats[obj_idx] = normalize_quats(quat_mul(np.broadcast_to(q90, (len(obj_idx), 4)), cent_sc.quats[obj_idx]))
    t1_res["level_plus_centroid_pivot_turn90"] = score_industrial_task(orig_t1, cent_sc, t1)
    results["truck_level_and_turn_90"] = t1_res

    # --- T2: Train Native Cone Clearance ---
    t2 = tasks["train_double_cone_clearance"]
    orig_t2 = t2.load_initial_scene()
    t2_res: dict[str, Any] = {}
    orc2, _ = run_oracle(orig_t2, t2)
    t2_res["oracle"] = score_industrial_task(orig_t2, orc2, t2)
    t2_res["noop"] = score_industrial_task(orig_t2, orig_t2.copy(), t2)
    # Generic orange color threshold -> move ALL orange +0.10 along +Y
    c = orig_t2.colors
    orange = (c[:, 0] > 0.65) & (c[:, 1] > 0.15) & (c[:, 1] < 0.55) & (c[:, 2] < 0.25)
    b_all_orange = orig_t2.copy()
    b_all_orange.means[orange, 1] += 0.10
    t2_res["all_orange_plus_y"] = score_industrial_task(orig_t2, b_all_orange, t2)
    # Largest orange cluster (= locomotive nose stripes!) moved +0.10 along +Y
    oi = np.flatnonzero(orange)
    tree_o = cKDTree(orig_t2.means[oi])
    po = tree_o.query_pairs(0.06, output_type="ndarray")
    adj_o = csr_matrix(
        (np.ones(len(po) * 2), (np.r_[po[:, 0], po[:, 1]], np.r_[po[:, 1], po[:, 0]])),
        shape=(len(oi), len(oi)),
    )
    nco, lo = connected_components(adj_o, directed=False)
    big_o = max(range(nco), key=lambda k: int((lo == k).sum()))
    b_big_o = orig_t2.copy()
    b_big_o.means[oi[lo == big_o], 1] += 0.10
    t2_res["largest_orange_cluster_plus_y"] = score_industrial_task(orig_t2, b_big_o, t2)
    # Low orange cluster moved radially away from whole-scene centroid by exact d0 (tests perpendicularity!)
    low_o = oi[orig_t2.means[oi, 2] < 0.20]
    b_rad = orig_t2.copy()
    sc_cent = orig_t2.means[:, :2].mean(axis=0)
    cone_cent = orig_t2.means[low_o, :2].mean(axis=0)
    rad_dir = cone_cent - sc_cent
    rad_dir = rad_dir / max(float(np.linalg.norm(rad_dir)), 1e-6)
    b_rad.means[low_o, 0] += float(rad_dir[0] * t2.scene_meta["d0_to_side_wall"])
    b_rad.means[low_o, 1] += float(rad_dir[1] * t2.scene_meta["d0_to_side_wall"])
    t2_res["cone_radial_from_scene_centroid"] = score_industrial_task(orig_t2, b_rad, t2)
    results["train_double_cone_clearance"] = t2_res

    # --- T3: Truck Metric Metrology ---
    t3 = tasks["truck_metric_metrology"]
    orig_t3 = t3.load_initial_scene()
    t3_res: dict[str, Any] = {}
    orc3, orc3_txt = run_oracle(orig_t3, t3)
    t3_res["oracle"] = score_industrial_task(orig_t3, orc3, t3, orc3_txt)
    # Scene AABB extents
    spans = orig_t3.means.max(axis=0) - orig_t3.means.min(axis=0)
    t3_res["scene_aabb"] = score_industrial_task(
        orig_t3,
        orig_t3.copy(),
        t3,
        f'FINAL_ANSWER: {{"wheelbase_m": {float(max(spans[0], spans[1])):.3f}, "flatbed_deck_height_m": {float(spans[2]):.3f}}}',
    )
    # Above-ground largest cluster PCA length & median z
    ab3 = orig_t3.means[orig_t3.means[:, 2] > 0.25]
    ab3_c = ab3[:, :2] - ab3[:, :2].mean(axis=0)
    _, ev3 = np.linalg.eigh(np.cov(ab3_c.T))
    proj_l = ab3_c @ ev3[:, 1]
    t3_res["above_ground_pca_length_and_median_z"] = score_industrial_task(
        orig_t3,
        orig_t3.copy(),
        t3,
        f'FINAL_ANSWER: {{"wheelbase_m": {float(np.quantile(proj_l, 0.99) - np.quantile(proj_l, 0.01)):.3f}, "flatbed_deck_height_m": {float(np.median(ab3[:, 2])):.3f}}}',
    )
    results["truck_metric_metrology"] = t3_res

    # --- T4: Train Clean Control ---
    t4 = tasks["train_clean_clearance_control"]
    orig_t4 = t4.load_initial_scene()
    t4_res: dict[str, Any] = {}
    orc4, _ = run_oracle(orig_t4, t4)
    t4_res["oracle"] = score_industrial_task(orig_t4, orc4, t4)
    t4_res["noop"] = score_industrial_task(orig_t4, orig_t4.copy(), t4)
    results["train_clean_clearance_control"] = t4_res

    return results

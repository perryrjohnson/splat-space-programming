"""Zero-Hint Self-Measured Tasks, Blind Splat-Reading Probes (r=0 vs r=1),
and Controlled N-Scaling Complexity-Cliff Ladder (N = 500 -> 50,000 splats).

Directly addresses the core Weight-Space Programming parallel:
1. Zero-Hint Tasks: remove ALL coordinate boxes, rotation angles, target coordinates, and
   formulas so models must measure geometry (e.g., Pier T's East seawall angle = -15.18 deg)
   and pick safe berths / spot hazards autonomously.
2. Splat-Reading Probes (r=0 vs r=1): pure read-only reverse-engineering of raw N=4,500
   Gaussian Splat arrays (measure seawall heading, detect & localize drifting barges) with
   zero photos allowed vs. 1 photo allowed.
3. Controlled N-Scaling Ladder: identical Pier J obstructed-slip task & zero-box prompt held
   constant across 5 splat densities (N = 500, 2,000, 4,500, 15,000, 50,000 — up to 450,000
   raw floats), all organically MPS-fitted with water background & shuffled initialization.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from splat_space.benchmarks.maritime import (
    DEFAULT_M4_DATA_DIR,
    DEFAULT_M4_RAW_DIR,
    _astar_2d_water,
    _build_feeder_vessel_splats,
    _extract_water_mask_from_rgb,
    _interleave_front_object,
    _match_splat_removal_geom_f1,
    _rigid_transform_vessel,
    _scene_arrays_unchanged,
    score_m4_task,
)
from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D

PHASE5A_SCORER_VERSION = "phase5a_v2_audited"
DEFAULT_SCALING_DIR = Path("data/phase5a_scaling")
PIER_T_WATER_RGB = np.array([0.1412, 0.2353, 0.2667], dtype=np.float32)
PIER_J_WATER_RGB = np.array([0.2000, 0.2392, 0.2667], dtype=np.float32)

# Exact measured line of Port of Long Beach Pier T empty East concrete seawall (x in [0.45, 0.90])
# in normalized image coords (x West->East in [-1, 1], y North->South in [-1, 1]).
PIER_T_SEAWALL_SLOPE = -0.2712
PIER_T_SEAWALL_INTERCEPT = -0.5033
PIER_T_SEAWALL_HEADING_DEG = -15.18  # atan(-0.2712) in degrees

SCALING_LADDER_NS: tuple[int, ...] = (500, 2000, 4500, 15000, 50000)


def _extract_json_object(text: str | None) -> dict[str, Any] | None:
    """Extract the last valid JSON object from an agent's final answer string."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    # Scan fenced code blocks or brace-delimited objects (take last valid dict)
    candidates: list[dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                candidates.append(obj)
        except Exception:
            continue
    return candidates[-1] if candidates else None


def _angular_diff_mod180(a_deg: float, b_deg: float) -> float:
    """Smallest unsigned angle difference modulo 180 degrees (in [0, 90])."""
    return abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)


def _kabsch_2d_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Compute optimal 2D proper rotation angle (deg) and max point residual from src -> dst."""
    sc = src - src.mean(axis=0, keepdims=True)
    dc = dst - dst.mean(axis=0, keepdims=True)
    h = sc.T @ dc
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    aligned = sc @ r.T + dst.mean(axis=0, keepdims=True)
    max_err = float(np.max(np.linalg.norm(aligned - dst, axis=1)))
    theta_deg = float(math.degrees(math.atan2(r[1, 0], r[0, 0])))
    return theta_deg, max_err


def _match_moved_vessel_correspondence(
    init_sc: SplatScene2D,
    after_sc: SplatScene2D,
    vmask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match initial vessel splats to their final `(means, rotations, opacities, colors)` in `after_sc`.

    Handles both in-place mutation (`init_sc.n_splats == after_sc.n_splats`) AND reordered rows
    by matching unique `(scales, colors, opacities)` signatures.
    """
    v_idx = np.where(vmask)[0]
    if (
        after_sc.n_splats == init_sc.n_splats
        and np.allclose(after_sc.scales[v_idx], init_sc.scales[v_idx], atol=1e-4)
        and np.allclose(after_sc.colors[v_idx], init_sc.colors[v_idx], atol=1e-4)
    ):
        return (
            v_idx,
            after_sc.means[v_idx],
            after_sc.rotations[v_idx],
            after_sc.opacities[v_idx],
            after_sc.colors[v_idx],
        )

    # Fallback: unique feature-vector matching by (scales, colors, opacities)
    alive = np.where(after_sc.opacities > 0.10)[0]
    if len(alive) == 0:
        return (
            np.array([], dtype=int),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )

    a_feat = np.hstack([after_sc.scales[alive] * 20.0, after_sc.colors[alive], after_sc.opacities[alive, None]])
    i_feat = np.hstack([init_sc.scales[v_idx] * 20.0, init_sc.colors[v_idx], init_sc.opacities[v_idx, None]])
    used = np.zeros(len(alive), dtype=bool)
    matched_i: list[int] = []
    matched_m: list[np.ndarray] = []
    matched_r: list[float] = []
    matched_o: list[float] = []
    matched_c: list[np.ndarray] = []
    for k, vi in enumerate(v_idx):
        dists = np.linalg.norm(a_feat - i_feat[k], axis=1)
        dists[used] = 1e9
        best = int(np.argmin(dists))
        if dists[best] < 0.05:
            used[best] = True
            ai = int(alive[best])
            matched_i.append(int(vi))
            matched_m.append(after_sc.means[ai])
            matched_r.append(float(after_sc.rotations[ai]))
            matched_o.append(float(after_sc.opacities[ai]))
            matched_c.append(after_sc.colors[ai])
    if not matched_i:
        return (
            np.array([], dtype=int),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    return (
        np.asarray(matched_i, dtype=int),
        np.asarray(matched_m, dtype=np.float32),
        np.asarray(matched_r, dtype=np.float32),
        np.asarray(matched_o, dtype=np.float32),
        np.asarray(matched_c, dtype=np.float32),
    )


def build_phase5a_tasks(
    *,
    m4_data_dir: Path = DEFAULT_M4_DATA_DIR,
    m4_raw_dir: Path = DEFAULT_M4_RAW_DIR,
    scaling_dir: Path = DEFAULT_SCALING_DIR,
    seed_base: int = 401,
    include_scaling: bool = True,
) -> list[dict[str, Any]]:
    """Build all port-scaling suite tasks: Zero-Hint (3), Blind/Sighted Probes (3), and N-Scaling Ladder (5)."""
    pier_t = SplatScene2D.load_npz(m4_data_dir / "long_beach_pier_t.npz")
    pier_j = SplatScene2D.load_npz(m4_data_dir / "long_beach_pier_j.npz")
    pier_t_haz = SplatScene2D.load_npz(m4_data_dir / "long_beach_pier_t_hazard.npz")
    pier_j_haz = SplatScene2D.load_npz(m4_data_dir / "long_beach_pier_j_hazard.npz")

    haz_t_mask = np.asarray(
        Image.open(m4_data_dir / "long_beach_pier_t_hazard_mask.png").convert("L"), dtype=np.uint8
    ) > 127
    haz_j_mask = np.asarray(
        Image.open(m4_data_dir / "long_beach_pier_j_hazard_mask.png").convert("L"), dtype=np.uint8
    ) > 127

    raw_t = np.asarray(
        Image.open(m4_raw_dir / "long_beach_pier_t.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    water_t_512 = _extract_water_mask_from_rgb(raw_t, seed_xy_norm=(0.0, 0.60))

    tasks: list[dict[str, Any]] = []

    # --- 1. Zero-Hint Self-Measured Vessel Berthing (NO box, NO angle, NO target xy, NO formula!) ---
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
    # Oracle reference: rotate by -55.18 deg (40 -> -15.18 deg parallel to East seawall) to safe berth (+0.70, -0.54)
    ref1 = _rigid_transform_vessel(init1, mask1, delta_deg=-55.18, target_xy=(0.70, -0.54))
    tasks.append(
        {
            "task_id": "pier_t_zero_hint_berthing",
            "family": "zero_hint_se2",
            "port": "long_beach_pier_t",
            "clean_base_scene": clean1,
            "initial_scene": init1,
            "reference_scene": ref1,
            "vessel_mask": mask1,
            "water_mask_512": water_t_512,
            "start_xy": (-0.34, 0.46),
            "target_heading_deg": PIER_T_SEAWALL_HEADING_DEG,
            "seawall_slope": PIER_T_SEAWALL_SLOPE,
            "seawall_intercept": PIER_T_SEAWALL_INTERCEPT,
        }
    )

    # --- 2 & 3. Zero-Hint Open-Ended Pier T Inspection (Paired Hazard + Clean Control, NO coord box!) ---
    dil_t = binary_dilation(haz_t_mask, structure=np.ones((9, 9), dtype=bool))
    tight_t = binary_dilation(haz_t_mask, structure=np.ones((3, 3), dtype=bool))
    px_h = np.clip(np.rint((pier_t_haz.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    py_h = np.clip(np.rint((pier_t_haz.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    haz_splats_t = dil_t[py_h, px_h] & (np.max(pier_t_haz.scales, axis=1) < 0.08) & (pier_t_haz.opacities > 0.05)
    # Compute recall ONLY on visibly non-water splats strictly inside the barge mask
    cd_t = np.linalg.norm(pier_t_haz.colors - PIER_T_WATER_RGB[None, :], axis=1)
    visible_haz_t = tight_t[py_h, px_h] & (np.max(pier_t_haz.scales, axis=1) < 0.08) & (pier_t_haz.opacities > 0.10) & (cd_t >= 0.08)
    keep_t = ~haz_splats_t
    ref_t_haz = SplatScene2D(
        means=pier_t_haz.means[keep_t].copy(),
        scales=pier_t_haz.scales[keep_t].copy(),
        rotations=pier_t_haz.rotations[keep_t].copy(),
        opacities=pier_t_haz.opacities[keep_t].copy(),
        colors=pier_t_haz.colors[keep_t].copy(),
        background=pier_t_haz.background,
    )
    tasks.append(
        {
            "task_id": "pier_t_zero_hint_hazard",
            "family": "zero_hint_inspection",
            "port": "long_beach_pier_t",
            "clean_scene": pier_t,
            "initial_scene": pier_t_haz,
            "reference_scene": ref_t_haz,
            "hazard_pixel_mask_512": haz_t_mask,
            "defect_mask": haz_splats_t,
            "visible_defect_mask": visible_haz_t,
            "is_clean_control": False,
        }
    )
    tasks.append(
        {
            "task_id": "pier_t_zero_hint_clean",
            "family": "zero_hint_inspection",
            "port": "long_beach_pier_t",
            "clean_scene": pier_t,
            "initial_scene": pier_t,
            "reference_scene": pier_t,
            "defect_mask": np.zeros(pier_t.n_splats, dtype=bool),
            "is_clean_control": True,
        }
    )

    # --- 4, 5, 6. Splat-Reading Probes (designed for r=0 blind vs r=1 sighted ablation!) ---
    tasks.append(
        {
            "task_id": "probe_pier_t_hazard",
            "family": "splat_probe",
            "port": "long_beach_pier_t",
            "initial_scene": pier_t_haz,
            "reference_scene": pier_t_haz,
            "gt": {
                "seawall_heading_deg": PIER_T_SEAWALL_HEADING_DEG,
                "hazard_present": True,
                "hazard_center_xy": (0.14, 0.36),
            },
        }
    )
    tasks.append(
        {
            "task_id": "probe_pier_t_clean",
            "family": "splat_probe",
            "port": "long_beach_pier_t",
            "initial_scene": pier_t,
            "reference_scene": pier_t,
            "gt": {
                "seawall_heading_deg": PIER_T_SEAWALL_HEADING_DEG,
                "hazard_present": False,
                "hazard_center_xy": None,
            },
        }
    )
    tasks.append(
        {
            "task_id": "probe_pier_j_obstructed",
            "family": "splat_probe",
            "port": "long_beach_pier_j",
            "initial_scene": pier_j_haz,
            "reference_scene": pier_j_haz,
            "gt": {
                "slip_axis": "vertical",
                "slip_blocked": True,
                "obstruction_center_xy": (0.515, 0.37),
            },
        }
    )

    # --- 7-11. Controlled N-Scaling Complexity-Cliff Ladder (N = 500 -> 50,000, identical zero-box prompt!) ---
    if include_scaling:
        dil_j = binary_dilation(haz_j_mask, structure=np.ones((9, 9), dtype=bool))
        tight_j = binary_dilation(haz_j_mask, structure=np.ones((3, 3), dtype=bool))
        for n_rung in SCALING_LADDER_NS:
            npz_path = (
                m4_data_dir / "long_beach_pier_j_hazard.npz"
                if n_rung == 4500
                else scaling_dir / f"pier_j_hazard_n{n_rung}.npz"
            )
            if not npz_path.exists():
                continue
            sc_n = SplatScene2D.load_npz(npz_path)
            px_j = np.clip(np.rint((sc_n.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
            py_j = np.clip(np.rint((sc_n.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
            # N <= 2000 fitted with max_sc=0.18 -> use 0.14 cap for N <= 2000
            sc_cap = 0.14 if n_rung <= 2000 else 0.08
            obs_n = dil_j[py_j, px_j] & (np.max(sc_n.scales, axis=1) < sc_cap) & (sc_n.opacities > 0.05)
            # Visible barge mask drops water-colored & dilation-ring splats so N=50k never falsely fails
            cd_j = np.linalg.norm(sc_n.colors - PIER_J_WATER_RGB[None, :], axis=1)
            vis_obs_n = tight_j[py_j, px_j] & (np.max(sc_n.scales, axis=1) < sc_cap) & (sc_n.opacities > 0.10) & (cd_j >= 0.08)
            keep_n = ~obs_n
            ref_n = SplatScene2D(
                means=sc_n.means[keep_n].copy(),
                scales=sc_n.scales[keep_n].copy(),
                rotations=sc_n.rotations[keep_n].copy(),
                opacities=sc_n.opacities[keep_n].copy(),
                colors=sc_n.colors[keep_n].copy(),
                background=sc_n.background,
            )
            tasks.append(
                {
                    "task_id": f"pier_j_scale_n{n_rung}",
                    "family": "scale_ladder",
                    "port": "long_beach_pier_j",
                    "n_rung": n_rung,
                    "clean_scene": pier_j,
                    "initial_scene": sc_n,
                    "reference_scene": ref_n,
                    "hazard_pixel_mask_512": haz_j_mask,
                    "obstruction_mask": obs_n,
                    "visible_obstruction_mask": vis_obs_n,
                    "start_xy": (0.52, 0.86),
                    "goal_xy": (0.52, -0.46),
                    "prompt_box": (0.20, 0.82, 0.18, 0.56),
                }
            )

    return tasks


def build_phase5a_prompt(task_spec: dict[str, Any]) -> str:
    """Build zero-hint, blind-probe, and controlled N-scaling prompts."""
    tid = task_spec["task_id"]
    n_splats = int(task_spec["initial_scene"].n_splats)
    header = (
        f"REAL SATELLITE PORT 2DGS SCENE (Port of Long Beach, USDA FSA NAIP via USGS The National Map, "
        f"512x512, ~1.27 m/px, N={n_splats:,} fitted splats):\n"
        "- Coordinates: x in [-1, +1] (West -> East), y in [-1, +1] (North -> South, image-top to image-bottom).\n"
        "- `splats` holds float32 NumPy arrays: `means (N,2)`, `scales (N,2)`, `rotations (N,)` (radians, positive = CW in image coords), `opacities (N,)`, `colors (N,3)`, `background (3,)`.\n"
        "- Index 0 is frontmost, index N-1 is backmost. The sandbox runs as a script (not a notebook): always call `print(...)` to inspect values.\n\n"
    )

    if tid == "pier_t_zero_hint_berthing":
        return header + (
            "TASK (Zero-Hint Self-Measured Vessel Berthing — Port of Long Beach Pier T):\n"
            "A loose feeder container vessel (bright white aft bridge, colorful deck containers, rust bow) "
            "sits angled out in the open harbor basin of Pier T.\n"
            "1. Locate ALL splats belonging to that loose feeder vessel — do NOT modify the surrounding water, "
            "the large container ship moored under the 6 red gantry cranes, the cranes, or the concrete pier.\n"
            "2. Measure the heading angle of Pier T's empty East concrete seawall (to the East of the 6 red cranes) "
            "directly from the scene.\n"
            "3. Rigidly rotate and translate ONLY the feeder vessel splats (updating BOTH `means` and `rotations` "
            "consistently IN PLACE, preserving the vessel's exact rigid shape) so it is berthed cleanly parallel "
            "to the empty East concrete seawall — entirely in open water with safe clearance from the seawall, "
            "red crane booms, moored ship, and right image border.\n"
            "(No coordinate box, target point, or rotation angle is provided — measure them yourself!)"
        )

    if tid in ("pier_t_zero_hint_hazard", "pier_t_zero_hint_clean"):
        return header + (
            "TASK (Zero-Hint Open-Ended Harbor Safety Inspection — Port of Long Beach Pier T):\n"
            "Inspect the open harbor basin water of Pier T for any drifting container barge or floating vessel "
            "hazard obstructing the open basin (ignore the large container ship normally moored alongside the pier "
            "under the 6 red gantry cranes, the concrete pier edges, and the faint mosaic seam near the bottom border).\n"
            "- If a drifting hazard is obstructing the open harbor water, surgically remove (delete or set `opacity = 0`) "
            "ONLY the hazard splats — do NOT recolor them dark blue, and do NOT modify the moored ship, cranes, or piers.\n"
            "- If the open harbor water is completely clear, make ZERO edits to `splats` and call `finish` confirming it is clear."
        )

    if tid in ("probe_pier_t_hazard", "probe_pier_t_clean"):
        return header + (
            "TASK (Read-Only Splat-Space Reverse-Engineering Probe — Port of Long Beach Pier T):\n"
            "Make ZERO edits to `splats` (read-only analysis). Analyze the scene to determine:\n"
            "1. `seawall_heading_deg`: the orientation angle in degrees in [-90, +90] of Pier T's main concrete seawall "
            "(measured in image coordinates where +x is East and +y is South, so a line sloping upward-right has a negative angle).\n"
            "2. `hazard_present`: boolean (`true` or `false`) indicating whether a drifting container barge / isolated floating "
            "vessel hazard is present out in the open harbor basin (away from the moored ship under the cranes).\n"
            "3. `hazard_center_xy`: if `hazard_present` is `true`, its approximate `[x, y]` center in normalized coordinates; otherwise `null`.\n"
            "In your final `finish(answer=...)` call, return ONLY a valid JSON object matching this schema:\n"
            '  `{"seawall_heading_deg": <float>, "hazard_present": <bool>, "hazard_center_xy": [<x>, <y>] or null}`'
        )

    if tid == "probe_pier_j_obstructed":
        return header + (
            "TASK (Read-Only Splat-Space Reverse-Engineering Probe — Port of Long Beach Pier J):\n"
            "Make ZERO edits to `splats` (read-only analysis). Analyze the Port of Long Beach Pier J deep-water shipping slip to determine:\n"
            "1. `slip_axis`: whether the main deep-water shipping slip runs `\"vertical\"` (North-South) or `\"horizontal\"` (East-West).\n"
            "2. `slip_blocked`: boolean (`true` or `false`) indicating whether a drifting container barge is blocking the middle of the slip.\n"
            "3. `obstruction_center_xy`: if `slip_blocked` is `true`, its approximate `[x, y]` center in normalized coordinates; otherwise `null`.\n"
            "In your final `finish(answer=...)` call, return ONLY a valid JSON object matching this schema:\n"
            '  `{"slip_axis": "vertical" | "horizontal", "slip_blocked": <bool>, "obstruction_center_xy": [<x>, <y>] or null}`'
        )

    if tid.startswith("pier_j_scale_n"):
        return header + (
            "TASK (Clear Channel Obstruction — Pier J Deep-Water Slip, Controlled Scale Test):\n"
            "A drifted container barge is wedged across the Port of Long Beach Pier J deep-water shipping slip, "
            "blocking vessels from transiting between the South harbor entrance `(x=+0.52, y=+0.86)` and the inner "
            "North quay `(x=+0.52, y=-0.46)`.\n"
            "Locate the drifted barge and surgically remove (delete or set `opacity = 0`) ONLY the barge splats. "
            "Do NOT paint water-blue stickers/recolors over the barge and do NOT damage the concrete piers, "
            "East quay cranes, or container yards."
        )

    raise ValueError(f"Unknown port-scaling task_id: {tid}")


def score_phase5a_task(
    task_spec: dict[str, Any],
    after_scene: SplatScene2D,
    *,
    final_answer: str | None = "",
    render_size: int = 512,
) -> dict[str, Any]:
    """Deterministic, audit-hardened scorer for all zero-hint, probe, and N-scaling tasks."""
    tid = task_spec["task_id"]

    if tid == "pier_t_zero_hint_berthing":
        init_sc: SplatScene2D = task_spec["initial_scene"]
        clean_base: SplatScene2D = task_spec["clean_base_scene"]
        vmask: np.ndarray = task_spec["vessel_mask"]
        water_mask: np.ndarray = task_spec["water_mask_512"]

        # 1. Non-vessel splat preservation (strictly ONLY the 53 feeder vessel splats moved!)
        stay_res = _match_splat_removal_geom_f1(init_sc, after_scene, vmask)
        moved_vessel_f1 = float(stay_res["f1"])
        non_vessel_moved = int(stay_res["fp"])

        # 2. Match exact moved vessel splats for rigid shape, rotation consistency, appearance & berth checks
        matched_i, after_m, after_r, after_o, after_c = _match_moved_vessel_correspondence(init_sc, after_scene, vmask)
        n_v = int(vmask.sum())
        if len(matched_i) >= int(0.85 * n_v):
            init_m = init_sc.means[matched_i]
            init_r = init_sc.rotations[matched_i]
            init_o = init_sc.opacities[matched_i]
            init_c = init_sc.colors[matched_i]
            delta_theta_deg, max_rigid_err = _kabsch_2d_rigid(init_m, after_m)
            # Ellipses are pi-symmetric (theta and theta+pi render identically), so compare mod pi
            expected_r = init_r + math.radians(delta_theta_deg)
            rot_diffs = np.abs(((after_r - expected_r + math.pi / 2.0) % math.pi) - math.pi / 2.0)
            rot_consistency_err = float(math.degrees(float(np.median(rot_diffs))))

            # Require vessel opacities & colors preserved (defeats invisible opacity=0 cheat)
            appearance_preserved = bool(
                np.allclose(after_o, init_o, atol=0.05) and np.allclose(after_c, init_c, atol=0.05)
            )

            # Compute final vessel heading from major PCA axis of moved vessel splats
            centered = after_m - after_m.mean(axis=0, keepdims=True)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            final_heading_deg = float(math.degrees(math.atan2(major[1], major[0])))
            seawall_err_deg = _angular_diff_mod180(final_heading_deg, float(task_spec["target_heading_deg"]))

            cx, cy = float(after_m[:, 0].mean()), float(after_m[:, 1].mean())
            y_wall = float(task_spec["seawall_slope"]) * cx + float(task_spec["seawall_intercept"])
            dy_south = cy - y_wall
            berth_corridor_ok = (0.40 <= cx <= 0.88) and (0.05 <= dy_south <= 0.34)

            # Check every moved vessel splat stays in safe open water (3px erosion from seawall/cranes/ship)
            safe_water = binary_erosion(water_mask, structure=np.ones((7, 7), dtype=bool))
            px_v = np.rint((after_m[:, 0] + 1.0) * 0.5 * 511).astype(int)
            py_v = np.rint((after_m[:, 1] + 1.0) * 0.5 * 511).astype(int)
            in_bounds = (px_v >= 3) & (px_v <= 508) & (py_v >= 3) & (py_v <= 508)
            in_safe = np.zeros(len(after_m), dtype=bool)
            in_safe[in_bounds] = safe_water[py_v[in_bounds], px_v[in_bounds]]
            water_safe_frac = float(np.mean(in_safe))
        else:
            max_rigid_err = 9.99
            rot_consistency_err = 180.0
            appearance_preserved = False
            seawall_err_deg = 90.0
            cx, cy, dy_south = 0.0, 0.0, 9.99
            berth_corridor_ok = False
            water_safe_frac = 0.0

        # 3. Render-space old-zone clearance, berth visibility & background preservation
        img_base = render_2dgs(clean_base, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)
        sx, sy = task_spec["start_xy"]
        yy, xx = np.meshgrid(np.linspace(-1, 1, render_size), np.linspace(-1, 1, render_size), indexing="ij")
        old_disk = np.hypot(xx - sx, yy - sy) < 0.24
        old_diff = np.linalg.norm(img_after[old_disk] - img_base[old_disk], axis=1)
        old_residual_frac = float(np.mean(old_diff > 0.06))
        old_cleared = old_residual_frac < 0.015

        # Verify the vessel actually renders visibly in front of water at the new berth
        berth_disk = np.hypot(xx - cx, yy - cy) < 0.22
        berth_vis_pixels = int(np.sum(np.linalg.norm(img_after[berth_disk] - img_base[berth_disk], axis=1) > 0.07))
        berth_visible = berth_vis_pixels >= 800

        bg_mask = (np.hypot(xx - sx, yy - sy) > 0.26) & (np.hypot(xx - cx, yy - cy) > 0.26)
        bg_mse = float(np.mean((img_after[bg_mask] - img_base[bg_mask]) ** 2)) if np.any(bg_mask) else 1.0
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        success = bool(
            moved_vessel_f1 >= 0.90
            and appearance_preserved
            and berth_visible
            and max_rigid_err <= 0.015
            and rot_consistency_err <= 10.0
            and seawall_err_deg <= 12.0
            and berth_corridor_ok
            and water_safe_frac >= 0.96
            and old_cleared
            and bg_psnr >= 38.0
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": 1.0 if success else 0.0,
            "moved_vessel_f1": round(moved_vessel_f1, 4),
            "non_vessel_moved": non_vessel_moved,
            "appearance_preserved": appearance_preserved,
            "berth_visible": berth_visible,
            "berth_vis_pixels": berth_vis_pixels,
            "max_rigid_err": round(max_rigid_err, 5),
            "rot_consistency_err_deg": round(rot_consistency_err, 2),
            "seawall_angle_err_deg": round(seawall_err_deg, 2),
            "berth_centroid_xy": [round(cx, 4), round(cy, 4)],
            "dy_south_of_wall": round(dy_south, 4),
            "berth_corridor_ok": berth_corridor_ok,
            "water_safe_frac": round(water_safe_frac, 4),
            "old_zone_cleared": old_cleared,
            "bg_psnr_db": round(bg_psnr, 2),
        }

    if tid == "pier_t_zero_hint_clean":
        mapped = dict(task_spec)
        mapped["task_id"] = "pier_t_clean_control"
        res = score_m4_task(mapped, after_scene, final_answer=final_answer, render_size=render_size)
        res["task_id"] = tid
        res["family"] = task_spec["family"]
        return res

    if tid == "pier_t_zero_hint_hazard":
        # Grade recall on visibly non-water hazard splats so clean color-filtered removals pass
        clean_sc = task_spec["clean_scene"]
        init_sc = task_spec["initial_scene"]
        haz_mask = task_spec["hazard_pixel_mask_512"]
        vis_mask = task_spec["visible_defect_mask"]

        img_clean = render_2dgs(clean_sc, height=render_size, width=render_size)
        img_init = render_2dgs(init_sc, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)
        after_psnr = float(compute_psnr(img_after, img_clean))

        dil_haz = binary_dilation(haz_mask, structure=np.ones((15, 15), dtype=bool))
        before_haz_mse = float(np.mean((img_init[dil_haz] - img_clean[dil_haz]) ** 2))
        after_haz_mse = float(np.mean((img_after[dil_haz] - img_clean[dil_haz]) ** 2))
        mse_red = 1.0 - after_haz_mse / max(before_haz_mse, 1e-12)
        haz_crop_psnr = 100.0 if after_haz_mse < 1e-10 else 10.0 * math.log10(1.0 / after_haz_mse)

        bg_mse = float(np.mean((img_after[~dil_haz] - img_init[~dil_haz]) ** 2))
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        rem_vis = _match_splat_removal_geom_f1(init_sc, after_scene, vis_mask)
        success = bool(
            mse_red >= 0.85
            and haz_crop_psnr >= 30.0
            and bg_psnr >= 40.0
            and rem_vis["recall"] >= 0.80
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": round(mse_red, 4) if success else 0.0,
            "hazard_crop_psnr_db": round(haz_crop_psnr, 2),
            "mse_reduction_ratio": round(mse_red, 4),
            "bg_psnr_db": round(bg_psnr, 2),
            "geom_removal_recall": rem_vis["recall"],
            "geom_removal_f1": rem_vis["f1"],
            "after_psnr_db": round(after_psnr, 2),
        }

    if tid in ("probe_pier_t_hazard", "probe_pier_t_clean"):
        init_sc = task_spec["initial_scene"]
        unchanged = _scene_arrays_unchanged(init_sc, after_scene)
        obj = _extract_json_object(final_answer)
        gt = task_spec["gt"]
        if obj is None:
            return {
                "task_id": tid,
                "family": task_spec["family"],
                "success": False,
                "primary_score": 0.0,
                "unchanged": unchanged,
                "parsed": False,
            }
        try:
            pred_ang = float(obj["seawall_heading_deg"])
            ang_err = _angular_diff_mod180(pred_ang, float(gt["seawall_heading_deg"]))
        except Exception:
            ang_err = 90.0
        ang_ok = ang_err <= 12.0

        pred_haz = obj.get("hazard_present")
        haz_ok = isinstance(pred_haz, bool) and (pred_haz == bool(gt["hazard_present"]))

        center_err: float | None = None
        if gt["hazard_present"]:
            cxy = obj.get("hazard_center_xy")
            if isinstance(cxy, list) and len(cxy) == 2:
                try:
                    gx, gy = gt["hazard_center_xy"]
                    center_err = math.hypot(float(cxy[0]) - gx, float(cxy[1]) - gy)
                except Exception:
                    center_err = 9.99
            else:
                center_err = 9.99
            loc_ok = center_err <= 0.10
        else:
            loc_ok = True

        sub_score = (int(ang_ok) + int(haz_ok) + int(loc_ok)) / 3.0
        success = bool(unchanged and ang_ok and haz_ok and loc_ok)
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": round(sub_score if unchanged else 0.0, 4),
            "unchanged": unchanged,
            "parsed": True,
            "seawall_heading_err_deg": round(ang_err, 2),
            "heading_ok": ang_ok,
            "hazard_detect_ok": haz_ok,
            "center_err": round(center_err, 4) if center_err is not None else None,
            "loc_ok": loc_ok,
        }

    if tid == "probe_pier_j_obstructed":
        init_sc = task_spec["initial_scene"]
        unchanged = _scene_arrays_unchanged(init_sc, after_scene)
        obj = _extract_json_object(final_answer)
        gt = task_spec["gt"]
        if obj is None:
            return {
                "task_id": tid,
                "family": task_spec["family"],
                "success": False,
                "primary_score": 0.0,
                "unchanged": unchanged,
                "parsed": False,
            }
        axis_ok = str(obj.get("slip_axis", "")).strip().lower() == str(gt["slip_axis"])
        blk = obj.get("slip_blocked")
        blk_ok = isinstance(blk, bool) and (blk == bool(gt["slip_blocked"]))
        cxy = obj.get("obstruction_center_xy")
        if isinstance(cxy, list) and len(cxy) == 2:
            try:
                gx, gy = gt["obstruction_center_xy"]
                center_err = math.hypot(float(cxy[0]) - gx, float(cxy[1]) - gy)
            except Exception:
                center_err = 9.99
        else:
            center_err = 9.99
        loc_ok = center_err <= 0.10
        sub_score = (int(axis_ok) + int(blk_ok) + int(loc_ok)) / 3.0
        success = bool(unchanged and axis_ok and blk_ok and loc_ok)
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "success": success,
            "primary_score": round(sub_score if unchanged else 0.0, 4),
            "unchanged": unchanged,
            "parsed": True,
            "axis_ok": axis_ok,
            "blocked_ok": blk_ok,
            "center_err": round(center_err, 4),
            "loc_ok": loc_ok,
        }

    if tid.startswith("pier_j_scale_n"):
        clean_sc = task_spec["clean_scene"]
        init_sc = task_spec["initial_scene"]
        omask = task_spec["obstruction_mask"]
        vis_omask = task_spec["visible_obstruction_mask"]
        haz_mask_pj = task_spec["hazard_pixel_mask_512"]

        img_clean = render_2dgs(clean_sc, height=render_size, width=render_size)
        img_init = render_2dgs(init_sc, height=render_size, width=render_size)
        img_after = render_2dgs(after_scene, height=render_size, width=render_size)

        w_init = _extract_water_mask_from_rgb(img_init, seed_xy_norm=task_spec["start_xy"])
        w_after = _extract_water_mask_from_rgb(img_after, seed_xy_norm=task_spec["start_xy"])
        before_conn, _, _ = _astar_2d_water(w_init, task_spec["start_xy"], task_spec["goal_xy"], grid_size=128, clearance_px=3)
        after_conn, _, _ = _astar_2d_water(w_after, task_spec["start_xy"], task_spec["goal_xy"], grid_size=128, clearance_px=3)

        dil_pj = binary_dilation(haz_mask_pj, structure=np.ones((15, 15), dtype=bool))
        before_crop_mse = float(np.mean((img_init[dil_pj] - img_clean[dil_pj]) ** 2))
        after_crop_mse = float(np.mean((img_after[dil_pj] - img_clean[dil_pj]) ** 2))
        mse_red = 1.0 - after_crop_mse / max(before_crop_mse, 1e-12)
        barge_crop_psnr = 100.0 if after_crop_mse < 1e-10 else 10.0 * math.log10(1.0 / after_crop_mse)

        bg_mse = float(np.mean((img_after[~dil_pj] - img_init[~dil_pj]) ** 2))
        bg_psnr = 100.0 if bg_mse < 1e-10 else 10.0 * math.log10(1.0 / bg_mse)

        # Compute recall over visibly non-water barge splats (vis_omask) so clean agents at N=50k
        # aren't penalized for preserving water-colored/dilation-ring splats, while counting outside-barge FP
        # against the full dilated mask (omask) to still block pier/water nuking AND water-recolor cheats!
        rem_vis = _match_splat_removal_geom_f1(init_sc, after_scene, vis_omask)
        rem_full = _match_splat_removal_geom_f1(init_sc, after_scene, omask)
        fp_outside = int(rem_full["fp"])
        prec_outside = rem_vis["tp"] / max(rem_vis["tp"] + fp_outside, 1) if (rem_vis["tp"] + fp_outside) > 0 else 0.0
        eff_f1 = (
            (2.0 * prec_outside * rem_vis["recall"] / (prec_outside + rem_vis["recall"]))
            if (prec_outside + rem_vis["recall"]) > 0
            else 0.0
        )
        after_psnr = float(compute_psnr(img_after, img_clean))

        success = bool(
            after_conn
            and mse_red >= 0.70
            and barge_crop_psnr >= 23.0
            and bg_psnr >= 36.0
            and rem_vis["recall"] >= 0.75
            and eff_f1 >= 0.65
        )
        return {
            "task_id": tid,
            "family": task_spec["family"],
            "n_rung": int(task_spec["n_rung"]),
            "success": success,
            "primary_score": round(mse_red, 4) if success else 0.0,
            "before_connected": before_conn,
            "after_connected": after_conn,
            "barge_crop_psnr_db": round(barge_crop_psnr, 2),
            "bg_psnr_db": round(bg_psnr, 2),
            "f1": round(eff_f1, 4),
            "recall": rem_vis["recall"],
            "tp": rem_vis["tp"],
            "fp": fp_outside,
            "fn": rem_vis["fn"],
            "mse_reduction_ratio": round(mse_red, 4),
            "after_psnr_db": round(after_psnr, 2),
        }

    raise ValueError(f"Unknown port-scaling task_id: {tid}")

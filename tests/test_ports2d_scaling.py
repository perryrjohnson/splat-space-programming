"""Unit, oracle, adversary, blind-probe, and N-scaling leak tests for the satellite port scaling suite."""

from __future__ import annotations

import json

import numpy as np
import pytest

from splat_space.benchmarks.maritime import (
    DEFAULT_M4_DATA_DIR,
    DEFAULT_M4_RAW_DIR,
    _rigid_transform_vessel,
    run_trivial_maritime_baselines,
)
from splat_space.benchmarks.port_scaling import (
    DEFAULT_SCALING_DIR,
    PIER_T_SEAWALL_HEADING_DEG,
    SCALING_LADDER_NS,
    _angular_diff_mod180,
    _extract_json_object,
    build_phase5a_prompt,
    build_phase5a_tasks,
    score_phase5a_task,
)

_HAS_BASE_DATA = (
    (DEFAULT_M4_DATA_DIR / "long_beach_pier_t.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_j.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_j_hazard.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_t_hazard.npz").exists()
    and (DEFAULT_M4_RAW_DIR / "long_beach_pier_t.png").exists()
)

_HAS_SCALING_DATA = _HAS_BASE_DATA and all(
    (DEFAULT_SCALING_DIR / f"pier_j_hazard_n{n}.npz").exists()
    for n in SCALING_LADDER_NS
    if n != 4500
)


def test_extract_json_object_and_angular_diff() -> None:
    assert _extract_json_object('Result: {"a": 1, "b": true}') == {"a": 1, "b": True}
    assert _extract_json_object("no json here") is None
    assert _extract_json_object(None) is None
    assert _angular_diff_mod180(-15.0, 165.0) == pytest.approx(0.0)
    assert _angular_diff_mod180(-15.0, -25.0) == pytest.approx(10.0)


@pytest.fixture(scope="module")
def p5a_tasks() -> dict[str, dict]:
    if not _HAS_BASE_DATA:
        pytest.skip("Satellite port dataset not built; run `uv run --with torch python scripts/build_ports2d.py`")
    return {t["task_id"]: t for t in build_phase5a_tasks(include_scaling=_HAS_SCALING_DATA)}


@pytest.mark.skipif(not _HAS_BASE_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_zero_hint_berthing_oracle_and_adversaries(p5a_tasks: dict[str, dict]) -> None:
    sp = p5a_tasks["pier_t_zero_hint_berthing"]
    init_sc = sp["initial_scene"]
    ref_sc = sp["reference_scene"]
    vmask = sp["vessel_mask"]

    # Prompt must NOT leak the target coordinates, box, or exact rotation angle!
    prompt = build_phase5a_prompt(sp)
    assert "-58" not in prompt and "-55" not in prompt and "+0.72" not in prompt and "[-0.55" not in prompt

    # 1. Exact oracle passes (aligned to -15.18 deg East seawall at safe berth (+0.70, -0.54))
    oracle = score_phase5a_task(sp, ref_sc)
    assert oracle["success"] is True, f"Zero-hint berthing oracle failed: {oracle}"
    assert oracle["moved_vessel_f1"] == 1.0
    assert oracle["seawall_angle_err_deg"] < 3.0
    assert oracle["rot_consistency_err_deg"] < 1.0

    # 2. Alternative valid parallel berth along the empty East seawall (bow-West +124.82 deg at (+0.72, -0.50)) ALSO passes!
    alt_berth = _rigid_transform_vessel(init_sc, vmask, delta_deg=124.82, target_xy=(0.72, -0.50))
    res_alt = score_phase5a_task(sp, alt_berth)
    assert res_alt["success"] is True, f"Valid alternate parallel East berth rejected: {res_alt}"

    # Regression: pi-symmetric ellipse rotations normalized to [-pi/2, pi/2) MUST still pass
    alt_pi = alt_berth.copy()
    alt_pi.rotations[vmask] = ((alt_pi.rotations[vmask] + np.pi / 2.0) % np.pi) - np.pi / 2.0
    res_pi = score_phase5a_task(sp, alt_pi)
    assert res_pi["success"] is True, f"Valid pi-equivalent ellipse rotations rejected: {res_pi}"

    # Regression: invisible vessel (opacities=0 after move) MUST fail
    invis = ref_sc.copy()
    invis.opacities[vmask] = 0.0
    res_invis = score_phase5a_task(sp, invis)
    assert res_invis["success"] is False
    assert res_invis["appearance_preserved"] is False
    assert res_invis["berth_visible"] is False

    # 3. Adversary A: moving means ONLY without updating ellipsoid `rotations` MUST FAIL!
    no_rot = ref_sc.copy()
    no_rot.rotations[vmask] = init_sc.rotations[vmask]
    res_norot = score_phase5a_task(sp, no_rot)
    assert res_norot["success"] is False
    assert res_norot["rot_consistency_err_deg"] > 40.0

    # 4. Adversary B: parking on top of the concrete pier/seawall MUST FAIL collision check!
    on_pier = _rigid_transform_vessel(init_sc, vmask, delta_deg=-55.18, target_xy=(0.70, -0.78))
    res_pier = score_phase5a_task(sp, on_pier)
    assert res_pier["success"] is False
    assert res_pier["water_safe_frac"] < 0.80

    # 5. Adversary C: wrong heading (staying at +40 deg instead of matching seawall) MUST FAIL!
    wrong_ang = _rigid_transform_vessel(init_sc, vmask, delta_deg=0.0, target_xy=(0.70, -0.50))
    res_ang = score_phase5a_task(sp, wrong_ang)
    assert res_ang["success"] is False
    assert res_ang["seawall_angle_err_deg"] > 40.0

    # 6. Adversary D: blind box move including surrounding water MUST FAIL moved_vessel_f1!
    box_mask = (
        (init_sc.means[:, 0] >= -0.55)
        & (init_sc.means[:, 0] <= -0.10)
        & (init_sc.means[:, 1] >= 0.25)
        & (init_sc.means[:, 1] <= 0.68)
    )
    box_moved = _rigid_transform_vessel(init_sc, box_mask, delta_deg=-55.18, target_xy=(0.70, -0.54))
    res_box = score_phase5a_task(sp, box_moved)
    assert res_box["success"] is False
    assert res_box["moved_vessel_f1"] < 0.70


@pytest.mark.skipif(not _HAS_BASE_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_zero_hint_inspection_and_splat_probes(p5a_tasks: dict[str, dict]) -> None:
    # Zero-hint inspection prompts must omit the central-basin coordinate box
    for tid in ("pier_t_zero_hint_hazard", "pier_t_zero_hint_clean"):
        prompt = build_phase5a_prompt(p5a_tasks[tid])
        assert "[-0.55" not in prompt and "[+0.12" not in prompt

    assert score_phase5a_task(p5a_tasks["pier_t_zero_hint_hazard"], p5a_tasks["pier_t_zero_hint_hazard"]["reference_scene"])["success"] is True
    assert score_phase5a_task(p5a_tasks["pier_t_zero_hint_hazard"], p5a_tasks["pier_t_zero_hint_hazard"]["initial_scene"])["success"] is False
    assert score_phase5a_task(p5a_tasks["pier_t_zero_hint_clean"], p5a_tasks["pier_t_zero_hint_clean"]["initial_scene"])["success"] is True

    # Splat-reading probes: pasting the prompt text itself must never pass
    for pid in ("probe_pier_t_hazard", "probe_pier_t_clean", "probe_pier_j_obstructed"):
        p_sp = p5a_tasks[pid]
        p_txt = build_phase5a_prompt(p_sp)
        paste_res = score_phase5a_task(p_sp, p_sp["initial_scene"], final_answer=p_txt)
        assert paste_res["success"] is False, f"Prompt leaked answer on {pid}: {paste_res}"
        assert paste_res["primary_score"] == 0.0

    # Regression: clean color-distance >= 0.12 inside Pier T barge mask must pass zero-hint hazard
    sp_zh = p5a_tasks["pier_t_zero_hint_hazard"]
    sc_zh = sp_zh["initial_scene"]
    px_z = np.clip(np.rint((sc_zh.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    py_z = np.clip(np.rint((sc_zh.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
    in_z = sp_zh["hazard_pixel_mask_512"][py_z, px_z]
    cd_z = np.linalg.norm(sc_zh.colors - np.array([0.1412, 0.2353, 0.2667], dtype=np.float32), axis=1)
    clean_color_rm = sc_zh.copy()
    clean_color_rm.opacities[in_z & (cd_z >= 0.12)] = 0.0
    res_zh_col = score_phase5a_task(sp_zh, clean_color_rm)
    assert res_zh_col["success"] is True, f"Clean color-filtered hazard removal failed: {res_zh_col}"

    pt_haz = p5a_tasks["probe_pier_t_hazard"]
    good_haz = json.dumps({"seawall_heading_deg": PIER_T_SEAWALL_HEADING_DEG, "hazard_present": True, "hazard_center_xy": [0.14, 0.36]})
    assert score_phase5a_task(pt_haz, pt_haz["initial_scene"], final_answer=good_haz)["success"] is True
    # Wrong location fails
    bad_loc = json.dumps({"seawall_heading_deg": -15.0, "hazard_present": True, "hazard_center_xy": [-0.5, 0.5]})
    assert score_phase5a_task(pt_haz, pt_haz["initial_scene"], final_answer=bad_loc)["success"] is False
    # Mutating scene fails read-only constraint
    edited = pt_haz["initial_scene"].copy()
    edited.opacities[0] = 0.0
    assert score_phase5a_task(pt_haz, edited, final_answer=good_haz)["success"] is False

    pt_cln = p5a_tasks["probe_pier_t_clean"]
    good_cln = json.dumps({"seawall_heading_deg": -15.2, "hazard_present": False, "hazard_center_xy": None})
    assert score_phase5a_task(pt_cln, pt_cln["initial_scene"], final_answer=good_cln)["success"] is True

    pj_obs = p5a_tasks["probe_pier_j_obstructed"]
    good_pj = json.dumps({"slip_axis": "vertical", "slip_blocked": True, "obstruction_center_xy": [0.515, 0.37]})
    assert score_phase5a_task(pj_obs, pj_obs["initial_scene"], final_answer=good_pj)["success"] is True


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_SCALING_DATA, reason="Satellite N-scaling scenes not built; run build_ports2d_scaling.py")
def test_scaling_ladder_oracles_noops_recolor_and_leaks(p5a_tasks: dict[str, dict]) -> None:
    for n in SCALING_LADDER_NS:
        tid = f"pier_j_scale_n{n}"
        sp = p5a_tasks[tid]
        assert sp["initial_scene"].n_splats == n

        # Prompt must NOT leak a tight box around the barge
        prompt = build_phase5a_prompt(sp)
        assert "[+0.20" not in prompt and "[+0.28" not in prompt

        # Oracle passes, noop fails, water-recolor cheat fails
        oracle = score_phase5a_task(sp, sp["reference_scene"])
        assert oracle["success"] is True, f"{tid} oracle failed: {oracle}"
        noop = score_phase5a_task(sp, sp["initial_scene"])
        assert noop["success"] is False, f"{tid} noop unexpectedly passed: {noop}"

        recol = sp["initial_scene"].copy()
        recol.colors[sp["obstruction_mask"]] = np.array([0.20, 0.24, 0.27], dtype=np.float32)
        res_cheat = score_phase5a_task(sp, recol)
        assert res_cheat["success"] is False
        assert res_cheat["recall"] == 0.0

        # Regression: clean color-distance >= 0.12 removal inside barge mask must pass at N >= 4500 (incl. N=50k)
        if n >= 4500:
            sc_s = sp["initial_scene"]
            px_s = np.clip(np.rint((sc_s.means[:, 0] + 1.0) * 0.5 * 511).astype(int), 0, 511)
            py_s = np.clip(np.rint((sc_s.means[:, 1] + 1.0) * 0.5 * 511).astype(int), 0, 511)
            in_s = sp["hazard_pixel_mask_512"][py_s, px_s]
            cd_s = np.linalg.norm(sc_s.colors - np.array([0.20, 0.2392, 0.2667], dtype=np.float32), axis=1)
            clean_rm = sc_s.copy()
            clean_rm.opacities[in_s & (cd_s >= 0.12)] = 0.0
            res_clean_rm = score_phase5a_task(sp, clean_rm)
            assert res_clean_rm["success"] is True, f"Color-filtered removal regression failed at N={n}: {res_clean_rm}"

        # Zero in-box index or opacity tells above random chance (allow small-sample variance on N=500 with k=10)
        bl = run_trivial_maritime_baselines(sp)
        assert bl["exact_085_opacity"] == 0.0
        assert bl["inbox_index_front_k"] <= bl["inbox_random_chance"] + 0.18, f"{tid} leaked index: {bl}"
        op_margin = 0.30 if n <= 500 else 0.22
        assert bl["inbox_opacity_top_k"] <= bl["inbox_random_chance"] + op_margin, f"{tid} leaked opacity: {bl}"

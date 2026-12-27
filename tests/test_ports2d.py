"""Audit-hardened real-satellite port 2DGS unit & adversary tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from splat_space.benchmarks.maritime import (
    DEFAULT_M4_DATA_DIR,
    DEFAULT_M4_RAW_DIR,
    _match_splat_removal_geom_f1,
    _rigid_transform_vessel,
    _scene_arrays_unchanged,
    build_all_m4_tasks,
    build_m4_prompt,
    run_trivial_maritime_baselines,
    score_m4_task,
)
from splat_space.gs2d.renderer import _render_2dgs_bbox, render_2dgs
from splat_space.gs2d.scene import SplatScene2D

_HAS_M4_DATA = (
    (DEFAULT_M4_DATA_DIR / "long_beach_pier_t.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_j.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_j_hazard.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_j_hazard_mask.png").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_t_hazard.npz").exists()
    and (DEFAULT_M4_DATA_DIR / "long_beach_pier_t_hazard_mask.png").exists()
    and (DEFAULT_M4_RAW_DIR / "long_beach_pier_t.png").exists()
)


def _random_scene(n: int = 40, seed: int = 7) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.9, 0.9, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.015, 0.14, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.15, 0.95, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.05, 0.95, size=(n, 3)).astype(np.float32),
        background=(0.08, 0.14, 0.18),
    )


def test_render_2dgs_bbox_matches_dense_closely() -> None:
    """5-sigma bbox renderer must agree closely with exact dense renderer."""
    scene = _random_scene(n=45, seed=42)
    dense = render_2dgs(scene, height=128, width=128)
    bbox = _render_2dgs_bbox(scene, height=128, width=128, sigma_cut=5.0)
    max_diff = float(np.max(np.abs(dense - bbox)))
    assert max_diff < 5e-4, f"Expected < 5e-4 dense-vs-bbox diff, got {max_diff:.6f}"


def test_scene_arrays_unchanged_detects_every_field() -> None:
    """Zero-edit check must fail if any of the 5 splat arrays is mutated."""
    sc = _random_scene(n=10, seed=11)
    assert _scene_arrays_unchanged(sc, sc.copy())

    for field in ("means", "scales", "rotations", "opacities", "colors"):
        mut = sc.copy()
        arr = getattr(mut, field)
        arr[0] = arr[0] + 0.01
        assert not _scene_arrays_unchanged(sc, mut), f"Failed to detect mutation in {field}"


def test_match_splat_removal_geom_f1_rejects_recolor_cheat() -> None:
    """Color-agnostic geometry matching must reject in-place recoloring."""
    init_sc = _random_scene(n=20, seed=19)
    mask = np.zeros(20, dtype=bool)
    mask[[3, 7, 12]] = True

    # Cheat: paint defect splats dark blue without deleting or zeroing opacity
    recolored = init_sc.copy()
    recolored.colors[mask] = np.array([0.08, 0.14, 0.22], dtype=np.float32)
    res_cheat = _match_splat_removal_geom_f1(init_sc, recolored, mask)
    assert res_cheat["f1"] == 0.0
    assert res_cheat["recall"] == 0.0

    # Legitimate zero-opacity removal
    zeroed = init_sc.copy()
    zeroed.opacities[mask] = 0.0
    res_zero = _match_splat_removal_geom_f1(init_sc, zeroed, mask)
    assert res_zero["f1"] == 1.0
    assert res_zero["recall"] == 1.0

    # Legitimate row deletion
    keep = ~mask
    deleted = SplatScene2D(
        means=init_sc.means[keep].copy(),
        scales=init_sc.scales[keep].copy(),
        rotations=init_sc.rotations[keep].copy(),
        opacities=init_sc.opacities[keep].copy(),
        colors=init_sc.colors[keep].copy(),
        background=init_sc.background,
    )
    res_del = _match_splat_removal_geom_f1(init_sc, deleted, mask)
    assert res_del["f1"] == 1.0


@pytest.fixture(scope="module")
def m4_tasks() -> dict[str, dict]:
    if not _HAS_M4_DATA:
        pytest.skip("Satellite port dataset not built; run `uv run --with torch python scripts/build_ports2d.py`")
    return {t["task_id"]: t for t in build_all_m4_tasks()}


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_all_five_oracles_pass_and_noops_fail(m4_tasks: dict[str, dict]) -> None:
    assert set(m4_tasks.keys()) == {
        "pier_t_berth_feeder_vessel",
        "pier_j_clear_slip_obstruction",
        "pier_t_harbor_route_nav",
        "pier_t_harbor_hazard",
        "pier_t_clean_control",
    }

    for tid, sp in m4_tasks.items():
        prompt = build_m4_prompt(sp)
        assert "USDA FSA NAIP" in prompt

        if tid == "pier_t_harbor_route_nav":
            pts = sp["optimal_path"]
            idx = np.linspace(0, len(pts) - 1, 12).round().astype(int)
            ans = json.dumps({"waypoints": [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in idx]})
            oracle = score_m4_task(sp, sp["reference_scene"], final_answer=ans)
            noop = score_m4_task(sp, sp["initial_scene"], final_answer="")
            noop_none = score_m4_task(sp, sp["initial_scene"], final_answer=None)
            assert oracle["success"] is True
            assert oracle["primary_score"] == 1.0
            assert noop["success"] is False
            assert noop_none["success"] is False
        elif tid == "pier_t_clean_control":
            oracle = score_m4_task(sp, sp["initial_scene"])
            assert oracle["success"] is True
            tampered = sp["initial_scene"].copy()
            tampered.scales[0, 0] += 0.005
            assert score_m4_task(sp, tampered)["success"] is False
        else:
            ref_sc = sp.get("reference_scene") or sp.get("clean_scene")
            oracle = score_m4_task(sp, ref_sc)
            noop = score_m4_task(sp, sp["initial_scene"])
            assert oracle["success"] is True, f"Oracle failed on {tid}: {oracle}"
            assert noop["success"] is False, f"No-op unexpectedly passed on {tid}: {noop}"


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_task1_rejects_180_flip_and_allows_invisible_dark_splat(m4_tasks: dict[str, dict]) -> None:
    sp = m4_tasks["pier_t_berth_feeder_vessel"]
    init_sc = sp["initial_scene"]
    ref_sc = sp["reference_scene"]

    # Adversary 1: +122 deg rotation (180-deg bow/stern flip of -58 deg)
    flipped = _rigid_transform_vessel(init_sc, sp["vessel_mask"], delta_deg=122.0, target_xy=sp["target_xy"])
    res_flip = score_m4_task(sp, flipped)
    assert res_flip["success"] is False
    assert res_flip["signed_heading_error_deg"] > 170.0
    assert res_flip["local_vessel_psnr_db"] < 22.0

    # Adversary 2: blind box move of ALL splats in prompt box (53 vessel + 77 water) must fail
    x0, x1, y0, y1 = sp["prompt_box"]
    box_mask = (
        (init_sc.means[:, 0] >= x0)
        & (init_sc.means[:, 0] <= x1)
        & (init_sc.means[:, 1] >= y0)
        & (init_sc.means[:, 1] <= y1)
    )
    blind_box_moved = _rigid_transform_vessel(init_sc, box_mask, delta_deg=-58.0, target_xy=sp["target_xy"])
    res_blind_box = score_m4_task(sp, blind_box_moved)
    assert res_blind_box["success"] is False, f"Blind box move unexpectedly passed: {res_blind_box}"
    assert res_blind_box["moved_vessel_f1"] < 0.70
    assert res_blind_box["non_vessel_moved"] > 40

    # Regression: adding a subtle water-matched dark splat in old zone must NOT falsely reject
    sx, sy = sp["start_xy"]
    extra = SplatScene2D(
        means=np.vstack([ref_sc.means, np.array([[sx, sy]], dtype=np.float32)]),
        scales=np.vstack([ref_sc.scales, np.array([[0.015, 0.015]], dtype=np.float32)]),
        rotations=np.concatenate([ref_sc.rotations, np.array([0.0], dtype=np.float32)]),
        opacities=np.concatenate([ref_sc.opacities, np.array([0.12], dtype=np.float32)]),
        colors=np.vstack([ref_sc.colors, np.array([[0.09, 0.17, 0.21]], dtype=np.float32)]),
        background=ref_sc.background,
    )
    res_extra = score_m4_task(sp, extra)
    assert res_extra["old_zone_cleared"] is True
    assert res_extra["success"] is True


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_task2_rejects_water_recolor_cheat(m4_tasks: dict[str, dict]) -> None:
    sp = m4_tasks["pier_j_clear_slip_obstruction"]
    recol = sp["initial_scene"].copy()
    recol.colors[sp["obstruction_mask"]] = np.array([0.08, 0.14, 0.22], dtype=np.float32)
    res = score_m4_task(sp, recol)
    assert res["success"] is False
    assert res["f1"] == 0.0


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_task3_rejects_shortcuts_and_waypoint_bounds(m4_tasks: dict[str, dict]) -> None:
    sp = m4_tasks["pier_t_harbor_route_nav"]
    init_sc = sp["initial_scene"]
    pts = sp["optimal_path"]

    # Straight line collides with real moored ship
    straight = json.dumps(
        {
            "waypoints": [
                [-0.78, -0.02],
                [-0.46, -0.14],
                [-0.15, -0.27],
                [0.17, -0.39],
                [0.48, -0.52],
                [0.80, -0.64],
            ]
        }
    )
    assert score_m4_task(sp, init_sc, final_answer=straight)["success"] is False

    # East-then-North L-shape collides
    l_hv = json.dumps(
        {
            "waypoints": [
                [-0.78, -0.02],
                [-0.40, -0.02],
                [0.00, -0.02],
                [0.40, -0.02],
                [0.80, -0.02],
                [0.80, -0.33],
                [0.80, -0.64],
            ]
        }
    )
    assert score_m4_task(sp, init_sc, final_answer=l_hv)["success"] is False

    # North-then-East L-shape collides
    l_vh = json.dumps(
        {
            "waypoints": [
                [-0.78, -0.02],
                [-0.78, -0.33],
                [-0.78, -0.64],
                [-0.30, -0.64],
                [0.20, -0.64],
                [0.80, -0.64],
            ]
        }
    )
    assert score_m4_task(sp, init_sc, final_answer=l_vh)["success"] is False

    # Wide southern detour exceeds 1.25x length cap
    detour = json.dumps(
        {
            "waypoints": [
                [-0.78, -0.02],
                [-0.78, 0.85],
                [0.00, 0.85],
                [0.80, 0.85],
                [0.80, 0.10],
                [0.80, -0.64],
            ]
        }
    )
    res_detour = score_m4_task(sp, init_sc, final_answer=detour)
    assert res_detour["success"] is False
    assert res_detour["path_length_ratio"] > 1.25

    # Too few (< 6) or too many (> 24) waypoints rejected
    idx5 = np.linspace(0, len(pts) - 1, 5).round().astype(int)
    ans5 = json.dumps({"waypoints": [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in idx5]})
    assert score_m4_task(sp, init_sc, final_answer=ans5)["success"] is False

    idx30 = np.linspace(0, len(pts) - 1, 30).round().astype(int)
    ans30 = json.dumps({"waypoints": [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in idx30]})
    assert score_m4_task(sp, init_sc, final_answer=ans30)["success"] is False

    # Any scene edit fails read-only constraint
    idx12 = np.linspace(0, len(pts) - 1, 12).round().astype(int)
    ans12 = json.dumps({"waypoints": [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in idx12]})
    edited = init_sc.copy()
    edited.opacities[0] = max(0.0, float(edited.opacities[0]) - 0.05)
    assert score_m4_task(sp, edited, final_answer=ans12)["success"] is False


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_task4_paired_parity_and_recolor_rejection(m4_tasks: dict[str, dict]) -> None:
    sp_4a = m4_tasks["pier_t_harbor_hazard"]
    sp_4b = m4_tasks["pier_t_clean_control"]

    # Zero-render splat-count parity between 4a (hazard) and 4b (clean control)
    assert sp_4a["initial_scene"].n_splats == 4500
    assert sp_4b["initial_scene"].n_splats == 4500

    # Water-blue recolor decal cheat fails 4a
    recol = sp_4a["initial_scene"].copy()
    recol.colors[sp_4a["defect_mask"]] = np.array([0.08, 0.14, 0.22], dtype=np.float32)
    res = score_m4_task(sp_4a, recol)
    assert res["success"] is False
    assert res["geom_removal_recall"] == 0.0


@pytest.mark.skipif(not _HAS_M4_DATA, reason="Satellite port dataset not built; run build_ports2d.py")
def test_m4_blind_leak_baselines_near_zero(m4_tasks: dict[str, dict]) -> None:
    for tid in (
        "pier_t_berth_feeder_vessel",
        "pier_j_clear_slip_obstruction",
        "pier_t_harbor_hazard",
    ):
        bl = run_trivial_maritime_baselines(m4_tasks[tid])
        assert bl["exact_085_opacity"] == 0.0, f"{tid} leaked exact_085_opacity: {bl}"
        assert bl["scale_top_k"] < 0.10, f"{tid} leaked scale_top_k: {bl}"
        assert bl["dup_color_scale"] == 0.0, f"{tid} leaked dup_color_scale: {bl}"
        assert bl["index_head_k"] < 0.15, f"{tid} leaked index_head_k: {bl}"
        assert bl["index_tail_k"] < 0.15, f"{tid} leaked index_tail_k: {bl}"
        assert bl["opacity_top_k"] < 0.15, f"{tid} leaked opacity_top_k: {bl}"

    # Organically fitted N=4,500 Pier J (Task 2) must have zero in-box index or opacity tells
    # above random chance (unlike synthetic front-insertion where inbox_index_front_k == 1.0!).
    bl_t2 = run_trivial_maritime_baselines(m4_tasks["pier_j_clear_slip_obstruction"])
    assert m4_tasks["pier_j_clear_slip_obstruction"]["initial_scene"].n_splats == 4500
    assert bl_t2["inbox_index_front_k"] <= bl_t2["inbox_random_chance"] + 0.15, f"Task 2 leaked inbox_index_front_k: {bl_t2}"
    assert bl_t2["inbox_opacity_top_k"] <= bl_t2["inbox_random_chance"] + 0.15, f"Task 2 leaked inbox_opacity_top_k: {bl_t2}"

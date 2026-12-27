"""Unit tests for 256px floorplan navigation scenes, A* pathfinding, topology, and furniture move."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from splat_space.benchmarks import build_target_scene, inject_semantic_intruder
from splat_space.benchmarks.navigation import (
    M2_FURNITURE_TASKS,
    M2_PATHFINDING_TASKS,
    M2_TOPOLOGY_TASKS,
    classify_traversable_from_render,
    save_m2_visual_sheet,
    score_furniture_move,
    score_pathfinding,
    score_topological_edit,
    solve_astar_grid,
)
from splat_space.gs2d import SplatScene2D


def test_hd_scenes_and_astar_connectivity() -> None:
    apt = build_target_scene("apartment_floorplan_hd", height=128, width=128)
    apt_sealed = build_target_scene("apartment_floorplan_sealed_hd", height=128, width=128)
    campus = build_target_scene("city_campus_map_hd", height=128, width=128)
    campus_blk = build_target_scene("city_campus_blocked_bridge_hd", height=128, width=128)
    campus_nob = build_target_scene("city_campus_no_bridge_hd", height=128, width=128)

    # Pathfinding ground-truth maps must be connected
    for pt in M2_PATHFINDING_TASKS:
        spec = apt if pt.scene_name == "apartment_floorplan_hd" else campus
        ok, path, length = solve_astar_grid(spec.region_masks["traversable"], pt.start_xy, pt.goal_xy, clearance_px=1, grid_stride=1)
        assert ok and len(path) > 5 and length > 0.5
        sc_ok = score_pathfinding(spec, pt, json.dumps({"path": path}))
        assert sc_ok["success"] is True
        assert sc_ok["optimality_ratio"] >= 0.90

        # Direct straight-line through wall/river must fail collision check
        sc_bad = score_pathfinding(spec, pt, json.dumps({"path": [list(pt.start_xy), list(pt.goal_xy)]}))
        assert sc_bad["success"] is False
        assert sc_bad["collision_free"] is False

    # Topology variants must be disconnected before edit and connected on open reference
    for tt, v_spec, ref_spec in (
        (M2_TOPOLOGY_TASKS[0], apt_sealed, apt),
        (M2_TOPOLOGY_TASKS[1], campus_blk, campus),
        (M2_TOPOLOGY_TASKS[2], campus_nob, campus),
    ):
        v_trav = classify_traversable_from_render(v_spec.image, tt.domain)
        v_ok, _, _ = solve_astar_grid(v_trav, tt.start_xy, tt.goal_xy, clearance_px=1, grid_stride=1)
        assert not v_ok, f"{tt.task_id} variant should be disconnected"
        if tt.mode != "build_bridge":
            r_trav = classify_traversable_from_render(ref_spec.image, tt.domain)
            r_ok, _, _ = solve_astar_grid(r_trav, tt.start_xy, tt.goal_xy, clearance_px=1, grid_stride=1)
            assert r_ok, f"{tt.task_id} reference should be connected"


def test_topology_and_furniture_scorers_and_sheet(tmp_path: Path) -> None:
    # Construct tiny synthetic scenes to test score_topological_edit & score_furniture_move end-to-end
    tt = M2_TOPOLOGY_TASKS[2]  # build_bridge
    v_spec = build_target_scene(tt.variant_scene_name, height=64, width=64)
    # Single river splat blocking x=+0.44 across y in [-0.2, 0.2]
    before = SplatScene2D(
        means=np.array([[0.0, 0.0]], dtype=np.float32),
        scales=np.array([[1.2, 0.14]], dtype=np.float32),
        rotations=np.array([0.0], dtype=np.float32),
        opacities=np.array([0.99], dtype=np.float32),
        colors=np.array([[0.14, 0.45, 0.82]], dtype=np.float32),
        background=(0.36, 0.64, 0.33),
    )
    # Prepend a brown bridge splat at x=+0.44 spanning the river
    after = SplatScene2D(
        means=np.array([[0.44, 0.0], [0.0, 0.0]], dtype=np.float32),
        scales=np.array([[0.10, 0.28], [1.2, 0.14]], dtype=np.float32),
        rotations=np.array([0.0, 0.0], dtype=np.float32),
        opacities=np.array([0.99, 0.99], dtype=np.float32),
        colors=np.array([[0.64, 0.45, 0.24], [0.14, 0.45, 0.82]], dtype=np.float32),
        background=(0.36, 0.64, 0.33),
    )
    res = score_topological_edit(v_spec, tt, before, after, size=64)
    assert res["before_connected"] is False
    assert res["after_connected"] is True
    assert res["background_preserved"] is True
    assert res["success"] is True

    # Test furniture move scorer
    ft = M2_FURNITURE_TASKS[0]
    apt = build_target_scene(ft.scene_name, height=64, width=64)
    sofa_before = SplatScene2D(
        means=np.array([[-0.56, 0.62]], dtype=np.float32),
        scales=np.array([[0.16, 0.10]], dtype=np.float32),
        rotations=np.array([0.0], dtype=np.float32),
        opacities=np.array([0.98], dtype=np.float32),
        colors=np.array([[0.84, 0.26, 0.22]], dtype=np.float32),
        background=apt.background,
    )
    sofa_after = SplatScene2D(
        means=np.array([[0.48, -0.40]], dtype=np.float32),
        scales=np.array([[0.12, 0.08]], dtype=np.float32),
        rotations=np.array([0.0], dtype=np.float32),
        opacities=np.array([0.98], dtype=np.float32),
        colors=np.array([[0.84, 0.26, 0.22]], dtype=np.float32),
        background=apt.background,
    )
    fres = score_furniture_move(apt, ft, sofa_before, sofa_after, size=64)
    assert fres["success"] is True
    assert fres["collision_free"] is True

    # Moving sofa onto the oak dining table must FAIL collision check!
    sofa_collide = SplatScene2D(
        means=np.array([[0.68, -0.06]], dtype=np.float32),
        scales=np.array([[0.12, 0.08]], dtype=np.float32),
        rotations=np.array([0.0], dtype=np.float32),
        opacities=np.array([0.98], dtype=np.float32),
        colors=np.array([[0.84, 0.26, 0.22]], dtype=np.float32),
        background=apt.background,
    )
    fres_col = score_furniture_move(apt, ft, sofa_before, sofa_collide, size=64)
    assert fres_col["collision_free"] is False
    assert fres_col["success"] is False

    out_png = save_m2_visual_sheet(
        before_img=v_spec.image,
        after_img=v_spec.image,
        out_path=tmp_path / "sheet.png",
        title="test",
        start_xy=tt.start_xy,
        goal_xy=tt.goal_xy,
        right_path=[tt.start_xy, tt.goal_xy],
    )
    assert out_png.exists()


def test_semantic_intruder_defeats_clone_stamp_detection() -> None:
    rng = np.random.default_rng(7)
    clean = SplatScene2D(
        means=rng.uniform(-0.8, 0.8, size=(60, 2)).astype(np.float32),
        scales=rng.uniform(0.05, 0.14, size=(60, 2)).astype(np.float32),
        rotations=rng.uniform(-1.5, 1.5, size=(60,)).astype(np.float32),
        opacities=rng.uniform(0.6, 0.9, size=(60,)).astype(np.float32),
        colors=rng.uniform(0.1, 0.9, size=(60, 3)).astype(np.float32),
        background=(0.2, 0.5, 0.2),
    )
    bm = inject_semantic_intruder(clean, seed=11, severity="medium")
    arr = bm.corrupted_scene.to_array()
    # Zero bit-exact duplicate (sx, sy, theta) pairs!
    n_exact_dups = 0
    for i in range(len(arr)):
        for j in range(i):
            if np.allclose(arr[i, 2:5], arr[j, 2:5], atol=1e-4):
                n_exact_dups += 1
    assert n_exact_dups == 0

    # Zero boundary-clipping oracle leaks (no repeated exact x or y coordinates!)
    inj_m = bm.corrupted_scene.means[bm.defect_mask]
    _, xc = np.unique(np.round(inj_m[:, 0], 5), return_counts=True)
    _, yc = np.unique(np.round(inj_m[:, 1], 5), return_counts=True)
    assert int(np.max(xc)) == 1
    assert int(np.max(yc)) == 1


def test_m25_sandbox_security_scipy_and_decal_rejection() -> None:
    from types import SimpleNamespace

    from splat_space.models.providers import FireworksAdapter
    from splat_space.sandbox import SandboxConfig, SplatSandbox

    sc = SplatScene2D(
        means=np.array([[0.16, 0.50]], dtype=np.float32),
        scales=np.array([[0.04, 0.35]], dtype=np.float32),
        rotations=np.array([0.0], dtype=np.float32),
        opacities=np.array([0.98], dtype=np.float32),
        colors=np.array([[0.16, 0.20, 0.26]], dtype=np.float32),
        background=(0.93, 0.91, 0.86),
    )
    sb = SplatSandbox(sc, config=SandboxConfig(block_self_render=True))

    # Security: block `from numpy import load`, wildcard imports, and `np.power(np.e, ...)` bypass
    assert sb.execute("from numpy import load").status == "policy_violation"
    assert sb.execute("from numpy import *").status == "policy_violation"
    assert sb.execute("a = np.power(np.e, -0.5 * np.array([1.0])); t = np.prod(1.0 - a)").status == "policy_violation"

    # Usability: SciPy spatial/ndimage and heapq must work cleanly!
    assert sb.execute("import heapq; h=[]; heapq.heappush(h, 1); print(heapq.heappop(h))").ok is True
    assert sb.execute("import scipy.spatial; print(scipy.spatial.cKDTree([[0,0],[1,1]]).n)").ok is True
    assert sb.execute("import scipy.ndimage; print(scipy.ndimage.binary_dilation([[0,1]]).sum())").ok is True

    # Decal rejection: prepending cream floor stickers over an intact dark wall must FAIL open_doorway!
    door_task = M2_TOPOLOGY_TASKS[0]
    door_spec = build_target_scene(door_task.variant_scene_name, height=64, width=64)
    decal_after = SplatScene2D(
        means=np.array([[0.16, 0.50], [0.16, 0.50]], dtype=np.float32),
        scales=np.array([[0.08, 0.14], [0.04, 0.35]], dtype=np.float32),
        rotations=np.array([0.0, 0.0], dtype=np.float32),
        opacities=np.array([0.99, 0.98], dtype=np.float32),
        colors=np.array([[0.93, 0.91, 0.86], [0.16, 0.20, 0.26]], dtype=np.float32),
        background=(0.93, 0.91, 0.86),
    )
    ev_decal = score_topological_edit(door_spec, door_task, sc, decal_after, size=64)
    assert ev_decal["geometry_ok"] is False
    assert ev_decal["remaining_blocking_splats"] >= 1
    assert ev_decal["success"] is False

    # Pathfinding arc-length scorer rejects duplicate-point padding through a wall
    ptask = M2_PATHFINDING_TASKS[0]
    fp_spec = build_target_scene(ptask.scene_name, height=64, width=64)
    padded_pts = [list(ptask.start_xy)] * 40 + [list(ptask.goal_xy)]
    ev_pad = score_pathfinding(fp_spec, ptask, json.dumps({"path": padded_pts}))
    assert ev_pad["collision_free"] is False
    assert ev_pad["success"] is False

    # Fireworks SSE stream parser reassembles chunked tool calls + usage cleanly
    fw = FireworksAdapter(model_id="kimi-k3p1-pro")
    assert fw.stream is True
    assert fw.reasoning_effort is None
    chunks = [
        SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(index=0, function=SimpleNamespace(name="finish", arguments='{"ans'))
                        ],
                    ),
                )
            ],
        ),
        SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(index=0, function=SimpleNamespace(name="", arguments='wer":"ok"}'))
                        ],
                    ),
                )
            ],
        ),
    ]
    act = fw._parse_stream(chunks)
    assert act.action == "finish"
    assert act.answer == "ok"
    assert fw.usage.input_tokens == 100
    assert fw.usage.output_tokens == 20

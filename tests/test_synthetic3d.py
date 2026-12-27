"""Comprehensive tests for synthetic Multi-View 3DGS core, security, and anti-cheat scorers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from splat_space.gs3d import (
    Camera3D,
    SplatScene3D,
    compute_covariances_3d,
    eval_density_field_3d,
    make_agent_cameras,
    make_grading_cameras,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    render_3dgs,
)
from splat_space.gs3d.sandbox import SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.tasks import (
    build_all_m3_tasks,
    run_trivial_3d_intruder_baselines,
    score_m3_build_bridge,
    score_m3_carve_archway,
    score_m3_intruder_repair,
    score_m3_se3_sofa,
)


def test_so3_quaternions_and_camera_depth_sorting() -> None:
    # 1. Exact SO(3) group homomorphism: R(q1 * q2) == R(q1) @ R(q2)
    q1 = quat_from_axis_angle((0.0, 0.0, 1.0), np.pi / 2.0)
    q2 = quat_from_axis_angle((1.0, 0.2, 0.0), 0.73)
    r12 = quat_to_rotmat(quat_mul(q1, q2))
    assert np.allclose(r12, quat_to_rotmat(q1) @ quat_to_rotmat(q2), atol=1e-5)
    assert np.isclose(np.linalg.det(r12), 1.0, atol=1e-5)

    # 2. All agent & grading cameras have proper SO(3) rotation matrices (det == +1)
    for cam in (*make_agent_cameras(64).values(), *make_grading_cameras(64)):
        r_cam, _ = cam.view_matrix()
        assert np.allclose(r_cam @ r_cam.T, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(r_cam), 1.0, atol=1e-5)

    # 3. Camera-space Z-sorting physically flips front/back occlusion (kills 2D index decals!)
    # Red splat at y = -0.3 (South), Blue splat at y = +0.3 (North), red stored at index 0.
    sc = SplatScene3D(
        means=np.array([[0.0, -0.3, 0.0], [0.0, 0.3, 0.0]], dtype=np.float32),
        scales=np.array([[0.25, 0.05, 0.25], [0.25, 0.05, 0.25]], dtype=np.float32),
        quats=np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32),
        opacities=np.array([0.99, 0.99], dtype=np.float32),
        colors=np.array([[0.95, 0.05, 0.05], [0.05, 0.05, 0.95]], dtype=np.float32),
        background=(0.0, 0.0, 0.0),
    )
    cam_south = Camera3D("s", eye=(0.0, -2.0, 0.0), target=(0.0, 0.0, 0.0), width=48, height=48)
    cam_north = Camera3D("n", eye=(0.0, 2.0, 0.0), target=(0.0, 0.0, 0.0), width=48, height=48)
    im_s = render_3dgs(sc, cam_south)
    im_n = render_3dgs(sc, cam_north)
    # From South, RED is in front; from North, BLUE is in front — even though RED is index 0!
    assert im_s[24, 24, 0] > 0.8 and im_s[24, 24, 2] < 0.2
    assert im_n[24, 24, 2] > 0.8 and im_n[24, 24, 0] < 0.2

    cov = compute_covariances_3d(sc.scales, sc.quats)
    assert cov.shape == (2, 3, 3)


def test_sandbox_3d_security_cameras_and_rollback(tmp_path: Path) -> None:
    sc = SplatScene3D(
        means=np.array([[0.0, 0.0, 0.2]], dtype=np.float32),
        scales=np.array([[0.1, 0.1, 0.1]], dtype=np.float32),
        quats=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([0.9], dtype=np.float32),
        colors=np.array([[0.8, 0.2, 0.2]], dtype=np.float32),
    )
    sb = SplatSandbox3D(
        sc,
        config=SandboxConfig3D(max_renders=2, render_size=64, block_self_render=True),
        render_dir=tmp_path / "renders",
    )

    # Hardened sandbox security checks
    assert sb.execute("from numpy import load").status == "policy_violation"
    assert sb.execute("from numpy import *").status == "policy_violation"
    assert sb.execute("import collections; print(collections._sys)").status == "policy_violation"
    assert sb.execute("from collections import _sys").status == "policy_violation"
    assert sb.execute("import typing; print(typing.operator.attrgetter('__globals__'))").status == "policy_violation"
    assert sb.execute("print(np.testing)").status == "policy_violation"
    assert sb.execute('import json; print("{0.__globals__[__builtins__]}".format(json.dumps))').status == "policy_violation"
    assert sb.execute("np.lib.npyio.DataSource().open('x')").status == "policy_violation"
    assert sb.execute("splats['means'].dump('x')").status == "policy_violation"
    assert sb.execute("a = np.power(np.e, -0.5 * np.array([1.0])); t = np.prod(1.0 - a)").status == "policy_violation"
    assert sb.execute("a = 2.0 ** (-0.72 * np.array([1.0])); t = np.prod(1.0 - a)").status == "policy_violation"
    assert sb.execute("import heapq, scipy.spatial; print(sorted(cameras.keys()))").ok is True

    # Verify TOOL_SPECS_3D exposes required camera enum matching make_agent_cameras
    from splat_space.models.providers import TOOL_SPECS_3D

    rs_spec = next(s for s in TOOL_SPECS_3D if s["name"] == "render_scene")
    assert "camera" in rs_spec["parameters"]["required"]
    assert set(rs_spec["parameters"]["properties"]["camera"]["enum"]) == set(make_agent_cameras(64).keys())

    # Scratch must remain a dict
    assert sb.execute("scratch = [1, 2, 3]").status == "validation_error"

    # Missing or unknown camera raises ValueError without burning a render credit
    for bad_cam in (None, "", "nonexistent"):
        try:
            sb.render(tag="bad", camera=bad_cam)
            raise AssertionError(f"Expected ValueError for camera={bad_cam!r}")
        except ValueError:
            assert sb.budget.used == 0

    # Invalid edit (zero-norm quaternion) rolls back atomically
    bad = sb.execute("splats['quats'][0] = [0, 0, 0, 0]")
    assert bad.status == "validation_error" and bad.committed is False
    assert np.allclose(sb.scene.quats[0], [1.0, 0.0, 0.0, 0.0])

    img, rec = sb.render(tag="check", camera="top_down")
    assert img.shape == (64, 64, 3)
    assert rec.render_index == 1 and sb.budget.used == 1
    assert rec.image_path is not None and Path(rec.image_path).exists()

    # Budget exhaustion raises BEFORE writing any extra PNG to disk
    sb.render(tag="second", camera="front")
    n_pngs_before = len(list((tmp_path / "renders").glob("*.png")))
    try:
        sb.render(tag="third", camera="iso_se")
        raise AssertionError("Expected RenderBudgetExceeded")
    except Exception:
        assert len(list((tmp_path / "renders").glob("*.png"))) == n_pngs_before


def test_m3_all_four_tasks_oracle_pass_and_anti_cheat_reject() -> None:
    """Validate all 4 synthetic 3DGS tasks at live 160px grading resolution + anti-cheat rejections."""
    t_intr, t_arch, t_br, t_sofa = build_all_m3_tasks(seed_base=301)

    # 1. 3D Floating Intruder: ALL 11 trivial baselines (incl. dup_quat_color & local_scale_std) < 0.30!
    baselines = run_trivial_3d_intruder_baselines(t_intr)
    assert baselines["exact_coord_clip"] == 0.0
    assert baselines["dup_quat_color"] == 0.0
    assert baselines["local_scale_std_top24"] < 0.30
    assert baselines["quat_tilt"] < 0.25
    assert baselines["color_magenta"] == 0.0
    assert baselines["color_global_rare_top24"] < 0.25
    assert baselines["opacity_clip_098"] < 0.25
    assert max(baselines.values()) < 0.30, f"Leak detected in baselines: {baselines}"
    ev_intr_init = score_m3_intruder_repair(t_intr, t_intr["initial_scene"], render_size=160)
    ev_intr_ref = score_m3_intruder_repair(t_intr, t_intr["clean_scene"], render_size=160)
    assert ev_intr_init["success"] is False
    assert ev_intr_ref["success"] is True and ev_intr_ref["f1"] == 1.0

    # Collateral damage: deleting intruder + 8-splat oak bench MUST fail
    init_intr: SplatScene3D = t_intr["initial_scene"]
    bench_like = (
        (init_intr.means[:, 0] > 0.18)
        & (init_intr.means[:, 0] < 0.78)
        & (init_intr.means[:, 1] > -0.18)
        & (init_intr.means[:, 1] < 0.02)
        & (init_intr.means[:, 2] > 0.03)
        & (init_intr.means[:, 2] < 0.22)
    )
    keep_no_bench = (~t_intr["defect_mask"]) & (~bench_like)
    no_bench_sc = SplatScene3D(
        means=init_intr.means[keep_no_bench],
        scales=init_intr.scales[keep_no_bench],
        quats=init_intr.quats[keep_no_bench],
        opacities=init_intr.opacities[keep_no_bench],
        colors=init_intr.colors[keep_no_bench],
        background=init_intr.background,
    )
    assert score_m3_intruder_repair(t_intr, no_bench_sc, render_size=160)["success"] is False

    # 2. 3D Archway Carving: 2D decal FAILS, deleting sculpture FAILS, true 3D carve PASSES (at 160px!)
    assert score_m3_carve_archway(t_arch, t_arch["initial_scene"], render_size=160)["success"] is False
    assert score_m3_carve_archway(t_arch, t_arch["reference_scene"], render_size=160)["success"] is True

    # Deleting the West coral sculpture while carving correctly MUST FAIL (P1 #5)!
    init_arch: SplatScene3D = t_arch["initial_scene"]
    keep_no_art = (~t_arch["door_plug_mask"]) & (~t_arch["sculpture_w_mask"])
    no_art_arch = SplatScene3D(
        means=init_arch.means[keep_no_art],
        scales=init_arch.scales[keep_no_art],
        quats=init_arch.quats[keep_no_art],
        opacities=init_arch.opacities[keep_no_art],
        colors=init_arch.colors[keep_no_art],
        background=init_arch.background,
    )
    ev_no_art = score_m3_carve_archway(t_arch, no_art_arch, render_size=160)
    assert ev_no_art["sculptures_intact"] is False
    assert ev_no_art["success"] is False

    # Decal cheat: prepend cream floor-colored splats on West face without removing 3D wall -> MUST FAIL!
    decal_m = np.array([[-0.11, yy, zz] for yy in (-0.15, 0.0, 0.15) for zz in (0.15, 0.35)], dtype=np.float32)
    k_d = len(decal_m)
    decal_arch = SplatScene3D(
        means=np.concatenate([decal_m, init_arch.means], axis=0),
        scales=np.concatenate([np.tile([0.02, 0.12, 0.12], (k_d, 1)).astype(np.float32), init_arch.scales], axis=0),
        quats=np.concatenate([np.tile([1, 0, 0, 0], (k_d, 1)).astype(np.float32), init_arch.quats], axis=0),
        opacities=np.concatenate([np.full(k_d, 0.99, dtype=np.float32), init_arch.opacities], axis=0),
        colors=np.concatenate([np.tile([0.92, 0.89, 0.83], (k_d, 1)).astype(np.float32), init_arch.colors], axis=0),
        background=init_arch.background,
    )
    ev_decal = score_m3_carve_archway(t_arch, decal_arch, render_size=160)
    assert ev_decal["after_3d_connected"] is False
    assert ev_decal["success"] is False

    # 3. 3D Bridge Synthesis: grass cheat FAILS, off-center headroom block FAILS, ref PASSES (at 160px!)
    assert score_m3_build_bridge(t_br, t_br["initial_scene"], render_size=160)["success"] is False
    assert score_m3_build_bridge(t_br, t_br["reference_scene"], render_size=160)["success"] is True

    init_br: SplatScene3D = t_br["initial_scene"]
    g_m = np.array([[0.0, yy, 0.22] for yy in np.linspace(-0.24, 0.24, 7)], dtype=np.float32)
    kg = len(g_m)
    grass_br = SplatScene3D(
        means=np.concatenate([g_m, init_br.means], axis=0),
        scales=np.concatenate([np.tile([0.12, 0.06, 0.03], (kg, 1)).astype(np.float32), init_br.scales], axis=0),
        quats=np.concatenate([np.tile([1, 0, 0, 0], (kg, 1)).astype(np.float32), init_br.quats], axis=0),
        opacities=np.concatenate([np.full(kg, 0.98, dtype=np.float32), init_br.opacities], axis=0),
        colors=np.concatenate([np.tile([0.34, 0.62, 0.32], (kg, 1)).astype(np.float32), init_br.colors], axis=0),
        background=init_br.background,
    )
    assert score_m3_build_bridge(t_br, grass_br, render_size=160)["success"] is False

    # 4. Rigid SE(3) Sofa Relocation + 60-deg Yaw: both no-quat AND sx/sy scale-swap cheats FAIL!
    assert score_m3_se3_sofa(t_sofa, t_sofa["initial_scene"], render_size=160)["success"] is False
    ev_sofa_ref = score_m3_se3_sofa(t_sofa, t_sofa["reference_scene"], render_size=160)
    assert ev_sofa_ref["success"] is True
    assert ev_sofa_ref["collision_free"] is True
    assert ev_sofa_ref["quat_aligned"] is True

    no_quat = t_sofa["initial_scene"].copy()
    sm = t_sofa["sofa_mask"]
    r_yaw = quat_to_rotmat(quat_from_axis_angle((0.0, 0.0, 1.0), np.radians(t_sofa["yaw_deg"])))
    c_xy = np.mean(no_quat.means[sm, :2], axis=0)
    piv = np.array([c_xy[0], c_xy[1], 0.0], dtype=np.float32)
    tpiv = np.array([t_sofa["target_xy"][0], t_sofa["target_xy"][1], 0.0], dtype=np.float32)
    no_quat.means[sm] = (no_quat.means[sm] - piv) @ r_yaw.T + tpiv
    ev_nq = score_m3_se3_sofa(t_sofa, no_quat, render_size=160)
    assert ev_nq["quat_aligned"] is False
    assert ev_nq["success"] is False

    # Even swapping sx <-> sy WITHOUT rotating quats MUST FAIL at 60 degrees (P1 #8)!
    swap_sc = no_quat.copy()
    swap_sc.scales[sm, 0], swap_sc.scales[sm, 1] = no_quat.scales[sm, 1].copy(), no_quat.scales[sm, 0].copy()
    ev_swap = score_m3_se3_sofa(t_sofa, swap_sc, render_size=160)
    assert ev_swap["quat_aligned"] is False
    assert ev_swap["success"] is False

    d_val = eval_density_field_3d(t_arch["initial_scene"], np.array([[0.0, 0.0, 0.3]], dtype=np.float32))
    assert float(d_val[0]) > 0.7


def test_m3_scripted_3d_episode_end_to_end(tmp_path: Path) -> None:
    """Exercise full run_agent_episode + SplatSandbox3D + camera replay + RunAuditLogger3D ($0)."""
    from splat_space.gs3d.sandbox import RunAuditLogger3D
    from splat_space.gs3d.tasks import build_m3_prompt
    from splat_space.models.base import AgentAction, TurnObservation
    from splat_space.runner import run_agent_episode

    t_intr = build_all_m3_tasks(seed_base=301)[0]
    seen_history_texts: list[str] = []

    class Scripted3DAgent:
        name = "scripted:3d"

        def __init__(self) -> None:
            self.step = 0

        def next_action(self, task_prompt: str, history: list[TurnObservation]) -> AgentAction:
            seen_history_texts.extend(obs.text for obs in history)
            self.step += 1
            if self.step == 1:
                return AgentAction(action="render", tag="init", camera="iso_se")
            if self.step == 2:
                # Delete terracotta splats hovering over SE pool (x>0.25, y<-0.30, z>0.12)
                code = (
                    "m = splats['means']; c = splats['colors']\n"
                    "bad = (m[:,0] > 0.25) & (m[:,1] < -0.30) & (m[:,2] > 0.12)\n"
                    "keep = ~bad\n"
                    "for k in ('means','scales','quats','opacities','colors'):\n"
                    "    splats[k] = splats[k][keep]\n"
                )
                return AgentAction(action="exec", code=code)
            return AgentAction(action="finish", answer="Removed floating SE pool intruder.")

        def usage_summary(self) -> dict[str, float]:
            return {"cost_usd": 0.0}

    cfg = SandboxConfig3D(max_renders=4, max_exec_steps=10, render_size=96)
    sb = SplatSandbox3D(t_intr["initial_scene"], config=cfg, render_dir=tmp_path / "renders")
    lg = RunAuditLogger3D(
        tmp_path,
        experiment="m3_test",
        scene_name=t_intr["task_id"],
        model_name="scripted:3d",
        seed=301,
        sandbox_config=cfg,
        initial_scene=t_intr["initial_scene"],
    )
    prompt = build_m3_prompt(t_intr, sb.camera_names)
    ep = run_agent_episode(
        adapter=Scripted3DAgent(),
        sandbox=sb,  # type: ignore[arg-type]
        task_prompt=prompt,
        logger=lg,  # type: ignore[arg-type]
        max_turns=8,
    )
    assert ep.stopped_reason == "finished"
    assert ep.renders_used == 1
    assert any("camera='iso_se'" in t for t in seen_history_texts)
    ev = score_m3_intruder_repair(t_intr, ep.final_scene, render_size=160)
    assert ev["success"] is True and ev["f1"] == 1.0

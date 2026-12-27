"""Data-free CI tests: offline trace replay, synthetic real-3DGS scorers, WebGL2 markup, and script/CLI smoke."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.replay_industrial3d import replay_episode_dir

from splat_space.gs3d.industrial import (
    Industrial3DTask,
    run_oracle,
    score_industrial_task,
)
from splat_space.gs3d.real3d import (
    Real3DTask,
    evaluate_real3d_clean_control,
    evaluate_real3d_floaters,
)
from splat_space.gs3d.renderer import make_agent_cameras, make_grading_cameras
from splat_space.gs3d.sandbox import SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.scene import (
    SplatScene3D,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    scene3d_sha256,
)
from splat_space.gs3d.webgl_viewer import WEBGL_VIEWER_JS, render_webgl_hero_html


def _build_synthetic_industrial_fixture(tmp_path: Path) -> dict[str, Industrial3DTask]:
    """Build tiny (~450-splat) synthetic Truck + Train fixtures matching `Industrial3DTask` schema."""
    rng = np.random.default_rng(77)

    # --- T1/T3 Truck: flat lot at z=0 + truck box above z in [0.5, 1.8] ---
    gx, gy = np.meshgrid(np.linspace(-6.0, 6.0, 12), np.linspace(-6.0, 6.0, 12))
    lot_pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    bg_pts = np.stack(
        [rng.uniform(-5.5, 5.5, 40), rng.uniform(-5.5, 5.5, 40), rng.uniform(0.0, 0.2, 40)],
        axis=1,
    )
    # Keep bg_pts outside truck footprint
    bg_pts[:, 0] = np.where(np.abs(bg_pts[:, 0]) < 3.0, np.sign(bg_pts[:, 0] + 1e-6) * 4.5, bg_pts[:, 0])
    tx, ty, tz = np.meshgrid(
        np.linspace(-2.5, 2.5, 6), np.linspace(-1.0, 1.0, 4), np.linspace(0.55, 1.75, 4)
    )
    truck_pts = np.stack([tx.ravel(), ty.ravel(), tz.ravel()], axis=1)

    all_canon = np.vstack([lot_pts, bg_pts, truck_pts]).astype(np.float32)
    n_lot, n_bg = len(lot_pts), len(bg_pts)
    n_tot = len(all_canon)
    scales = np.full((n_tot, 3), 0.08, dtype=np.float32)
    quats = normalize_quats(rng.normal(size=(n_tot, 4)).astype(np.float32))
    ops = np.full(n_tot, 0.92, dtype=np.float32)
    cols = rng.uniform(0.2, 0.8, size=(n_tot, 3)).astype(np.float32)

    q_tilt = quat_from_axis_angle((0.6, 0.8, 0.0), math.radians(7.5))
    q_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(35.0))
    q_w = quat_mul(q_yaw, q_tilt)
    r_w = quat_to_rotmat(q_w).astype(np.float64)
    t_w = np.array([0.4, -0.3, 0.25], dtype=np.float64)

    p_world = (all_canon.astype(np.float64) @ r_w.T + t_w).astype(np.float32)
    q_world = normalize_quats(quat_mul(np.broadcast_to(q_w, quats.shape), quats))
    truck_scene = SplatScene3D(means=p_world, scales=scales, quats=q_world, opacities=ops, colors=cols)
    truck_path = truck_scene.save_npz(tmp_path / "truck_tilted.npz")

    # --- T2/T4 Train: ballast + loco wall + orange safety cone ---
    bx, by = np.meshgrid(np.linspace(-2.0, 2.0, 10), np.linspace(-2.0, 2.0, 10))
    ballast = np.stack([bx.ravel(), by.ravel(), np.zeros(bx.size)], axis=1)
    cx, cy, cz = np.meshgrid(
        np.linspace(0.28, 0.34, 3), np.linspace(0.30, 0.36, 3), np.linspace(0.03, 0.14, 3)
    )
    cone_pts = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)
    train_pts = np.vstack([ballast, cone_pts]).astype(np.float32)
    n_bal = len(ballast)
    n_tr = len(train_pts)
    tr_cols = np.full((n_tr, 3), 0.35, dtype=np.float32)
    tr_cols[n_bal:] = np.array([0.95, 0.42, 0.08], dtype=np.float32)
    train_scene = SplatScene3D(
        means=train_pts,
        scales=np.full((n_tr, 3), 0.03, dtype=np.float32),
        quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_tr, 1)),
        opacities=np.full(n_tr, 0.94, dtype=np.float32),
        colors=tr_cols,
    )
    train_path = train_scene.save_npz(tmp_path / "train_yard.npz")

    masks_path = tmp_path / "offline_masks.npz"
    np.savez_compressed(
        masks_path,
        t1_ground_lot=np.arange(0, n_lot, dtype=np.int64),
        t1_background_clear=np.arange(0, n_lot + n_bg, dtype=np.int64),
        t1_truck_core=np.arange(n_lot + n_bg, n_tot, dtype=np.int64),
        t1_truck_oracle=np.arange(n_lot + n_bg, n_tot, dtype=np.int64),
        t2_background_clear=np.arange(0, n_bal, dtype=np.int64),
        t2_cone_core=np.arange(n_bal, n_tr, dtype=np.int64),
    )

    cams = make_agent_cameras(size=32)
    cone_c = cone_pts.mean(axis=0)
    u_out = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_long = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    d0 = 0.25
    target_cone = cone_c + d0 * u_out

    return {
        "truck_level_and_turn_90": Industrial3DTask(
            task_id="truck_level_and_turn_90",
            family="truck_t1",
            scene_path=truck_path,
            masks_path=masks_path,
            expected_sha256=scene3d_sha256(truck_scene),
            prompt="Level lot and turn truck 90 deg.",
            system_prompt="System.",
            agent_cameras=cams,
            scene_meta={
                "R_world_from_canon": r_w.tolist(),
                "t_world_from_canon": t_w.tolist(),
                "rear_axle_mid_canon": [-1.2, 0.0, 0.45],
            },
        ),
        "train_double_cone_clearance": Industrial3DTask(
            task_id="train_double_cone_clearance",
            family="train_t2",
            scene_path=train_path,
            masks_path=masks_path,
            expected_sha256=scene3d_sha256(train_scene),
            prompt="Double cone clearance.",
            system_prompt="System.",
            agent_cameras=cams,
            scene_meta={
                "R_world_from_canon": np.eye(3).tolist(),
                "target_delta_canon": (d0 * u_out).tolist(),
                "d0_to_side_wall": d0,
                "u_out_world": u_out.tolist(),
                "u_long_world": u_long.tolist(),
                "cone_centroid_world": cone_c.tolist(),
                "target_cone_centroid_world": target_cone.tolist(),
            },
        ),
        "truck_metric_metrology": Industrial3DTask(
            task_id="truck_metric_metrology",
            family="truck_t3_metrology",
            scene_path=truck_path,
            masks_path=masks_path,
            expected_sha256=scene3d_sha256(truck_scene),
            prompt="Measure truck.",
            system_prompt="System.",
            agent_cameras=cams,
            scene_meta={
                "wheelbase_m": 3.9765,
                "flatbed_deck_height_m": 1.119,
            },
        ),
        "train_clean_clearance_control": Industrial3DTask(
            task_id="train_clean_clearance_control",
            family="train_t4_clean",
            scene_path=train_path,
            masks_path=masks_path,
            expected_sha256=scene3d_sha256(train_scene),
            prompt="Inspect cone clearance.",
            system_prompt="System.",
            agent_cameras=cams,
            scene_meta={"d0_to_side_wall": d0, "clean_control_min_clearance": 0.15},
        ),
    }


def test_replay_episode_dir_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    tasks = _build_synthetic_industrial_fixture(tmp_path / "data")
    task = tasks["train_double_cone_clearance"]
    init_sc = task.load_initial_scene()

    # Execute 2 sandbox steps that apply the exact oracle cone shift (+0.25 along +Y)
    sb = SplatSandbox3D(
        init_sc,
        config=SandboxConfig3D(max_renders=2, max_exec_steps=10, render_size=32),
        cameras=task.agent_cameras,
    )
    code1 = "cone = splats['colors'][:, 0] > 0.8\nscratch['n_cone'] = int(cone.sum())\nprint(scratch['n_cone'])\n"
    code2 = "cone = splats['colors'][:, 0] > 0.8\nsplats['means'][cone, 1] += 0.25\n"
    assert sb.execute(code1).ok
    assert sb.execute(code2).ok

    metrics = score_industrial_task(init_sc, sb.scene, task, "Moved cone +0.25m.")
    assert metrics["passed"] is True

    run_dir = tmp_path / "run_ok"
    (run_dir / "steps").mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "scene_name": task.task_id,
                "model_name": "mock:test",
                "initial_scene_sha256": scene3d_sha256(init_sc),
                "sandbox_config": {"max_renders": 2, "max_exec_steps": 10, "render_size": 32},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "steps" / "event_0001_exec.json").write_text(json.dumps({"code": code1}), encoding="utf-8")
    (run_dir / "steps" / "event_0002_exec.json").write_text(json.dumps({"code": code2}), encoding="utf-8")
    (run_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "final_scene_sha256": scene3d_sha256(sb.scene),
                "final_answer": "Moved cone +0.25m.",
                "evaluation": {
                    "scored": True,
                    "success": metrics["passed"],
                    "primary_score": metrics["score"],
                },
            }
        ),
        encoding="utf-8",
    )

    rep = replay_episode_dir(run_dir, tasks)
    assert rep["init_sha256_exact_match"] is True
    assert rep["sha256_exact_match"] is True
    assert rep["pass_exact_match"] is True
    assert rep["score_diff"] == 0.0
    assert rep["n_exec_replayed"] == 2

    # Tampering logged final_scene_sha256 is caught immediately
    ev_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    ev_doc["final_scene_sha256"] = "0" * 16
    (run_dir / "evaluation.json").write_text(json.dumps(ev_doc), encoding="utf-8")
    rep_bad = replay_episode_dir(run_dir, tasks)
    assert rep_bad["sha256_exact_match"] is False

    # Missing initial_scene_sha256 fails closed
    mf_doc = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    mf_doc.pop("initial_scene_sha256")
    (run_dir / "manifest.json").write_text(json.dumps(mf_doc), encoding="utf-8")
    rep_missing_init = replay_episode_dir(run_dir, tasks)
    assert rep_missing_init["init_sha256_exact_match"] is False


def test_synthetic_industrial_scorers_oracle_noop_and_cheats(tmp_path: Path) -> None:
    tasks = _build_synthetic_industrial_fixture(tmp_path)

    for tid, task in tasks.items():
        orig = task.load_initial_scene()
        oracle_sc, oracle_ans = run_oracle(orig, task)
        ev_oracle = score_industrial_task(orig, oracle_sc, task, oracle_ans)
        assert ev_oracle["passed"] is True, f"Synthetic oracle failed on {tid}: {ev_oracle}"

        ev_noop = score_industrial_task(orig, orig, task, "")
        if tid == "train_clean_clearance_control":
            assert ev_noop["passed"] is True
            tampered = orig.copy()
            tampered.means[0, 2] += 0.05
            assert score_industrial_task(orig, tampered, task, "")["passed"] is False
        else:
            assert ev_noop["passed"] is False, f"No-op unexpectedly passed on {tid}"

    # Recoloring the cone without moving it must fail T2
    t2 = tasks["train_double_cone_clearance"]
    orig2 = t2.load_initial_scene()
    recolored = orig2.copy()
    recolored.colors[-27:] = np.array([0.35, 0.35, 0.35], dtype=np.float32)
    assert score_industrial_task(orig2, recolored, t2)["passed"] is False


def test_synthetic_real3d_scorers_floaters_and_clean_control(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_base, n_fl = 120, 24
    base_pts = rng.uniform(-0.35, 0.35, size=(n_base, 3)).astype(np.float32)
    base_pts[:, 2] = rng.uniform(0.0, 0.25, size=n_base).astype(np.float32)
    fl_pts = rng.uniform(0.45, 0.55, size=(n_fl, 3)).astype(np.float32)
    fl_pts[:, 2] = rng.uniform(0.55, 0.70, size=n_fl).astype(np.float32)

    clean_sc = SplatScene3D(
        means=base_pts,
        scales=np.full((n_base, 3), 0.04, dtype=np.float32),
        quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_base, 1)),
        opacities=np.full(n_base, 0.92, dtype=np.float32),
        colors=np.full((n_base, 3), 0.35, dtype=np.float32),
        background=(0.13, 0.14, 0.17),
    )
    dirty_sc = SplatScene3D(
        means=np.vstack([base_pts, fl_pts]),
        scales=np.full((n_base + n_fl, 3), 0.04, dtype=np.float32),
        quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_base + n_fl, 1)),
        opacities=np.full(n_base + n_fl, 0.92, dtype=np.float32),
        colors=np.vstack(
            [np.full((n_base, 3), 0.35, dtype=np.float32), np.full((n_fl, 3), 0.95, dtype=np.float32)]
        ),
        background=(0.13, 0.14, 0.17),
    )
    clean_p = clean_sc.save_npz(tmp_path / "clean.npz")
    dirty_p = dirty_sc.save_npz(tmp_path / "dirty.npz")
    idx_p = tmp_path / "fl_idx.npy"
    np.save(idx_p, np.arange(n_base, n_base + n_fl, dtype=np.int64))

    fl_task = Real3DTask(
        task_id="bonsai_real3d_floaters",
        family="floaters",
        scene_path=dirty_p,
        clean_scene_path=clean_p,
        indices_path=idx_p,
        expected_sha256=scene3d_sha256(dirty_sc),
        expected_clean_sha256=scene3d_sha256(clean_sc),
        prompt="",
        system_prompt="",
        agent_cameras=make_agent_cameras(size=32),
        grading_cameras=make_grading_cameras(size=32),
        world_frame={},
        scene_meta={},
        canonical_meta={},
    )
    assert evaluate_real3d_floaters(dirty_sc, dirty_sc, fl_task)["success"] is False
    oracle_zero = dirty_sc.copy()
    oracle_zero.opacities[n_base:] = 0.0
    assert evaluate_real3d_floaters(dirty_sc, oracle_zero, fl_task)["success"] is True

    bg_tamper = SplatScene3D(
        means=oracle_zero.means,
        scales=oracle_zero.scales,
        quats=oracle_zero.quats,
        opacities=oracle_zero.opacities,
        colors=oracle_zero.colors,
        background=(0.9, 0.9, 0.9),
    )
    assert evaluate_real3d_floaters(dirty_sc, bg_tamper, fl_task)["success"] is False

    clean_task = Real3DTask(
        task_id="bonsai_real3d_clean_control",
        family="clean_control",
        scene_path=clean_p,
        clean_scene_path=clean_p,
        indices_path=None,
        expected_sha256=scene3d_sha256(clean_sc),
        expected_clean_sha256=scene3d_sha256(clean_sc),
        prompt="",
        system_prompt="",
        agent_cameras=make_agent_cameras(size=32),
        grading_cameras=make_grading_cameras(size=32),
        world_frame={},
        scene_meta={},
        canonical_meta={},
    )
    assert evaluate_real3d_clean_control(clean_sc, clean_sc, clean_task)["success"] is True
    damaged = clean_sc.copy()
    damaged.opacities[:10] = 0.0
    assert evaluate_real3d_clean_control(clean_sc, damaged, clean_task)["success"] is False


def test_webgl_viewer_markup_ids_and_formatting() -> None:
    html_empty = render_webgl_hero_html(initial_meta=None)
    html_meta = render_webgl_hero_html(
        initial_meta={
            "title": "Truck <28K>",
            "agent": "Astra & Opus",
            "card": {"left": "Before", "right": "After", "code": "x = 1", "mat": "[[1]]"},
        }
    )
    assert "Truck &lt;28K&gt;" in html_meta
    assert "Astra &amp; Opus" in html_meta
    assert "{{" not in html_empty and "}}" not in html_empty

    html_ids = set(re.findall(r'id="([^"]+)"', html_empty))
    js_ids = set(re.findall(r'getElementById\(\s*["\']([^"\']+)["\']\s*\)', WEBGL_VIEWER_JS))
    missing = js_ids - html_ids
    assert not missing, f"WEBGL_VIEWER_JS references missing DOM ids: {missing}"


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT_PATHS = sorted(SCRIPTS_DIR.glob("*.py"))


@pytest.mark.parametrize("script_path", SCRIPT_PATHS, ids=[p.name for p in SCRIPT_PATHS])
def test_all_scripts_help_exits_cleanly(script_path: Path) -> None:
    assert SCRIPT_PATHS, f"No scripts discovered under {SCRIPTS_DIR}"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"{script_path} --help failed:\n{proc.stderr}"


def test_cli_smoke_help_and_download_arg_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    proc = subprocess.run(
        [sys.executable, "-m", "splat_space.cli", "smoke", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"cli smoke failed:\n{proc.stderr}\n{proc.stdout}"
    summary_path = out_dir / "smoke_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_cost_usd"] == 0.0
    assert len(summary["episodes"]) == 1
    assert summary["episodes"][0]["error"] is None

    cli_help = subprocess.run(
        [sys.executable, "-m", "splat_space.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert cli_help.returncode == 0
    assert "splat-space" in cli_help.stdout

    # Unknown flag typo on `download` must fail cleanly (never silently download)
    bad_dl = subprocess.run(
        [sys.executable, "-m", "splat_space.cli", "download", "industrial", "--verify"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert bad_dl.returncode != 0

    # `smoke --dry-run` should default to mock preview (not live 4-provider models)
    dry_smoke = subprocess.run(
        [sys.executable, "-m", "splat_space.cli", "smoke", "--dry-run"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert dry_smoke.returncode == 0
    assert "mock:heuristic" in dry_smoke.stdout

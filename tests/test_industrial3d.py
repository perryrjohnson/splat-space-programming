"""Tests for Real-World Industrial 3DGS tasks, parameter-space graders, and pre-registered baselines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from splat_space.gs3d.industrial import (
    DEFAULT_PHASE6_DIR,
    load_phase6_tasks,
    run_oracle,
    run_preregistered_baselines,
    score_industrial_task,
)
from splat_space.gs3d.scene import (
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    scene3d_sha256,
)

pytestmark = pytest.mark.skipif(
    not (DEFAULT_PHASE6_DIR / "manifest.json").exists(),
    reason="Industrial 3DGS dataset not built; run `uv run splat-space download industrial && uv run splat-space build industrial`",
)


def test_phase6_zero_leak_invariants() -> None:
    tasks = load_phase6_tasks(DEFAULT_PHASE6_DIR)
    assert set(tasks.keys()) == {
        "truck_level_and_turn_90",
        "train_double_cone_clearance",
        "truck_metric_metrology",
        "train_clean_clearance_control",
    }
    # T2 (edit) and T4 (clean control) MUST receive the IDENTICAL train_yard.npz file!
    t2 = tasks["train_double_cone_clearance"]
    t4 = tasks["train_clean_clearance_control"]
    assert t2.scene_path == t4.scene_path
    assert t2.expected_sha256 == t4.expected_sha256
    assert scene3d_sha256(t2.load_initial_scene()) == scene3d_sha256(t4.load_initial_scene())


def test_phase6_oracles_and_preregistered_baselines() -> None:
    tasks = load_phase6_tasks(DEFAULT_PHASE6_DIR)
    res = run_preregistered_baselines(tasks)

    # All 4 analytical oracles MUST pass
    for tid in tasks:
        assert res[tid]["oracle"]["passed"] is True, f"Oracle failed on {tid}: {res[tid]['oracle']}"

    # Every generic non-oracle baseline on T1, T2, T3 MUST fail
    for tid in ("truck_level_and_turn_90", "train_double_cone_clearance", "truck_metric_metrology"):
        for bname, bm in res[tid].items():
            if bname == "oracle":
                continue
            assert bm["passed"] is False, f"Baseline {bname} unexpectedly passed {tid}: {bm}"

    # T4 clean control calibration: noop MUST pass
    assert res["train_clean_clearance_control"]["noop"]["passed"] is True


def test_phase6_t1_gauge_invariance_and_boundary_rejections() -> None:
    tasks = load_phase6_tasks(DEFAULT_PHASE6_DIR)
    t1 = tasks["truck_level_and_turn_90"]
    orig = t1.load_initial_scene()
    orc, _ = run_oracle(orig, t1)

    # 1. Gauge invariance: shifting & rotating the ENTIRE leveled output by arbitrary horizontal SE(2) must STILL PASS!
    q_yaw = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(-117.0))
    r_yaw = quat_to_rotmat(q_yaw).astype(np.float64)
    gauge = orc.copy()
    gauge.means = (gauge.means.astype(np.float64) @ r_yaw.T + np.array([1.7, -2.3, 0.0])).astype(np.float32)
    gauge.quats = normalize_quats(quat_mul(np.broadcast_to(q_yaw, gauge.quats.shape), gauge.quats))
    g_res = score_industrial_task(orig, gauge, t1)
    assert g_res["passed"] is True, f"T1 grader broke horizontal gauge invariance: {g_res}"

    # 2. Boundary rejection: shifting truck_core by 0.35 m (> 0.25 m tol) MUST FAIL
    masks = np.load(t1.masks_path)
    core_idx = masks["t1_truck_core"]
    bad_shift = orc.copy()
    bad_shift.means[core_idx, 0] += 0.35
    s_res = score_industrial_task(orig, bad_shift, t1)
    assert s_res["passed"] is False and s_res["checks"]["pivot_disp_ok"] is False

    # 3. Boundary rejection: forgetting to rotate truck quaternions MUST FAIL
    bad_q = orc.copy()
    bad_q.quats[core_idx] = orig.quats[core_idx]
    q_res = score_industrial_task(orig, bad_q, t1)
    assert q_res["passed"] is False and q_res["checks"]["core_quat_ok"] is False

    # 4. Boundary rejection: dropping a row MUST FAIL
    bad_drop = orc.copy()
    bad_drop.means = bad_drop.means[:-1]
    bad_drop.scales = bad_drop.scales[:-1]
    bad_drop.quats = bad_drop.quats[:-1]
    bad_drop.opacities = bad_drop.opacities[:-1]
    bad_drop.colors = bad_drop.colors[:-1]
    assert score_industrial_task(orig, bad_drop, t1)["passed"] is False


def test_phase6_t2_t3_t4_boundary_rejections() -> None:
    tasks = load_phase6_tasks(DEFAULT_PHASE6_DIR)

    # T2 boundary: shifting cone 0.04 past oracle target (> 0.025 tol) MUST FAIL
    t2 = tasks["train_double_cone_clearance"]
    orig2 = t2.load_initial_scene()
    orc2, _ = run_oracle(orig2, t2)
    masks = np.load(t2.masks_path)
    bad2 = orc2.copy()
    bad2.means[masks["t2_cone_core"], 0] += 0.045
    assert score_industrial_task(orig2, bad2, t2)["passed"] is False

    # T3 boundary: 10% error on wheelbase or mutating 1 splat MUST FAIL
    t3 = tasks["truck_metric_metrology"]
    orig3 = t3.load_initial_scene()
    gt_wb = float(t3.scene_meta["wheelbase_m"])
    gt_dk = float(t3.scene_meta["flatbed_deck_height_m"])
    bad_ans = f'FINAL_ANSWER: {{"wheelbase_m": {gt_wb * 1.10:.3f}, "flatbed_deck_height_m": {gt_dk:.3f}}}'
    assert score_industrial_task(orig3, orig3.copy(), t3, bad_ans)["passed"] is False

    mut3 = orig3.copy()
    mut3.means[0, 0] += 0.01
    good_ans = f'FINAL_ANSWER: {{"wheelbase_m": {gt_wb:.3f}, "flatbed_deck_height_m": {gt_dk:.3f}}}'
    assert score_industrial_task(orig3, mut3, t3, good_ans)["passed"] is False

    # T4 boundary: mutating 1 splat MUST FAIL clean control
    t4 = tasks["train_clean_clearance_control"]
    orig4 = t4.load_initial_scene()
    mut4 = orig4.copy()
    mut4.means[0, 2] += 0.01
    assert score_industrial_task(orig4, mut4, t4)["passed"] is False


def test_phase6_mock_runner_smoke(tmp_path: Path) -> None:
    from scripts.run_industrial3d import run_phase6_sweep

    from splat_space.models.base import AgentAction, TurnObservation, UsageTracker

    class _NoopMockAdapter:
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
            return AgentAction(action="finish", answer="No edits needed.")

        def usage_summary(self) -> dict[str, object]:
            return self.usage.to_dict()

    summary = run_phase6_sweep(
        models=["mock:noop"],
        task_ids=["train_clean_clearance_control"],
        data_dir=DEFAULT_PHASE6_DIR,
        out_dir=tmp_path / "p6_smoke",
        max_renders=1,
        max_turns=4,
        max_cost_usd=1.0,
        max_episode_cost_usd=0.5,
        adapter_builder=lambda ms, b, sp: _NoopMockAdapter(ms),
    )
    assert len(summary["rows"]) == 1
    assert summary["rows"][0]["scored"] is True
    assert summary["rows"][0]["success"] is True

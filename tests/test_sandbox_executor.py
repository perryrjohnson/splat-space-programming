"""High-rigor unit & integration tests for SplatSandbox isolation, rollback, budgets, and logging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from splat_space.benchmarks import inject_mixed_artifacts
from splat_space.gs2d import SplatScene2D, compute_psnr, render_2dgs
from splat_space.models import AgentAction, HeuristicRepairAgent, ScriptedModel
from splat_space.runner import run_agent_episode
from splat_space.sandbox import (
    RenderBudgetExceeded,
    RunAuditLogger,
    SandboxConfig,
    SplatSandbox,
)
from splat_space.sandbox.executor import scene_sha256


def _sample_scene(n: int = 12, seed: int = 0) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.7, 0.7, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.06, 0.12, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.4, 0.9, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32),
        background=(1.0, 1.0, 1.0),
    )


def test_sandbox_executes_persists_state_and_is_reproducible() -> None:
    scene = _sample_scene(n=10, seed=1)
    sb1 = SplatSandbox(scene, config=SandboxConfig(max_renders=0))
    sb2 = SplatSandbox(scene, config=SandboxConfig(max_renders=0))

    step1 = "scratch['removed'] = 2\nfor k in ('means','scales','rotations','opacities','colors'):\n    splats[k] = splats[k][2:]\nprint('ok', len(splats['opacities']))"
    step2 = "splats['colors'][:, 0] = np.clip(splats['colors'][:, 0] * 0.5, 0.0, 1.0)\nprint('prev_removed', scratch['removed'])"

    r1a = sb1.execute(step1)
    r1b = sb1.execute(step2)
    r2a = sb2.execute(step1)
    r2b = sb2.execute(step2)

    assert r1a.ok and r1a.committed and "ok 8" in r1a.stdout
    assert r1b.ok and r1b.committed and "prev_removed 2" in r1b.stdout
    assert r2a.ok and r2b.ok
    assert sb1.scene.n_splats == 8
    assert sb1.scratch == {"removed": 2}
    assert scene_sha256(sb1.scene) == scene_sha256(sb2.scene)


def test_sandbox_rolls_back_atomically_on_runtime_error() -> None:
    scene = _sample_scene(n=6, seed=2)
    sb = SplatSandbox(scene)
    before_hash = scene_sha256(sb.scene)

    res = sb.execute("splats['colors'][:] = 0.0\nscratch['dirty'] = True\nx = 1 / 0")
    assert not res.ok
    assert res.status == "runtime_error"
    assert not res.committed
    assert res.error is not None and "ZeroDivisionError" in res.error
    assert scene_sha256(sb.scene) == before_hash
    assert sb.scratch == {}


@pytest.mark.parametrize(
    "bad_edit",
    [
        "splats['scales'][0, 0] = -0.1",
        "splats['means'][0, 0] = np.nan",
        "splats['opacities'][0] = 1.5",
        "splats['colors'][0, 0] = -0.2",
        "splats['means'] = splats['means'][:2]",  # shape mismatch
        "del splats['colors']",  # missing key
        "splats = 123",  # wrong type
        "scratch['bad'] = np.array([1, 2, 3])",  # non-JSON scratch
    ],
)
def test_sandbox_rolls_back_atomically_on_validation_errors(bad_edit: str) -> None:
    scene = _sample_scene(n=6, seed=3)
    sb = SplatSandbox(scene)
    before_hash = scene_sha256(sb.scene)

    res = sb.execute(bad_edit)
    assert not res.ok
    assert res.status == "validation_error"
    assert not res.committed
    assert scene_sha256(sb.scene) == before_hash
    assert sb.scratch == {}


def test_sandbox_enforces_max_splats_limit() -> None:
    scene = _sample_scene(n=4, seed=4)
    sb = SplatSandbox(scene, config=SandboxConfig(max_splats=10))
    before_hash = scene_sha256(sb.scene)

    code = (
        "for k in ('means', 'scales', 'rotations', 'opacities', 'colors'):\n"
        "    splats[k] = np.concatenate([splats[k]] * 4, axis=0)\n"
    )
    res = sb.execute(code)
    assert not res.ok
    assert res.status == "validation_error"
    assert not res.committed
    assert res.error is not None and "exceeds sandbox limit" in res.error
    assert scene_sha256(sb.scene) == before_hash


def test_sandbox_enforces_timeout_and_preserves_state() -> None:
    scene = _sample_scene(n=4, seed=5)
    sb = SplatSandbox(scene, config=SandboxConfig(timeout_seconds=0.5))
    before_hash = scene_sha256(sb.scene)

    res = sb.execute("splats['colors'][:] = 0.0\nwhile True:\n    pass")
    assert not res.ok
    assert res.status == "timeout"
    assert not res.committed
    assert scene_sha256(sb.scene) == before_hash


def test_sandbox_enforces_step_limit_and_output_truncation() -> None:
    scene = _sample_scene(n=4, seed=6)
    sb = SplatSandbox(scene, config=SandboxConfig(max_exec_steps=1, max_output_chars=120))

    r1 = sb.execute("print('A' * 500)")
    assert r1.ok
    assert "truncated" in r1.stdout
    assert len(r1.stdout) < 200

    r2 = sb.execute("print('should not run')")
    assert not r2.ok
    assert r2.status == "step_limit"


def test_sandbox_enforces_policy_before_subprocess() -> None:
    scene = _sample_scene(n=4, seed=7)
    sb = SplatSandbox(scene)

    res = sb.execute("import os\nprint(os.environ)")
    assert not res.ok
    assert res.status == "policy_violation"
    assert not res.committed
    assert res.policy_check is not None and not res.policy_check.ok


def test_sandbox_enforces_render_budget_strictly(tmp_path: Path) -> None:
    scene = _sample_scene(n=4, seed=8)

    # 0-render Blind Mode: must deny immediately and save no PNGs
    blind_dir = tmp_path / "blind_renders"
    sb_blind = SplatSandbox(scene, config=SandboxConfig(max_renders=0), render_dir=blind_dir)
    with pytest.raises(RenderBudgetExceeded):
        sb_blind.render(tag="attempt")
    assert sb_blind.budget.used == 0
    assert list(blind_dir.glob("*.png")) == []

    # 2-render Budget Mode
    render_dir = tmp_path / "renders"
    sb = SplatSandbox(
        scene,
        config=SandboxConfig(max_renders=2, render_height=24, render_width=24),
        render_dir=render_dir,
    )
    img1, rec1 = sb.render(tag="first")
    assert img1.shape == (24, 24, 3)
    assert rec1.render_index == 1
    assert rec1.image_path is not None and Path(rec1.image_path).exists()

    _, rec2 = sb.render(tag="second")
    assert rec2.render_index == 2
    assert sb.budget.remaining == 0

    with pytest.raises(RenderBudgetExceeded):
        sb.render(tag="third_denied")
    assert sb.budget.used == 2
    assert len(list(render_dir.glob("*.png"))) == 2


def test_runner_and_audit_logger_handle_errors_and_budget_exhaustion(tmp_path: Path) -> None:
    scene = _sample_scene(n=8, seed=9)
    run_dir = tmp_path / "run_001"
    cfg = SandboxConfig(max_renders=1, max_exec_steps=10, render_height=24, render_width=24)

    logger = RunAuditLogger(
        run_dir,
        experiment="test_scripted",
        scene_name="synthetic",
        model_name="scripted-mock",
        seed=9,
        sandbox_config=cfg,
        initial_scene=scene,
    )
    sb = SplatSandbox(scene, config=cfg, render_dir=logger.renders_dir)

    adapter = ScriptedModel(
        actions=[
            AgentAction(action="exec", code="import torch", reasoning="try forbidden import"),
            AgentAction(action="render", tag="view1", reasoning="spend only render"),
            AgentAction(action="render", tag="view2_over_budget", reasoning="try second render"),
            AgentAction(
                action="exec",
                code="splats['opacities'] = np.clip(splats['opacities'] * 0.9, 0.0, 1.0)",
                reasoning="valid subtle edit",
            ),
            AgentAction(action="finish", answer="Done.", reasoning="wrapping up"),
        ]
    )

    episode = run_agent_episode(
        adapter=adapter,
        sandbox=sb,
        task_prompt="Inspect and gently dim the scene.",
        logger=logger,
    )
    eval_path = logger.finalize(
        final_scene=episode.final_scene,
        budget=sb.budget,
        evaluation={"status": "verified"},
        final_answer=episode.final_answer,
    )

    assert episode.stopped_reason == "finished"
    assert episode.renders_used == 1
    assert episode.exec_steps_used == 2
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "initial_splats.npz").exists()
    assert (run_dir / "final_splats.npz").exists()
    assert (run_dir / "initial_render.png").exists()
    assert (run_dir / "final_render.png").exists()
    assert (run_dir / "summary.md").exists()
    assert eval_path.exists()

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_data["render_budget"]["used"] == 1
    assert eval_data["total_splat_diff"]["n_params_changed"] == 8
    assert len(list((run_dir / "steps").glob("*.json"))) == 4  # denied render didn't create record


def test_heuristic_dryrun_agent_improves_corrupted_scene(tmp_path: Path) -> None:
    clean = _sample_scene(n=35, seed=11)
    bm = inject_mixed_artifacts(clean, seed=101, severity="medium")
    cfg = SandboxConfig(max_renders=3, render_height=32, render_width=32)

    sb = SplatSandbox(bm.corrupted_scene, config=cfg, render_dir=tmp_path / "renders")
    agent = HeuristicRepairAgent()
    episode = run_agent_episode(
        adapter=agent,
        sandbox=sb,
        task_prompt="Remove scan defects.",
    )

    clean_img = render_2dgs(clean, height=32, width=32)
    before_img = render_2dgs(bm.corrupted_scene, height=32, width=32)
    after_img = render_2dgs(episode.final_scene, height=32, width=32)

    assert episode.stopped_reason == "finished"
    assert episode.renders_used == 2
    assert compute_psnr(after_img, clean_img) > compute_psnr(before_img, clean_img) + 5.0


def test_sandbox_raw_text_mode_and_self_render_blocking() -> None:
    scene = _sample_scene(n=6, seed=12)

    sb_raw = SplatSandbox(scene, config=SandboxConfig(max_renders=0, allow_python=False))
    res_raw = sb_raw.execute("print(len(splats['means']))")
    assert not res_raw.ok
    assert res_raw.status == "python_disabled"
    assert not res_raw.committed

    sb_blind = SplatSandbox(
        scene,
        config=SandboxConfig(max_renders=0, allow_python=True, block_self_render=True),
    )
    res_cheat = sb_blind.execute(
        "xs = np.linspace(-1, 1, 16)\ngx, gy = np.meshgrid(xs, xs)\nprint(np.exp(-gx**2).mean())"
    )
    assert not res_cheat.ok
    assert res_cheat.status == "policy_violation"


def test_sandbox_scrubs_parent_api_keys_from_subprocess_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify subprocess worker receives scrubbed env without parent API secrets."""
    import subprocess as sp

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-do-not-leak")

    captured_envs: list[dict[str, str]] = []
    real_run = sp.run

    def spy_run(*args, **kwargs):
        if "env" in kwargs and isinstance(kwargs["env"], dict):
            captured_envs.append(dict(kwargs["env"]))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(sp, "run", spy_run)
    sb = SplatSandbox(_sample_scene(n=4, seed=13))
    res = sb.execute("print(len(splats['means']))")
    assert res.ok
    assert len(captured_envs) == 1
    assert "OPENAI_API_KEY" not in captured_envs[0]
    assert "ANTHROPIC_API_KEY" not in captured_envs[0]

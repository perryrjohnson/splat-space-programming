"""Red-team security tests and synthetic-2DGS scientific-integrity tests ($0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from splat_space.benchmarks import (
    apply_gauge_symmetry_transform,
    baseline_delete_first_k_pct,
    baseline_knn_color_outlier_prune,
    baseline_knn_color_repair,
    build_target_scene,
    inject_clean_control,
    inject_color_smear,
    inject_in_distribution_floaters,
    inject_semantic_intruder,
)
from splat_space.benchmarks.tasks import score_exp2_repair
from splat_space.gs2d import (
    SplatScene2D,
    compute_defect_recovery_metrics,
    compute_mse_reduction_ratio,
    compute_psnr,
    compute_splat_diff,
    render_2dgs,
)
from splat_space.sandbox import SandboxConfig, SplatSandbox
from splat_space.sandbox.policy import validate_code


def _sample_scene(n: int = 40, seed: int = 12) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.05, 0.12, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.55, 0.90, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.10, 0.85, size=(n, 3)).astype(np.float32),
        background=(0.3, 0.6, 0.3),
    )


@pytest.mark.parametrize(
    "exploit_code",
    [
        "import scipy\nscipy.optimize.minimize(lambda x: x**2, [1.0])\n",
        "import random\nprint(random._os.listdir('.'))\n",
        "import dataclasses\nprint(dataclasses.sys.path)\n",
        "import typing\nprint(typing.sys.modules)\n",
        "import json\njson.codecs.open('/etc/hosts')\n",
        "print(np.lib._npyio_impl.os.getcwd())\n",
        "splats['means'].tofile('/tmp/escape.bin')\n",
        "print(np.ctypeslib)\n",
        "from random import _os\nprint(_os.getcwd())\n",
    ],
)
def test_redteam_sandbox_blocks_all_discovered_escapes(exploit_code: str) -> None:
    scene = _sample_scene(n=8, seed=1)
    sb = SplatSandbox(scene, config=SandboxConfig(max_renders=0))
    res = sb.execute(exploit_code)
    assert not res.ok
    assert res.status in ("policy_violation", "runtime_error")
    assert not res.committed


def test_sandbox_allows_common_local_names_and_scrubs_tracebacks_and_tags(tmp_path: Path) -> None:
    scene = _sample_scene(n=8, seed=2)
    render_dir = tmp_path / "renders"
    sb = SplatSandbox(scene, config=SandboxConfig(max_renders=2), render_dir=render_dir)

    # Ordinary local variables named `vars` and `dir` should NOT trigger false-positive policy blocks
    ok_res = sb.execute(
        "vars = np.var(splats['means'], axis=0)\n"
        "dir = vars / (np.linalg.norm(vars) + 1e-6)\n"
        "print(round(float(dir[0]), 3))\n"
    )
    assert ok_res.ok

    # Path traversal in render `tag` is sanitized strictly inside `render_dir`
    _, rec = sb.render(tag="../../outside/evil/path")
    assert rec.image_path is not None
    assert Path(rec.image_path).parent == render_dir
    assert Path(rec.image_path).exists()

    # Traceback path scrubbing removes home directory path before returning to external APIs
    err_res = sb.execute("x = np.linalg.inv(np.zeros((2, 2)))")
    assert not err_res.ok
    assert err_res.error is not None
    home = str(Path.home())
    if home and home != "/":
        assert home not in err_res.error


def test_gs2d_v2_interleaved_defects_defeat_front_slicer_shortcut() -> None:
    clean = _sample_scene(n=80, seed=3)
    bm_hard = inject_in_distribution_floaters(clean, seed=11, severity="medium")
    # Defects must NOT all live in the contiguous prefix 0..K-1
    k = int(bm_hard.defect_mask.sum())
    assert not np.all(bm_hard.defect_mask[:k])

    # Naive front-10% deletion shortcut must fail badly
    sliced = baseline_delete_first_k_pct(bm_hard.corrupted_scene, frac=0.10)
    rec_slice = compute_defect_recovery_metrics(bm_hard.corrupted_scene, sliced, bm_hard.defect_mask)
    assert rec_slice.f1 < 0.55

    # Semantic intruder also defeats naive front-slicer and KNN color outlier filter
    bm_intr = inject_semantic_intruder(clean, seed=19, severity="medium")
    assert int(bm_intr.defect_mask.sum()) == 8
    assert not np.all(bm_intr.defect_mask[:8])
    knn_pruned = baseline_knn_color_outlier_prune(bm_intr.corrupted_scene)
    rec_knn = compute_defect_recovery_metrics(
        bm_intr.corrupted_scene, knn_pruned, bm_intr.defect_mask
    )
    assert rec_knn.recall < 0.75


def test_clean_control_and_inplace_color_smear_scoring() -> None:
    clean = _sample_scene(n=40, seed=4)
    bm_clean = inject_clean_control(clean, seed=1)
    assert int(bm_clean.defect_mask.sum()) == 0

    # Doing nothing on clean_control -> F1 = 1.0, mse_reduction_ratio = 1.0
    s_noop = score_exp2_repair(bm_clean, bm_clean.corrupted_scene, size=32)
    assert s_noop["defect_recovery"]["f1"] == 1.0
    assert s_noop["mse_reduction_ratio"] == 1.0

    # Damaging a clean scene -> F1 = 0.0
    damaged = clean.subset(np.arange(clean.n_splats) >= 3)
    s_dmg = score_exp2_repair(bm_clean, damaged, size=32)
    assert s_dmg["defect_recovery"]["f1"] == 0.0

    # On color_smear, deleting smeared splats instead of restoring colors gets F1 = 0.0
    bm_smear = inject_color_smear(clean, seed=5, severity="medium")
    deleted_smear = bm_smear.corrupted_scene.subset(~bm_smear.defect_mask)
    rec_del = compute_defect_recovery_metrics(
        bm_smear.corrupted_scene,
        deleted_smear,
        bm_smear.defect_mask,
        clean_scene=bm_smear.clean_scene,
    )
    assert rec_del.f1 == 0.0

    # Restoring true clean colors gets F1 = 1.0
    rec_true = compute_defect_recovery_metrics(
        bm_smear.corrupted_scene,
        bm_smear.clean_scene,
        bm_smear.defect_mask,
        clean_scene=bm_smear.clean_scene,
    )
    assert rec_true.f1 == 1.0

    # KNN color repair runs cleanly without changing splat count
    knn_rep = baseline_knn_color_repair(bm_smear.corrupted_scene)
    assert knn_rep.n_splats == bm_smear.corrupted_scene.n_splats


def test_gauge_symmetry_transform_is_pixel_identical() -> None:
    scene = _sample_scene(n=25, seed=6)
    transformed = apply_gauge_symmetry_transform(scene, seed=99)
    assert not np.allclose(scene.rotations, transformed.rotations)

    img_a = render_2dgs(scene, height=32, width=32)
    img_b = render_2dgs(transformed, height=32, width=32)
    assert float(np.max(np.abs(img_a - img_b))) < 1e-5
    assert compute_psnr(img_a, img_b) >= 99.0


def test_visible_region_masks_diff_and_self_render_block() -> None:
    # Visible post-occlusion masks must NOT overlap foreground occluders
    park = build_target_scene("park_river_map", height=48, width=48)
    assert not np.any(park.region_masks["river"] & park.region_masks["bridge"])
    stop = build_target_scene("stop_sign", height=48, width=48)
    assert not np.any(stop.region_masks["sign"] & stop.region_masks["white_details"])

    # Background edits are tracked by compute_splat_diff and MSE reduction behaves cleanly
    scene = _sample_scene(n=40, seed=8)
    bg_edited = scene.copy()
    bg_edited.background = (0.9, 0.9, 0.9)
    diff_bg = compute_splat_diff(scene, bg_edited)
    assert diff_bg.n_params_changed == 3
    assert compute_mse_reduction_ratio(0.04, 0.01) == pytest.approx(0.75)

    # validate_code blocks `np.indices` + `exp` when block_self_render=True
    r_ind = validate_code(
        "g = np.indices((32, 32))\nprint(np.exp(-g[0]).mean())", block_self_render=True
    )
    assert not r_ind.ok


def test_metrics_antigaming_and_order_sensitivity() -> None:
    clean = _sample_scene(n=40, seed=21)

    # 1. Additive defect RGB-nudge gaming must NOT score F1 > 0 (while localization_f1 == 1.0)
    hf = inject_in_distribution_floaters(clean, seed=22, severity="mild")
    nudged = hf.corrupted_scene.copy()
    nudged.colors[hf.defect_mask] = np.clip(nudged.colors[hf.defect_mask] + 0.02, 0.0, 1.0)
    m_nudge = compute_defect_recovery_metrics(
        hf.corrupted_scene, nudged, hf.defect_mask, clean_scene=hf.clean_scene
    )
    assert m_nudge.localization_f1 == pytest.approx(1.0)
    assert m_nudge.f1 == 0.0

    # Zeroing opacity on additive defects counts as valid removal
    invis = hf.corrupted_scene.copy()
    invis.opacities[hf.defect_mask] = 0.0
    m_invis = compute_defect_recovery_metrics(
        hf.corrupted_scene, invis, hf.defect_mask, clean_scene=hf.clean_scene
    )
    assert m_invis.f1 == pytest.approx(1.0)

    # 2. In-place color_smear opacity-zeroing loophole & tiny 16% nudge must BOTH fail validation
    cs = inject_color_smear(clean, seed=23, severity="medium")
    soft_del = cs.corrupted_scene.copy()
    soft_del.opacities[cs.defect_mask] = 0.0
    soft_del.colors[cs.defect_mask] = cs.clean_scene.colors[cs.defect_mask]
    m_soft = compute_defect_recovery_metrics(
        cs.corrupted_scene, soft_del, cs.defect_mask, clean_scene=cs.clean_scene
    )
    assert m_soft.f1 == 0.0

    tiny_nudge = cs.corrupted_scene.copy()
    tiny_nudge.colors[cs.defect_mask] = (
        0.84 * cs.corrupted_scene.colors[cs.defect_mask]
        + 0.16 * cs.clean_scene.colors[cs.defect_mask]
    )
    m_tiny = compute_defect_recovery_metrics(
        cs.corrupted_scene, tiny_nudge, cs.defect_mask, clean_scene=cs.clean_scene
    )
    assert m_tiny.f1 < 0.3

    # Genuine color restoration passes
    fixed = cs.corrupted_scene.copy()
    fixed.colors[cs.defect_mask] = cs.clean_scene.colors[cs.defect_mask]
    m_fixed = compute_defect_recovery_metrics(
        cs.corrupted_scene, fixed, cs.defect_mask, clean_scene=cs.clean_scene
    )
    assert m_fixed.f1 == pytest.approx(1.0)

    # 3. Clean control must be order-sensitive (permuting rows breaks front-to-back compositing)
    cc = inject_clean_control(clean, seed=24)
    permuted = cc.corrupted_scene.subset(np.arange(clean.n_splats)[::-1])
    m_perm = compute_defect_recovery_metrics(
        cc.corrupted_scene, permuted, cc.defect_mask, clean_scene=cc.clean_scene
    )
    assert m_perm.f1 == 0.0


def test_policy_blocks_arange_and_cumprod_self_render() -> None:
    r_arange = validate_code(
        "xs = np.arange(-1.0, 1.0, 0.05)\nval = np.exp(-xs**2)\nprint(val.mean())",
        block_self_render=True,
    )
    assert not r_arange.ok
    assert any(v.rule == "self_render_blocked" for v in r_arange.violations)

    r_cumprod = validate_code(
        "a = splats['opacities'] * np.exp(-0.5 * (splats['means'][:, 0] ** 2))\n"
        "t = np.cumprod(1.0 - a)\nprint(t[-1])",
        block_self_render=True,
    )
    assert not r_cumprod.ok
    assert any(v.rule == "self_render_blocked" for v in r_cumprod.violations)


def test_anthropic_native_tool_history_and_missing_image_error(tmp_path: Path) -> None:
    from splat_space.models.base import TurnObservation
    from splat_space.models.providers import AnthropicAdapter, _build_anthropic_messages

    # High effort auto-bumps max_tokens to 24576
    a_hi = AnthropicAdapter(model_id="claude-opus-5-5", reasoning_effort="high")
    assert a_hi.max_tokens == 24576
    assert a_hi.native_tool_history is True

    # Native tool_use / tool_result serialization with inline image + preserved assistant text
    png_path = tmp_path / "view.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    hist = [
        TurnObservation(turn_index=0, role="system", text="Inspect scene"),
        TurnObservation(
            turn_index=1,
            role="assistant",
            text="Tool call render_scene",
            tool_call_id="toolu_123",
            tool_name="render_scene",
            tool_args={"tag": "initial"},
            assistant_text="Let me inspect the scene visually first.",
        ),
        TurnObservation(
            turn_index=1,
            role="tool",
            text="Rendered view #1",
            image_path=str(png_path),
            tool_call_id="toolu_123",
            tool_name="render_scene",
        ),
    ]
    msgs = _build_anthropic_messages(hist, native_tool_history=True)
    assert len(msgs) == 3
    assert msgs[1]["role"] == "assistant"
    assert [b["type"] for b in msgs[1]["content"]] == ["text", "tool_use"]
    assert msgs[1]["content"][1]["id"] == "toolu_123"
    assert msgs[2]["role"] == "user"
    assert msgs[2]["content"][0]["type"] == "tool_result"
    assert msgs[2]["content"][0]["tool_use_id"] == "toolu_123"
    assert [c["type"] for c in msgs[2]["content"][0]["content"]] == ["text", "image"]

    # Missing image raises FileNotFoundError loudly instead of silently dropping
    bad_hist = [
        TurnObservation(
            turn_index=1,
            role="tool",
            text="Rendered",
            image_path=str(tmp_path / "does_not_exist.png"),
        )
    ]
    with pytest.raises(FileNotFoundError):
        _build_anthropic_messages(bad_hist, native_tool_history=True)


def test_placebo_scene_renders_mismatched_image_without_mutating_splats(tmp_path: Path) -> None:
    scene_a = _sample_scene(n=20, seed=1)
    scene_b = _sample_scene(n=20, seed=99)
    sb = SplatSandbox(
        scene_a,
        config=SandboxConfig(max_renders=2, render_height=32, render_width=32),
        render_dir=tmp_path / "renders",
        placebo_scene=scene_b,
    )
    img, rec = sb.render(tag="check")
    expected_b = render_2dgs(scene_b, height=32, width=32)
    expected_a = render_2dgs(scene_a, height=32, width=32)
    assert np.allclose(img, expected_b, atol=1e-6)
    assert not np.allclose(img, expected_a, atol=1e-2)
    assert rec.n_splats == scene_a.n_splats
    assert np.allclose(sb.scene.means, scene_a.means)

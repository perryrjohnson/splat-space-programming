"""Unit tests for 2DGS repair prompts/scorers, hard floaters, defect F1, and contact sheets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from splat_space.benchmarks import (
    baseline_combined_heuristic,
    baseline_oracle_defect_removal,
    inject_color_smear,
    inject_in_distribution_floaters,
)
from splat_space.benchmarks.tasks import (
    build_exp2_prompt,
    format_raw_splat_table,
    score_exp2_repair,
)
from splat_space.gs2d import (
    SplatScene2D,
    compute_defect_recovery_metrics,
    render_2dgs,
)
from splat_space.viz import make_error_heatmap, save_repair_contact_sheet


def _make_scene(n: int = 32, seed: int = 10) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.06, 0.14, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.55, 0.90, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.15, 0.85, size=(n, 3)).astype(np.float32),
        background=(0.3, 0.6, 0.3),
    )


def test_hard_in_distribution_floaters_evade_naive_heuristic() -> None:
    clean = _make_scene(n=50, seed=5)
    bm = inject_in_distribution_floaters(clean, seed=19, severity="medium")
    assert bm.defect_type == "hard_floaters"
    assert int(bm.defect_mask.sum()) == 12

    # Combined statistical heuristic should miss almost all in-distribution floaters
    heur = baseline_combined_heuristic(bm.corrupted_scene)
    rec = compute_defect_recovery_metrics(bm.corrupted_scene, heur, bm.defect_mask)
    assert rec.recall < 0.25

    # Oracle deletion achieves F1 = 1.0
    oracle = baseline_oracle_defect_removal(bm.corrupted_scene, bm.defect_mask)
    rec_oracle = compute_defect_recovery_metrics(bm.corrupted_scene, oracle, bm.defect_mask)
    assert rec_oracle.f1 == 1.0
    assert rec_oracle.precision == 1.0
    assert rec_oracle.recall == 1.0


def test_defect_recovery_metrics_work_for_inplace_color_repair() -> None:
    clean = _make_scene(n=30, seed=11)
    bm = inject_color_smear(clean, seed=3, severity="medium")

    # Restoring exact clean colors in-place (same splat count!) gives F1 = 1.0
    rec = compute_defect_recovery_metrics(bm.corrupted_scene, clean, bm.defect_mask)
    assert rec.f1 == 1.0

    # Doing nothing gives F1 = 0.0
    rec_noop = compute_defect_recovery_metrics(
        bm.corrupted_scene, bm.corrupted_scene, bm.defect_mask
    )
    assert rec_noop.f1 == 0.0


def test_repair_prompt_table_and_scorer() -> None:
    scene = _make_scene(n=10, seed=1)
    raw = format_raw_splat_table(scene, max_rows=4)
    assert "idx,x,y,sx,sy,theta,opacity,r,g,b" in raw
    assert "6 more rows omitted" in raw

    assert "Gradient descent" in build_exp2_prompt()
    bm = inject_in_distribution_floaters(scene, seed=2, severity="mild")
    s2 = score_exp2_repair(bm, bm.clean_scene, size=32)
    assert s2["defect_recovery"]["f1"] == 1.0
    assert s2["after_vs_clean_render"]["psnr"] == 100.0


def test_contact_sheet_and_error_heatmap(tmp_path: Path) -> None:
    scene = _make_scene(n=8, seed=2)
    img = render_2dgs(scene, height=32, width=32)
    noisy = np.clip(img + 0.15, 0.0, 1.0)

    heat = make_error_heatmap(img, noisy, gain=3.0)
    assert heat.shape == (32, 32, 3)
    assert float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0

    out = save_repair_contact_sheet(
        target_img=img,
        clean_fit_img=img,
        corrupted_img=noisy,
        heuristic_img=noisy,
        repaired_img=img,
        out_path=tmp_path / "sheet.png",
        title="Test Contact Sheet",
        scale=2,
    )
    assert out.exists()
    with Image.open(out) as im:
        assert im.mode == "RGB"
        assert im.width > 6 * 64
        assert im.height > 64

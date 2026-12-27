"""Unit tests for procedural benchmark scenes, defect injectors, and non-LLM baselines."""

from __future__ import annotations

import numpy as np
import pytest

from splat_space.benchmarks import (
    SCENE_NAMES,
    baseline_aspect_ratio_prune,
    baseline_importance_compress,
    baseline_oracle_defect_removal,
    build_all_target_scenes,
    build_target_scene,
    inject_color_smear,
    inject_floaters,
    inject_glare_needles,
    inject_mixed_artifacts,
    run_all_repair_baselines,
)
from splat_space.gs2d import SplatScene2D, compute_psnr, render_2dgs


def _make_clean_scene(n: int = 30, seed: int = 0) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.8, 0.8, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.05, 0.11, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.5, 0.9, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.1, 0.8, size=(n, 3)).astype(np.float32),
        background=(0.2, 0.4, 0.2),
    )


def test_all_target_scenes_build_valid_images_and_masks() -> None:
    scenes = build_all_target_scenes(height=48, width=48)
    assert tuple(scenes.keys()) == SCENE_NAMES
    for name, spec in scenes.items():
        assert spec.name == name
        assert spec.image.shape == (48, 48, 3)
        assert spec.image.dtype == np.float32
        assert float(spec.image.min()) >= 0.0
        assert float(spec.image.max()) <= 1.0
        assert len(spec.region_masks) > 0
        for mask in spec.region_masks.values():
            assert mask.shape == (48, 48)
            assert mask.dtype == bool
            assert int(mask.sum()) > 0

    with pytest.raises(KeyError):
        build_target_scene("nonexistent_scene")


@pytest.mark.parametrize(
    "injector",
    [inject_floaters, inject_glare_needles, inject_color_smear, inject_mixed_artifacts],
)
def test_defect_injectors_are_deterministic_and_degrade_quality(injector) -> None:
    clean = _make_clean_scene()
    bm1 = injector(clean, seed=77, severity="medium")
    bm2 = injector(clean, seed=77, severity="medium")
    bm_other = injector(clean, seed=78, severity="medium")

    np.testing.assert_allclose(bm1.corrupted_scene.to_array(), bm2.corrupted_scene.to_array())
    np.testing.assert_array_equal(bm1.defect_mask, bm2.defect_mask)
    assert not np.allclose(bm1.corrupted_scene.to_array(), bm_other.corrupted_scene.to_array())

    clean_img = render_2dgs(clean, height=32, width=32)
    bad_img = render_2dgs(bm1.corrupted_scene, height=32, width=32)
    assert compute_psnr(clean_img, bad_img) < 30.0
    assert int(bm1.defect_mask.sum()) > 0


def test_baselines_and_oracle_recovery() -> None:
    clean = _make_clean_scene(n=40)
    bm = inject_glare_needles(clean, seed=9, severity="medium")

    # Aspect-ratio baseline should clean glare needles dramatically
    repaired = baseline_aspect_ratio_prune(bm.corrupted_scene, max_aspect=6.0)
    clean_img = render_2dgs(clean, height=32, width=32)
    bad_img = render_2dgs(bm.corrupted_scene, height=32, width=32)
    rep_img = render_2dgs(repaired, height=32, width=32)
    assert compute_psnr(rep_img, clean_img) > compute_psnr(bad_img, clean_img) + 10.0

    # Deletion oracle must perfectly recover clean scene for injected defects
    oracle = baseline_oracle_defect_removal(bm.corrupted_scene, bm.defect_mask)
    np.testing.assert_allclose(oracle.to_array(), clean.to_array())

    # Full baseline sweep runs cleanly
    all_res = run_all_repair_baselines(bm, height=32, width=32)
    names = {r.name for r in all_res}
    assert {"noop_corrupted", "combined_heuristic", "oracle_delete_defects"}.issubset(names)
    oracle_res = next(r for r in all_res if r.name == "oracle_delete_defects")
    assert oracle_res.metrics_vs_clean_render.psnr == 100.0


def test_importance_compression_hits_exact_target_count() -> None:
    clean = _make_clean_scene(n=40)
    compressed = baseline_importance_compress(clean, target_count=10)
    assert compressed.n_splats == 10
    empty = baseline_importance_compress(clean, target_count=0)
    assert empty.n_splats == 0

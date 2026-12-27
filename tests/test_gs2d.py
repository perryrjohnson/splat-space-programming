"""Unit tests for the canonical 2DGS engine, renderer, analytic-gradient fitter, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from splat_space.gs2d.fitter import _forward_and_gradients, fit_2dgs
from splat_space.gs2d.metrics import (
    compute_image_metrics,
    compute_psnr,
    compute_splat_diff,
    compute_ssim,
)
from splat_space.gs2d.renderer import make_pixel_grid, render_2dgs
from splat_space.gs2d.scene import SplatScene2D


def _make_two_splat_scene() -> SplatScene2D:
    return SplatScene2D(
        means=np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        scales=np.array([[0.25, 0.25], [0.35, 0.35]], dtype=np.float32),
        rotations=np.array([0.0, 0.4], dtype=np.float32),
        opacities=np.array([0.95, 0.95], dtype=np.float32),
        colors=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        background=(1.0, 1.0, 1.0),
    )


def test_scene_validation_rejects_bad_inputs() -> None:
    base = _make_two_splat_scene()
    with pytest.raises(ValueError, match="strictly positive"):
        SplatScene2D(
            means=base.means,
            scales=np.array([[0.0, 0.1], [0.1, 0.1]], dtype=np.float32),
            rotations=base.rotations,
            opacities=base.opacities,
            colors=base.colors,
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad_means = base.means.copy()
        bad_means[0, 0] = np.nan
        SplatScene2D(
            means=bad_means,
            scales=base.scales,
            rotations=base.rotations,
            opacities=base.opacities,
            colors=base.colors,
        )
    with pytest.raises(ValueError, match="opacities"):
        SplatScene2D(
            means=base.means,
            scales=base.scales,
            rotations=base.rotations,
            opacities=np.array([1.2, 0.5], dtype=np.float32),
            colors=base.colors,
        )
    with pytest.raises(ValueError, match="colors"):
        SplatScene2D(
            means=base.means,
            scales=base.scales,
            rotations=base.rotations,
            opacities=base.opacities,
            colors=np.array([[-0.1, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        )


def test_scene_roundtrip_array_dict_and_npz(tmp_path: Path) -> None:
    scene = _make_two_splat_scene()
    rebuilt_arr = SplatScene2D.from_array(scene.to_array(), background=scene.background)
    np.testing.assert_allclose(scene.to_array(), rebuilt_arr.to_array())

    rebuilt_dict = SplatScene2D.from_dict(scene.to_dict())
    np.testing.assert_allclose(scene.to_array(), rebuilt_dict.to_array())

    npz_path = scene.save_npz(tmp_path / "scene.npz")
    rebuilt_npz = SplatScene2D.load_npz(npz_path)
    np.testing.assert_allclose(scene.to_array(), rebuilt_npz.to_array())
    assert rebuilt_npz.background == scene.background


def test_renderer_empty_scene_and_occlusion_order() -> None:
    empty = SplatScene2D.empty(background=(0.2, 0.4, 0.6))
    img_empty = render_2dgs(empty, height=16, width=16)
    np.testing.assert_allclose(img_empty, np.broadcast_to([0.2, 0.4, 0.6], (16, 16, 3)), atol=1e-6)

    # Index 0 (red) is in front of index 1 (blue), so center pixel must be predominantly red
    scene = _make_two_splat_scene()
    img = render_2dgs(scene, height=32, width=32)
    center = img[16, 16]
    assert center[0] > 0.85
    assert center[2] < 0.15

    # Chunk-size invariance
    img_chunk1 = render_2dgs(scene, height=32, width=32, chunk_size=1)
    np.testing.assert_allclose(img, img_chunk1, atol=1e-6)


def test_analytic_gradients_match_finite_differences() -> None:
    """Verify every analytic partial derivative in the offline fitter against central differences."""
    rng = np.random.default_rng(7)
    n = 5
    h, w = 12, 12
    gx, gy = make_pixel_grid(h, w)
    px = gx.reshape(-1).astype(np.float64)
    py = gy.reshape(-1).astype(np.float64)
    target = rng.uniform(0.0, 1.0, size=(h * w, 3))
    bg = np.array([0.25, 0.5, 0.75], dtype=np.float64)

    state = {
        "means": rng.uniform(-0.6, 0.6, size=(n, 2)),
        "scales": rng.uniform(0.12, 0.35, size=(n, 2)),
        "rotations": rng.uniform(-1.2, 1.2, size=(n,)),
        "opacities": rng.uniform(0.2, 0.8, size=(n,)),
        "colors": rng.uniform(0.1, 0.9, size=(n, 3)),
    }
    _, analytic = _forward_and_gradients(
        means=state["means"],
        scales=state["scales"],
        rotations=state["rotations"],
        opacities=state["opacities"],
        colors=state["colors"],
        px=px,
        py=py,
        target_flat=target,
        bg=bg,
    )

    eps = 1e-6
    for key in ("means", "scales", "rotations", "opacities", "colors"):
        num_grad = np.zeros_like(state[key])
        flat_view = state[key].reshape(-1)
        num_flat = num_grad.reshape(-1)
        for i in range(flat_view.size):
            orig = flat_view[i]
            flat_view[i] = orig + eps
            loss_plus, _ = _forward_and_gradients(
                means=state["means"],
                scales=state["scales"],
                rotations=state["rotations"],
                opacities=state["opacities"],
                colors=state["colors"],
                px=px,
                py=py,
                target_flat=target,
                bg=bg,
            )
            flat_view[i] = orig - eps
            loss_minus, _ = _forward_and_gradients(
                means=state["means"],
                scales=state["scales"],
                rotations=state["rotations"],
                opacities=state["opacities"],
                colors=state["colors"],
                px=px,
                py=py,
                target_flat=target,
                bg=bg,
            )
            flat_view[i] = orig
            num_flat[i] = (loss_plus - loss_minus) / (2.0 * eps)

        np.testing.assert_allclose(analytic[key], num_grad, rtol=1e-4, atol=1e-6)


def test_fit_2dgs_reduces_loss_and_is_deterministic() -> None:
    gx, gy = make_pixel_grid(24, 24)
    target = np.ones((24, 24, 3), dtype=np.float32)
    circle = (gx**2 + gy**2) < 0.35**2
    target[circle] = np.array([0.85, 0.15, 0.2], dtype=np.float32)

    res1 = fit_2dgs(target, n_splats=12, steps=60, seed=123, background=(1.0, 1.0, 1.0))
    res2 = fit_2dgs(target, n_splats=12, steps=60, seed=123, background=(1.0, 1.0, 1.0))

    assert res1.loss_history[-1] < res1.loss_history[0]
    assert res1.final_psnr > 18.0
    np.testing.assert_allclose(res1.scene.to_array(), res2.scene.to_array())


def test_metrics_and_splat_diff_accounting() -> None:
    scene = _make_two_splat_scene()
    img = render_2dgs(scene, height=24, width=24)
    identical = compute_image_metrics(img, img)
    assert identical.psnr == 100.0
    assert identical.ssim == pytest.approx(1.0, abs=1e-6)

    noisy = np.clip(img + 0.1, 0.0, 1.0)
    assert compute_psnr(img, noisy) < 30.0
    assert compute_ssim(img, noisy) < 1.0

    # In-place modification of exactly 1 parameter out of 18
    edited = scene.copy()
    edited.colors[0, 0] = 0.5
    diff_inplace = compute_splat_diff(scene, edited)
    assert diff_inplace.n_params_changed == 1
    assert diff_inplace.n_added == 0
    assert diff_inplace.n_removed == 0
    assert diff_inplace.pct_params_changed == pytest.approx(100.0 / 18.0)

    # Deletion of 1 splat out of 2
    pruned = scene.subset(np.array([False, True]))
    diff_pruned = compute_splat_diff(scene, pruned)
    assert diff_pruned.n_before == 2
    assert diff_pruned.n_after == 1
    assert diff_pruned.n_removed == 1
    assert diff_pruned.n_added == 0
    assert diff_pruned.n_params_changed == 9

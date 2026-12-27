"""Offline analytic-gradient Adam fitter for constructing benchmark 2DGS scenes.

IMPORTANT: This module is strictly for offline dataset generation and gradient
baselines. It is NEVER imported inside the gradient-free LLM sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs2d.renderer import make_pixel_grid
from splat_space.gs2d.scene import SplatScene2D

_MAX_ALPHA = 0.995
_MIN_SCALE = 0.008
_MAX_SCALE = 1.2


@dataclass(frozen=True)
class FitResult:
    """Result of offline gradient-based 2DGS fitting."""

    scene: SplatScene2D
    final_mse: float
    final_psnr: float
    loss_history: list[float]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def _forward_and_gradients(
    means: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    opacities: np.ndarray,
    colors: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    target_flat: np.ndarray,
    bg: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """Compute exact MSE loss and analytic gradients w.r.t. constrained splat parameters."""
    n = means.shape[0]
    n_pixels = px.shape[0]

    mx = means[:, 0:1]
    my = means[:, 1:2]
    sx = scales[:, 0:1]
    sy = scales[:, 1:2]
    theta = rotations[:, None]
    alpha = opacities[:, None]

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    dx = px[None, :] - mx  # (N, P)
    dy = py[None, :] - my

    u = cos_t * dx + sin_t * dy
    v = -sin_t * dx + cos_t * dy
    inv_sx2 = 1.0 / (sx * sx)
    inv_sy2 = 1.0 / (sy * sy)
    q = 0.5 * (u * u * inv_sx2 + v * v * inv_sy2)
    gauss = np.exp(-np.minimum(q, 50.0))  # (N, P)
    weights = alpha * gauss  # strictly < 1 since alpha <= _MAX_ALPHA

    one_minus_w = 1.0 - weights
    cum = np.cumprod(one_minus_w, axis=0)
    trans = np.empty_like(cum)
    trans[0] = 1.0
    if n > 1:
        trans[1:] = cum[:-1]

    contrib = trans * weights  # (N, P)
    pred = contrib.T @ colors + cum[-1][:, None] * bg[None, :]  # (P, 3)

    diff = pred - target_flat
    mse = float(np.mean(diff * diff))
    grad_pred = (2.0 / (3.0 * n_pixels)) * diff  # (P, 3)

    # Exact backward scan for front-to-back alpha compositing
    grad_colors = contrib @ grad_pred  # (N, 3)
    grad_w = np.empty_like(weights)
    c_after = np.broadcast_to(bg[None, :], (n_pixels, 3)).copy()
    for i in range(n - 1, -1, -1):
        delta_c = colors[i][None, :] - c_after  # (P, 3)
        grad_w[i] = trans[i] * np.sum(grad_pred * delta_c, axis=1)
        wi = weights[i][:, None]
        c_after = wi * colors[i][None, :] + (1.0 - wi) * c_after

    grad_opacities = np.sum(grad_w * gauss, axis=1)

    # Zero out gradient where q was clipped
    active = (q < 50.0).astype(np.float64)
    grad_q = -grad_w * weights * active
    grad_u = grad_q * u * inv_sx2
    grad_v = grad_q * v * inv_sy2

    grad_sx = np.sum(grad_q * (-(u * u) / (sx * sx * sx)), axis=1)
    grad_sy = np.sum(grad_q * (-(v * v) / (sy * sy * sy)), axis=1)
    grad_rot = np.sum(grad_u * v - grad_v * u, axis=1)
    grad_mx = np.sum(-grad_u * cos_t + grad_v * sin_t, axis=1)
    grad_my = np.sum(-grad_u * sin_t - grad_v * cos_t, axis=1)

    grads = {
        "means": np.stack([grad_mx, grad_my], axis=1),
        "scales": np.stack([grad_sx, grad_sy], axis=1),
        "rotations": grad_rot,
        "opacities": grad_opacities,
        "colors": grad_colors,
    }
    return mse, grads


def fit_2dgs(
    target_image: np.ndarray,
    n_splats: int = 80,
    steps: int = 250,
    lr: float = 0.04,
    seed: int = 42,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    batch_pixels: int | None = None,
) -> FitResult:
    """Fit a 2DGS scene to a target (H, W, 3) float image in [0, 1] using Adam."""
    target = np.asarray(target_image, dtype=np.float64)
    if target.ndim != 3 or target.shape[2] != 3:
        raise ValueError(f"target_image must have shape (H, W, 3), got {target.shape}")
    height, width, _ = target.shape
    rng = np.random.default_rng(seed)

    grid_x, grid_y = make_pixel_grid(height, width)
    px = grid_x.reshape(-1).astype(np.float64)
    py = grid_y.reshape(-1).astype(np.float64)
    target_flat = target.reshape(-1, 3)
    bg = np.asarray(background, dtype=np.float64)

    # Smart initialization: sample pixel positions weighted by difference from background
    bg_diff = np.linalg.norm(target_flat - bg[None, :], axis=1) + 0.05
    probs = bg_diff / bg_diff.sum()
    chosen = rng.choice(len(px), size=n_splats, replace=True, p=probs)

    means = np.stack([px[chosen], py[chosen]], axis=1) + rng.normal(0.0, 0.02, size=(n_splats, 2))
    means = np.clip(means, -0.98, 0.98)

    init_scale = float(np.clip(1.6 / np.sqrt(max(n_splats, 1)), 0.03, 0.25))
    raw_scales = np.log(np.full((n_splats, 2), init_scale, dtype=np.float64))
    rotations = rng.uniform(-np.pi / 2.0, np.pi / 2.0, size=(n_splats,))
    raw_opacities = _logit(np.full((n_splats,), 0.65, dtype=np.float64))
    raw_colors = _logit(np.clip(target_flat[chosen], 0.02, 0.98))

    params: dict[str, np.ndarray] = {
        "means": means,
        "raw_scales": raw_scales,
        "rotations": rotations,
        "raw_opacities": raw_opacities,
        "raw_colors": raw_colors,
    }
    lr_mult = {
        "means": 0.4,
        "raw_scales": 1.0,
        "rotations": 1.0,
        "raw_opacities": 1.5,
        "raw_colors": 1.5,
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_total_pixels = len(px)
    use_batch = batch_pixels is not None and 0 < int(batch_pixels) < n_total_pixels

    loss_history: list[float] = []
    for step_idx in range(1, steps + 1):
        scales = np.clip(np.exp(np.clip(params["raw_scales"], -6.0, 1.0)), _MIN_SCALE, _MAX_SCALE)
        sig_op = _sigmoid(params["raw_opacities"])
        opacities = _MAX_ALPHA * sig_op
        colors = _sigmoid(params["raw_colors"])

        if use_batch:
            assert batch_pixels is not None
            idx_p = rng.integers(0, n_total_pixels, size=int(batch_pixels))
            px_b, py_b, tgt_b = px[idx_p], py[idx_p], target_flat[idx_p]
        else:
            px_b, py_b, tgt_b = px, py, target_flat

        mse, grads = _forward_and_gradients(
            means=params["means"],
            scales=scales,
            rotations=params["rotations"],
            opacities=opacities,
            colors=colors,
            px=px_b,
            py=py_b,
            target_flat=tgt_b,
            bg=bg,
        )
        loss_history.append(mse)

        # Chain rule to unconstrained latent variables; only block gradients pushing further past bounds.
        at_lo = (scales <= _MIN_SCALE) & (grads["scales"] > 0.0)
        at_hi = (scales >= _MAX_SCALE) & (grads["scales"] < 0.0)
        scale_mask = (~(at_lo | at_hi)).astype(np.float64)
        latent_grads = {
            "means": grads["means"],
            "raw_scales": grads["scales"] * scales * scale_mask,
            "rotations": grads["rotations"],
            "raw_opacities": grads["opacities"] * _MAX_ALPHA * sig_op * (1.0 - sig_op),
            "raw_colors": grads["colors"] * colors * (1.0 - colors),
        }

        # Cosine-decayed Adam step
        decay = 0.5 * (1.0 + np.cos(np.pi * (step_idx - 1) / max(steps, 1)))
        step_lr = lr * (0.15 + 0.85 * decay)

        bc1 = 1.0 - beta1**step_idx
        bc2 = 1.0 - beta2**step_idx
        for key in params:
            g = latent_grads[key]
            m[key] = beta1 * m[key] + (1.0 - beta1) * g
            v_adam[key] = beta2 * v_adam[key] + (1.0 - beta2) * (g * g)
            m_hat = m[key] / bc1
            v_hat = v_adam[key] / bc2
            params[key] -= (step_lr * lr_mult[key]) * m_hat / (np.sqrt(v_hat) + eps)

        params["means"] = np.clip(params["means"], -1.15, 1.15)
        params["raw_scales"] = np.clip(params["raw_scales"], np.log(_MIN_SCALE), np.log(_MAX_SCALE))
        params["rotations"] = ((params["rotations"] + np.pi) % (2.0 * np.pi)) - np.pi

    final_scales = np.clip(np.exp(params["raw_scales"]), _MIN_SCALE, _MAX_SCALE)
    final_opacities = _MAX_ALPHA * _sigmoid(params["raw_opacities"])
    final_colors = _sigmoid(params["raw_colors"])

    scene = SplatScene2D(
        means=params["means"].astype(np.float32),
        scales=final_scales.astype(np.float32),
        rotations=params["rotations"].astype(np.float32),
        opacities=final_opacities.astype(np.float32),
        colors=final_colors.astype(np.float32),
        background=background,
    )
    from splat_space.gs2d.renderer import render_2dgs

    rendered = render_2dgs(scene, height=height, width=width)
    final_mse = float(np.mean((rendered - target.astype(np.float32)) ** 2))
    final_psnr = compute_psnr(rendered, target.astype(np.float32))
    return FitResult(
        scene=scene,
        final_mse=final_mse,
        final_psnr=final_psnr,
        loss_history=loss_history,
    )

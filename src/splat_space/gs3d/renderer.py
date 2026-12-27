"""Exact deterministic EWA 3D-to-2D pinhole Gaussian Splatting renderer & 3D density evaluator.

Implements standard Zwicker/Kerbl et al. EWA splatting in pure vectorized NumPy:
- Right-handed Z-up world coordinates -> pinhole camera (+X right, +Y down, +Z forward)
- 3D covariance Sigma_W = R(q) diag(s^2) R(q)^T projected via perspective Jacobian J
- Low-pass anti-aliasing filter (+0.3 px^2 I_2)
- Strict camera-space Z-sorting front-to-back (makes 2D front-layer stickers physically impossible!)
- Bounding-box localized per-splat alpha compositing (~20-40 ms per 192x192 frame on CPU)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from splat_space.gs3d.scene import SplatScene3D, compute_covariances_3d, quat_to_rotmat


@dataclass(frozen=True)
class Camera3D:
    """Pinhole 3D camera in right-handed Z-up world coordinates."""

    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float] = (0.0, 0.0, 0.25)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_y_deg: float = 45.0
    width: int = 192
    height: int = 192

    def view_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(R_cam (3,3), t_cam (3,))` mapping world `p_w` to camera `p_c = R_cam @ p_w + t_cam`."""
        eye = np.asarray(self.eye, dtype=np.float64)
        target = np.asarray(self.target, dtype=np.float64)
        up_hint = np.asarray(self.up, dtype=np.float64)

        forward = target - eye
        f_norm = float(np.linalg.norm(forward))
        if f_norm < 1e-8:
            raise ValueError(f"Camera '{self.name}' eye and target coincide")
        forward = forward / f_norm

        right = np.cross(forward, up_hint)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            # Degenerate up vector (e.g., straight top-down); fall back to +Y north = image up
            right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            # Secondary fallback if forward is also collinear with +/-Y
            right = np.cross(forward, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            r_norm = float(np.linalg.norm(right))
        right = right / r_norm
        down = np.cross(forward, right)

        r_cam = np.stack([right, down, forward], axis=0)  # (3, 3), det = +1
        t_cam = -(r_cam @ eye)
        return r_cam.astype(np.float32), t_cam.astype(np.float32)

    def intrinsics(self) -> tuple[float, float, float, float]:
        """Return `(fx, fy, cx, cy)` in pixel coordinates."""
        fy = 0.5 * self.height / math.tan(0.5 * math.radians(self.fov_y_deg))
        fx = fy
        cx = 0.5 * self.width
        cy = 0.5 * self.height
        return float(fx), float(fy), float(cx), float(cy)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "eye": list(self.eye),
            "target": list(self.target),
            "up": list(self.up),
            "fov_y_deg": self.fov_y_deg,
            "width": self.width,
            "height": self.height,
        }


def make_agent_cameras(size: int = 192) -> dict[str, Camera3D]:
    """Five canonical agent-selectable inspection cameras (multi-view active sensing)."""
    cams = [
        Camera3D("iso_se", eye=(1.85, -1.85, 1.45), target=(0.0, 0.0, 0.22), width=size, height=size),
        Camera3D("iso_nw", eye=(-1.85, 1.85, 1.45), target=(0.0, 0.0, 0.22), width=size, height=size),
        Camera3D("front", eye=(0.0, -2.40, 0.72), target=(0.0, 0.0, 0.25), width=size, height=size),
        Camera3D("side_e", eye=(2.40, 0.0, 0.72), target=(0.0, 0.0, 0.25), width=size, height=size),
        Camera3D("top_down", eye=(0.0, 0.0, 3.10), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), width=size, height=size),
    ]
    return {c.name: c for c in cams}


def make_grading_cameras(size: int = 192) -> tuple[Camera3D, ...]:
    """Six held-out 360-degree orbit cameras used strictly for independent multi-view grading.

    Deliberately distinct azimuth/elevation angles from AGENT_CAMERAS so any view-specific
    cheat or single-view decal immediately breaks across held-out orbit views.
    """
    specs = [
        ("orbit_e", (2.35, 0.25, 0.65), (0.0, 0.0, 0.24)),
        ("orbit_w", (-2.35, -0.25, 0.65), (0.0, 0.0, 0.24)),
        ("orbit_nw", (-1.75, 1.65, 1.15), (0.0, 0.0, 0.22)),
        ("orbit_se", (1.75, -1.65, 1.15), (0.0, 0.0, 0.22)),
        ("orbit_s_low", (0.45, -2.35, 0.48), (0.0, 0.0, 0.25)),
        ("orbit_n_low", (-0.45, 2.35, 0.48), (0.0, 0.0, 0.25)),
    ]
    return tuple(Camera3D(name, eye=e, target=t, width=size, height=size) for name, e, t in specs)


def render_3dgs(
    scene: SplatScene3D,
    camera: Camera3D,
    *,
    near_clip: float = 0.15,
    low_pass_var: float = 0.30,
    alpha_cutoff: float = 1.0 / 255.0,
) -> np.ndarray:
    """Render `scene` from `camera` via exact EWA 3D-to-2D Gaussian Splatting.

    Returns float32 RGB image of shape `(camera.height, camera.width, 3)` in `[0, 1]`.
    """
    h, w = camera.height, camera.width
    bg = np.asarray(scene.background, dtype=np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    trans = np.ones((h, w), dtype=np.float32)

    if scene.n_splats == 0:
        return np.broadcast_to(bg, (h, w, 3)).copy()

    r_cam, t_cam = camera.view_matrix()
    fx, fy, cx, cy = camera.intrinsics()

    # Transform means to camera space: p_c = R_cam @ mu + t_cam
    p_c = scene.means @ r_cam.T + t_cam[None, :]  # (N, 3)
    z_c = p_c[:, 2]
    vis_mask = (z_c > near_clip) & (scene.opacities > alpha_cutoff)
    if not np.any(vis_mask):
        return np.broadcast_to(bg, (h, w, 3)).copy()

    vis_idx = np.where(vis_mask)[0]
    p_v = p_c[vis_idx]
    z_v = p_v[:, 2]

    # Exact camera-space front-to-back depth sort!
    sort_order = np.argsort(z_v, kind="mergesort")
    vis_idx = vis_idx[sort_order]
    p_v = p_v[sort_order]
    x_v, y_v, z_v = p_v[:, 0], p_v[:, 1], p_v[:, 2]

    # Screen-space centers (pixel coords)
    u_v = fx * (x_v / z_v) + cx
    v_v = fy * (y_v / z_v) + cy

    # 3D world covariance -> camera space -> EWA 2D covariance
    sig_w = compute_covariances_3d(scene.scales[vis_idx], scene.quats[vis_idx])  # (M, 3, 3)
    sig_c = np.einsum("ij,njk,lk->nil", r_cam, sig_w, r_cam)  # R_cam @ Sigma_W @ R_cam^T

    # Clamp x_v/z_v and y_v/z_v slightly beyond frustum (standard Kerbl et al. EWA stability)
    lim_x = 1.3 * (0.5 * w / fx)
    lim_y = 1.3 * (0.5 * h / fy)
    tx = np.clip(x_v / z_v, -lim_x, lim_x) * z_v
    ty = np.clip(y_v / z_v, -lim_y, lim_y) * z_v
    inv_z = 1.0 / z_v
    inv_z2 = inv_z * inv_z

    # Jacobian J (M, 2, 3)
    m = len(vis_idx)
    j_mat = np.zeros((m, 2, 3), dtype=np.float32)
    j_mat[:, 0, 0] = fx * inv_z
    j_mat[:, 0, 2] = -fx * tx * inv_z2
    j_mat[:, 1, 1] = fy * inv_z
    j_mat[:, 1, 2] = -fy * ty * inv_z2

    sig_2d = np.einsum("nij,njk,nlk->nil", j_mat, sig_c, j_mat)  # (M, 2, 2)
    a = sig_2d[:, 0, 0] + low_pass_var
    b = sig_2d[:, 0, 1]
    c = sig_2d[:, 1, 1] + low_pass_var

    det = a * c - b * b
    valid_det = det > 1e-8
    inv_det = np.where(valid_det, 1.0 / np.maximum(det, 1e-8), 0.0)
    conic_a = c * inv_det
    conic_b = -b * inv_det
    conic_c = a * inv_det

    # Conservative 3-sigma pixel radius from max eigenvalue of Sigma_2D
    mid = 0.5 * (a + c)
    disc = np.sqrt(np.maximum(0.0, (0.5 * (a - c)) ** 2 + b * b))
    lam_max = np.maximum(mid + disc, 1e-4)
    rad = np.ceil(3.0 * np.sqrt(lam_max)).astype(np.int32)

    # Vectorized screen-space bounding boxes & frustum culling before Python loop
    x0_all = np.maximum(0, np.floor(u_v).astype(np.int32) - rad)
    x1_all = np.minimum(w, np.ceil(u_v).astype(np.int32) + rad + 1)
    y0_all = np.maximum(0, np.floor(v_v).astype(np.int32) - rad)
    y1_all = np.minimum(h, np.ceil(v_v).astype(np.int32) + rad + 1)
    on_screen = valid_det & (x0_all < x1_all) & (y0_all < y1_all)
    if not np.any(on_screen):
        return np.broadcast_to(bg, (h, w, 3)).copy()

    ops_l = scene.opacities[vis_idx][on_screen].tolist()
    cols_s = scene.colors[vis_idx][on_screen]
    u_l = u_v[on_screen].tolist()
    v_l = v_v[on_screen].tolist()
    ca_l = conic_a[on_screen].tolist()
    cb_l = conic_b[on_screen].tolist()
    cc_l = conic_c[on_screen].tolist()
    x0_l = x0_all[on_screen].tolist()
    x1_l = x1_all[on_screen].tolist()
    y0_l = y0_all[on_screen].tolist()
    y1_l = y1_all[on_screen].tolist()

    xs_grid = np.arange(w, dtype=np.float32) + 0.5
    ys_grid = np.arange(h, dtype=np.float32) + 0.5

    # Bounding-box localized front-to-back compositing
    for i in range(len(ops_l)):
        x0 = x0_l[i]
        x1 = x1_l[i]
        y0 = y0_l[i]
        y1 = y1_l[i]

        t_patch = trans[y0:y1, x0:x1]
        if float(t_patch.max()) < 1e-3:
            continue

        dx = xs_grid[x0:x1] - u_l[i]  # (pw,)
        dy = ys_grid[y0:y1] - v_l[i]  # (ph,)
        ca = ca_l[i]
        cb = cb_l[i]
        cc = cc_l[i]
        power = 0.5 * (
            ca * (dx[None, :] * dx[None, :])
            + (2.0 * cb) * (dy[:, None] * dx[None, :])
            + cc * (dy[:, None] * dy[:, None])
        )
        alpha = ops_l[i] * np.exp(-np.minimum(power, 30.0))
        alpha = np.where(alpha >= alpha_cutoff, np.minimum(alpha, 0.99), 0.0)
        weight = t_patch * alpha
        img[y0:y1, x0:x1] += weight[..., None] * cols_s[i]
        trans[y0:y1, x0:x1] = t_patch * (1.0 - alpha)

    img += trans[..., None] * bg[None, None, :]
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def eval_density_field_3d(
    scene: SplatScene3D,
    points_xyz: np.ndarray,
    *,
    splat_mask: np.ndarray | None = None,
    sigma_cutoff: float = 3.0,
) -> np.ndarray:
    """Evaluate volumetric 3D Gaussian occupancy `1 - prod(1 - alpha_i(p))` at `(P, 3)` points.

    Used independently by synthetic-3D scorers for 3D voxel A* pathfinding and 3D collision checks
    (completely immune to 2D camera tricks or front-layer stickers).
    """
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if scene.n_splats == 0 or len(pts) == 0:
        return np.zeros(len(pts), dtype=np.float32)

    idx = np.where(splat_mask)[0] if splat_mask is not None else np.arange(scene.n_splats)
    if len(idx) == 0:
        return np.zeros(len(pts), dtype=np.float32)

    means = scene.means[idx]
    scales = scene.scales[idx]
    rots = quat_to_rotmat(scene.quats[idx])  # (K, 3, 3)
    ops = scene.opacities[idx]
    max_rad = sigma_cutoff * np.max(scales, axis=1)

    trans = np.ones(len(pts), dtype=np.float32)
    cut2 = float(sigma_cutoff * sigma_cutoff)
    for k in range(len(idx)):
        diff = pts - means[k][None, :]
        # Fast coarse AABB cull before local-frame Mahalanobis evaluation
        r_k = float(max_rad[k])
        near = (
            (np.abs(diff[:, 0]) <= r_k)
            & (np.abs(diff[:, 1]) <= r_k)
            & (np.abs(diff[:, 2]) <= r_k)
        )
        if not np.any(near):
            continue
        local = diff[near] @ rots[k]  # R^T @ (p - mu)
        d2 = np.sum((local / scales[k][None, :]) ** 2, axis=1)
        inside = d2 <= cut2
        if not np.any(inside):
            continue
        near_idx = np.where(near)[0][inside]
        alpha = float(ops[k]) * np.exp(-0.5 * d2[inside])
        trans[near_idx] *= 1.0 - np.clip(alpha, 0.0, 0.999)

    return (1.0 - trans).astype(np.float32)


def save_render_3d(scene: SplatScene3D, camera: Camera3D, out_path: str | Path) -> Path:
    img = render_3dgs(scene, camera)
    u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGB").save(dest)
    return dest


def save_multiview_sheet(
    panels: Sequence[tuple[str, np.ndarray]],
    out_path: str | Path,
    *,
    title: str | None = None,
    cols: int = 3,
    padding: int = 8,
) -> Path:
    """Save a crisp dark-framed multi-view 3DGS grid contact sheet."""
    pil_panels: list[tuple[str, Image.Image]] = []
    for label, img in panels:
        u8 = np.clip(np.rint(np.asarray(img, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
        pil_panels.append((label, Image.fromarray(u8, mode="RGB")))

    pw = max(im.width for _, im in pil_panels)
    ph = max(im.height for _, im in pil_panels)
    n = len(pil_panels)
    n_cols = min(cols, n)
    n_rows = math.ceil(n / n_cols)
    title_h = 26 if title else 0
    label_h = 20

    total_w = padding + n_cols * (pw + padding)
    total_h = title_h + padding + n_rows * (label_h + ph + padding)

    canvas = Image.new("RGB", (total_w, total_h), color=(22, 24, 29))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((padding, 6), title, fill=(242, 244, 248))

    for idx, (label, im) in enumerate(pil_panels):
        r = idx // n_cols
        c = idx % n_cols
        x = padding + c * (pw + padding)
        y_lbl = title_h + padding + r * (label_h + ph + padding)
        draw.text((x, y_lbl + 2), label, fill=(208, 213, 224))
        canvas.paste(im, (x, y_lbl + label_h))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest

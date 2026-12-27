"""Crisp PIL-based side-by-side contact sheets and error heatmaps for visual inspection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_error_heatmap(
    img_a: np.ndarray,
    img_b: np.ndarray,
    gain: float = 3.0,
) -> np.ndarray:
    """Compute a high-contrast RGB absolute-error heatmap in [0, 1]."""
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} vs {b.shape}")
    err = np.mean(np.abs(a - b), axis=-1) if a.ndim == 3 else np.abs(a - b)
    t = np.clip(err * gain, 0.0, 1.0)

    # Inferno-inspired 4-stop colormap: dark navy -> crimson -> orange -> bright yellow
    r = np.clip(1.6 * t, 0.0, 1.0)
    g = np.clip(1.8 * (t - 0.35), 0.0, 1.0)
    bl = np.clip(0.25 + 0.55 * np.sin(np.pi * t) - 0.5 * np.maximum(t - 0.5, 0.0), 0.0, 1.0)
    return np.stack([r, g, bl], axis=-1).astype(np.float32)


def _to_pil_rgb(img: np.ndarray) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def save_contact_sheet(
    panels: Sequence[tuple[str, np.ndarray]],
    out_path: str | Path,
    *,
    title: str | None = None,
    scale: int = 3,
    padding: int = 10,
) -> Path:
    """Save a labeled horizontal contact sheet of RGB float images."""
    if not panels:
        raise ValueError("panels must be non-empty")

    pil_panels = []
    for label, img in panels:
        im = _to_pil_rgb(img)
        if scale > 1:
            im = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
        pil_panels.append((label, im))

    panel_w = max(im.width for _, im in pil_panels)
    panel_h = max(im.height for _, im in pil_panels)
    title_h = 26 if title else 0
    label_h = 22

    total_w = padding + len(pil_panels) * (panel_w + padding)
    total_h = title_h + padding + label_h + panel_h + padding

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 26, 32))
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((padding, 6), title, fill=(240, 242, 246))

    y_label = title_h + padding
    y_img = y_label + label_h
    for idx, (label, im) in enumerate(pil_panels):
        x = padding + idx * (panel_w + padding)
        draw.text((x, y_label + 3), label, fill=(210, 214, 224))
        canvas.paste(im, (x, y_img))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


def save_repair_contact_sheet(
    *,
    target_img: np.ndarray,
    clean_fit_img: np.ndarray,
    corrupted_img: np.ndarray,
    heuristic_img: np.ndarray,
    repaired_img: np.ndarray,
    out_path: str | Path,
    title: str | None = None,
    scale: int = 3,
) -> Path:
    """Save a standard 6-panel 2DGS repair comparison sheet with 3x error heatmap."""
    err_map = make_error_heatmap(repaired_img, clean_fit_img, gain=3.0)
    panels = [
        ("Target", target_img),
        ("Clean Fit", clean_fit_img),
        ("Corrupted", corrupted_img),
        ("Heuristic", heuristic_img),
        ("Agent Edit", repaired_img),
        ("Abs Error (3x)", err_map),
    ]
    return save_contact_sheet(panels, out_path, title=title, scale=scale)

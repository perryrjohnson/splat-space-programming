"""Offline dataset builder for Real Public-Domain Satellite Port 2DGS Scenes.

Fetches ~1.27 m/px (~650 m over 512 px) US Government public-domain USDA FSA NAIP aerial
orthoimagery via USGS The National Map for Port of Long Beach (Pier T & Pier J), fits crisp
512x512 2D Gaussian Splats (N=4,500) offline on Apple Silicon MPS (PyTorch is NEVER installed
in the project venv or agent sandbox), and saves `.npz` splat bundles + provenance `manifest.json`
into `data/m4_ports/`.

Also builds the organically fitted `long_beach_pier_t_hazard.npz` (exact same N=4,500 splat count,
exact same MPS fitter schedule, zero synthetic opacity/scale/rotation/index tells vs. the paired
clean control `long_beach_pier_t.npz`!).

Run via:
    uv run --with torch python scripts/build_ports2d.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D
from splat_space.io_utils import sha256_file as _sha256_file

USGS_NAIP_BASE = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/"
    "USGSNAIPImagery/ImageServer/exportImage"
)

PORT_SCENES: dict[str, dict[str, Any]] = {
    "long_beach_pier_t": {
        "title": "Port of Long Beach — Pier T Container Terminal",
        "bbox_wgs84": (-118.2340, 33.7510, -118.2270, 33.7570),
        "n_splats": 4500,
        "seed": 401,
        "notes": "Diagonal container vessel berthed under 6 red ship-to-shore gantry cranes beside open harbor basin (~650 m span, ~1.27 m/px).",
    },
    "long_beach_pier_j": {
        "title": "Port of Long Beach — Pier J Deep-Water Slip",
        "bbox_wgs84": (-118.2035, 33.7435, -118.1965, 33.7495),
        "n_splats": 4500,
        "seed": 402,
        "notes": "Deep-water shipping slip flanked by West container terminal, 3 East white cranes, and South container berth (~650 m span, ~1.27 m/px).",
    },
}

# Exact geometry of the composited drifted container barge for Task 2 (mid-slip across Pier J!)
HAZARD_TASK2_SPEC: dict[str, Any] = {
    "center_xy": (0.515, 0.37),
    "heading_deg": 4.0,
    "length_norm": 0.39,
    "beam_norm": 0.105,
    "seed": 405,
}

# Exact geometry of the composited drifted container barge for Task 4a (strictly inside central basin!)
HAZARD_4A_SPEC: dict[str, Any] = {
    "center_xy": (0.14, 0.36),
    "heading_deg": -24.0,
    "length_norm": 0.28,
    "beam_norm": 0.095,
    "seed": 404,
}


def ensure_raw_naip_tile(name: str, bbox: tuple[float, float, float, float], raw_dir: Path) -> tuple[Path, str, str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{name}.png"
    xmin, ymin, xmax, ymax = bbox
    url = (
        f"{USGS_NAIP_BASE}?bbox={xmin},{ymin},{xmax},{ymax}"
        "&bboxSR=4326&imageSR=3857&size=512,512&format=png&f=image"
    )
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "splat-space-programming/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            dest.write_bytes(resp.read())
    return dest, url, _sha256_file(dest)


def composite_realistic_hazard_tile(
    base_png: Path,
    out_png: Path,
    out_mask_png: Path,
    *,
    center_xy: tuple[float, float] = (0.14, 0.36),
    heading_deg: float = -24.0,
    length_norm: float = 0.28,
    beam_norm: float = 0.095,
) -> None:
    """Composite a satellite-matched drifted container barge (with soft shadow) onto raw 512px Pier T."""
    base = Image.open(base_png).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    cx = (center_xy[0] + 1.0) * 0.5 * 512.0
    cy = (center_xy[1] + 1.0) * 0.5 * 512.0
    length_px = length_norm * 256.0
    beam_px = beam_norm * 256.0

    # Render barge on a small supersampled RGBA canvas (2x), then rotate & composite cleanly
    pad = 40
    bw, bh = round(length_px * 2 + pad * 2), round(beam_px * 2 + pad * 2)
    sprite = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
    x0, y0 = pad, pad
    x1, y1 = bw - pad, bh - pad

    # Subtle dark hull shadow shifted NW (matching sun angle of Pier T cranes!)
    sh = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((x0 - 8, y0 - 8, x1 - 4, y1 - 4), radius=10, fill=(14, 24, 28, 130))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=3.5))
    sprite = Image.alpha_composite(sprite, sh)
    draw = ImageDraw.Draw(sprite)

    # Dark charcoal steel barge hull + lighter deck rim
    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=(52, 62, 66, 255), outline=(92, 100, 102, 255), width=3)
    # 6x3 grid of Port of Long Beach palette shipping containers
    palette = [
        (164, 90, 68),   # weathered terracotta
        (90, 114, 126),  # steel blue
        (174, 144, 88),  # ochre tan
        (150, 82, 64),   # rust
        (94, 118, 100),  # muted green
        (140, 142, 138), # grey
    ]
    n_cols, n_rows = 6, 3
    ix0, iy0, ix1, iy1 = x0 + 10, y0 + 7, x1 - 10, y1 - 7
    cw = (ix1 - ix0) / n_cols
    ch = (iy1 - iy0) / n_rows
    for ci in range(n_cols):
        for ri in range(n_rows):
            col = palette[(ci * 3 + ri) % len(palette)]
            rx0 = ix0 + ci * cw + 2
            ry0 = iy0 + ri * ch + 2
            rx1 = ix0 + (ci + 1) * cw - 2
            ry1 = iy0 + (ri + 1) * ch - 2
            draw.rectangle((rx0, ry0, rx1, ry1), fill=(*col, 255), outline=(44, 50, 54, 255), width=1)
    # Small off-white deckhouse on stern
    draw.rectangle((x0 + 3, y0 + 8, x0 + 12, y1 - 8), fill=(208, 210, 206, 255))

    # Downsample 2x -> 1x (matching NAIP sensor PSF!) and rotate
    sprite_1x = sprite.resize((bw // 2, bh // 2), Image.Resampling.LANCZOS)
    # PIL rotate uses CCW positive; heading_deg is CW in image coords -> pass -heading_deg
    rotated = sprite_1x.rotate(-heading_deg, resample=Image.Resampling.BICUBIC, expand=True)
    rw, rh = rotated.size
    px0 = round(cx - rw / 2.0)
    py0 = round(cy - rh / 2.0)

    comp = base.convert("RGBA")
    comp.alpha_composite(rotated, (px0, py0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    comp.convert("RGB").save(out_png)

    # Save exact binary footprint mask (alpha > 40)
    mask_canvas = Image.new("L", (512, 512), 0)
    alpha_band = rotated.split()[-1].point(lambda a: 255 if a > 40 else 0)
    mask_canvas.paste(alpha_band, (px0, py0))
    mask_canvas.save(out_mask_png)


def fit_512_2dgs_mps(
    img_path: Path,
    *,
    n_splats: int = 4500,
    n_iters_256: int = 120,
    n_iters_512: int = 160,
    seed: int = 401,
    background_rgb: tuple[float, float, float] | None = None,
    shuffle_init: bool = False,
) -> tuple[SplatScene2D, float, float]:
    """Fit a crisp 512x512 SplatScene2D via exact full-image tiled gradient accumulation on MPS."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyTorch is required for offline satellite splat fitting. "
            "Run with `uv run --with torch python scripts/build_ports2d.py` "
            "or install the optional `fit` extra (`uv sync --extra fit`)."
        ) from exc
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()

    pil_512 = Image.open(img_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    target_512 = np.asarray(pil_512, dtype=np.float32) / 255.0
    bg_np = (
        np.asarray(background_rgb, dtype=np.float32)
        if background_rgb is not None
        else np.median(target_512.reshape(-1, 3), axis=0).astype(np.float32)
    )

    rng = np.random.default_rng(seed)
    gx = np.abs(np.diff(target_512, axis=1, prepend=target_512[:, :1, :])).mean(axis=2)
    gy = np.abs(np.diff(target_512, axis=0, prepend=target_512[:1, :, :])).mean(axis=2)
    grad_mag = (gx + gy + 0.015).ravel() ** 1.35
    prob = grad_mag / grad_mag.sum()

    n_edge = int(n_splats * 0.82)
    n_grid = n_splats - n_edge
    edge_idx = rng.choice(512 * 512, size=n_edge, replace=False, p=prob)
    ey_idx, ex_idx = np.divmod(edge_idx, 512)

    g_side = math.ceil(math.sqrt(n_grid))
    gxx, gyy = np.meshgrid(np.linspace(4, 507, g_side), np.linspace(4, 507, g_side))
    gx_i = np.rint(gxx.ravel()[:n_grid]).astype(int)
    gy_i = np.rint(gyy.ravel()[:n_grid]).astype(int)

    px_i = np.concatenate([ex_idx, gx_i])
    py_i = np.concatenate([ey_idx, gy_i])

    init_means = np.stack(
        [(px_i + 0.5) / 512.0 * 2.0 - 1.0, (py_i + 0.5) / 512.0 * 2.0 - 1.0], axis=1
    ).astype(np.float32)
    init_cols = np.clip(target_512[py_i, px_i], 0.02, 0.98).astype(np.float32)
    init_scales = np.empty((n_splats, 2), dtype=np.float32)
    init_scales[:n_edge] = 0.0065
    init_scales[n_edge:] = 0.028

    if shuffle_init:
        perm = rng.permutation(n_splats)
        init_means = init_means[perm]
        init_cols = init_cols[perm]
        init_scales = init_scales[perm]

    means_p = torch.tensor(init_means, device=device, requires_grad=True)
    log_scales_p = torch.tensor(np.log(init_scales), device=device, requires_grad=True)
    rots_p = torch.zeros((n_splats,), device=device, requires_grad=True)
    logit_ops_p = torch.full((n_splats,), 0.4, device=device, requires_grad=True)
    logit_cols_p = torch.tensor(np.log(init_cols / (1.0 - init_cols)), device=device, requires_grad=True)
    bg_t = torch.tensor(bg_np, device=device)

    total_iters = n_iters_256 + n_iters_512
    opt = torch.optim.Adam(
        [
            {"params": [means_p], "lr": 0.0025},
            {"params": [log_scales_p], "lr": 0.020},
            {"params": [rots_p], "lr": 0.030},
            {"params": [logit_ops_p], "lr": 0.035},
            {"params": [logit_cols_p], "lr": 0.035},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_iters, eta_min=1e-4)

    for res, n_tiles_axis, n_iters in ((256, 4, n_iters_256), (512, 8, n_iters_512)):
        pil_r = pil_512 if res == 512 else pil_512.resize((res, res), Image.Resampling.LANCZOS)
        tgt_full = torch.tensor(np.asarray(pil_r, dtype=np.float32) / 255.0, device=device)
        xs_all = torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device)
        ys_all = torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device)
        tile_sz = res // n_tiles_axis
        n_tiles = n_tiles_axis * n_tiles_axis

        tiles = []
        for ty in range(n_tiles_axis):
            y0, y1 = ty * tile_sz, (ty + 1) * tile_sz
            y_lo, y_hi = float(ys_all[y0]), float(ys_all[y1 - 1])
            for tx in range(n_tiles_axis):
                x0, x1 = tx * tile_sz, (tx + 1) * tile_sz
                x_lo, x_hi = float(xs_all[x0]), float(xs_all[x1 - 1])
                gx_c, gy_c = torch.meshgrid(xs_all[x0:x1], ys_all[y0:y1], indexing="xy")
                tiles.append(
                    (
                        x_lo,
                        x_hi,
                        y_lo,
                        y_hi,
                        gx_c.reshape(-1),
                        gy_c.reshape(-1),
                        tgt_full[y0:y1, x0:x1].reshape(-1, 3),
                    )
                )

        for it in range(n_iters):
            opt.zero_grad()
            with torch.no_grad():
                sc_det = torch.exp(torch.clamp(log_scales_p, math.log(0.002), math.log(0.18)))
                pad = 3.2 * sc_det.max(dim=1).values
                mx_det, my_det = means_p[:, 0], means_p[:, 1]

            total_mse = 0.0
            for x_lo, x_hi, y_lo, y_hi, px, py, tgt in tiles:
                with torch.no_grad():
                    vis = (
                        (mx_det + pad >= x_lo)
                        & (mx_det - pad <= x_hi)
                        & (my_det + pad >= y_lo)
                        & (my_det - pad <= y_hi)
                    )
                    vis_idx = torch.where(vis)[0]
                if len(vis_idx) == 0:
                    pred = bg_t[None, :].expand_as(tgt)
                    total_mse += float(torch.mean((pred - tgt) ** 2).detach()) / n_tiles
                    continue

                m = means_p[vis_idx]
                sc = torch.exp(torch.clamp(log_scales_p[vis_idx], math.log(0.002), math.log(0.18)))
                th = rots_p[vis_idx]
                op = torch.sigmoid(logit_ops_p[vis_idx])
                col = torch.sigmoid(logit_cols_p[vis_idx])

                accum = torch.zeros((px.shape[0], 3), device=device)
                trans = torch.ones((px.shape[0],), device=device)
                for s0 in range(0, len(vis_idx), 256):
                    s1 = min(s0 + 256, len(vis_idx))
                    ct = torch.cos(th[s0:s1, None])
                    st = torch.sin(th[s0:s1, None])
                    dx = px[None, :] - m[s0:s1, 0:1]
                    dy = py[None, :] - m[s0:s1, 1:2]
                    u = ct * dx + st * dy
                    v = -st * dx + ct * dy
                    q = 0.5 * ((u / sc[s0:s1, 0:1]) ** 2 + (v / sc[s0:s1, 1:2]) ** 2)
                    w = torch.clamp(op[s0:s1, None] * torch.exp(-torch.clamp(q, max=30.0)), 0.0, 0.999)
                    omw = 1.0 - w
                    cum = torch.cumprod(omw, dim=0)
                    t_loc = torch.cat([torch.ones((1, px.shape[0]), device=device), cum[:-1]], dim=0)
                    t_chk = trans[None, :] * t_loc
                    trans = trans * cum[-1]
                    accum = accum + (t_chk * w).T @ col[s0:s1]

                pred = accum + trans[:, None] * bg_t[None, :]
                mse_t = torch.mean((pred - tgt) ** 2)
                loss_t = (mse_t + 0.10 * torch.mean(torch.abs(pred - tgt))) / n_tiles
                loss_t.backward()
                total_mse += float(mse_t.detach()) / n_tiles

            opt.step()
            sched.step()
            with torch.no_grad():
                means_p.clamp_(-1.02, 1.02)

            if (it + 1) in (1, 60, n_iters):
                cur_psnr = 10.0 * math.log10(1.0 / max(total_mse, 1e-12))
                print(
                    f"  [{img_path.stem} {res}px] {it + 1:3d}/{n_iters} | {time.perf_counter() - t0:5.1f}s | PSNR={cur_psnr:.2f} dB",
                    flush=True,
                )

    with torch.no_grad():
        scene = SplatScene2D(
            means=np.clip(means_p.cpu().numpy(), -1.0, 1.0).astype(np.float32),
            scales=torch.exp(torch.clamp(log_scales_p, math.log(0.002), math.log(0.18))).cpu().numpy().astype(np.float32),
            rotations=((rots_p.cpu().numpy() + np.pi) % (2 * np.pi) - np.pi).astype(np.float32),
            opacities=torch.sigmoid(logit_ops_p).cpu().numpy().astype(np.float32),
            colors=torch.sigmoid(logit_cols_p).cpu().numpy().astype(np.float32),
            background=tuple(float(x) for x in bg_np),
        )
    scene.validate()

    t_r0 = time.perf_counter()
    rec = render_2dgs(scene, height=512, width=512)
    render_ms = (time.perf_counter() - t_r0) * 1000.0
    psnr = float(compute_psnr(rec, target_512))
    print(f"  DONE {img_path.stem}: N={scene.n_splats} | 512px CPU render={render_ms:.1f} ms | PSNR={psnr:.2f} dB", flush=True)
    return scene, psnr, render_ms


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build 512px real Port of Long Beach NAIP satellite 2DGS scenes (requires torch)."
    )
    ap.parse_args()
    raw_dir = Path("data/m4_ports_raw")
    out_dir = Path("data/m4_ports")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset_version": "gs2d_m4_ports_v3_audited",
        "created_utc": datetime.now(UTC).isoformat(),
        "attribution": "USDA FSA National Agriculture Imagery Program (NAIP) via USGS The National Map (US Government Public Domain)",
        "resolution_px": 512,
        "approx_gsd_m_per_px": 1.27,
        "scenes": {},
    }

    for name, cfg in PORT_SCENES.items():
        raw_path, url, raw_sha = ensure_raw_naip_tile(name, cfg["bbox_wgs84"], raw_dir)
        npz_path = out_dir / f"{name}.npz"
        if npz_path.exists():
            print(f"Loaded existing {npz_path}.", flush=True)
            scene = SplatScene2D.load_npz(npz_path)
            target = np.asarray(Image.open(raw_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            t0 = time.perf_counter()
            rec = render_2dgs(scene, height=512, width=512)
            render_ms = (time.perf_counter() - t0) * 1000.0
            psnr = float(compute_psnr(rec, target))
        else:
            scene, psnr, render_ms = fit_512_2dgs_mps(
                raw_path,
                n_splats=int(cfg["n_splats"]),
                seed=int(cfg["seed"]),
            )
            scene.save_npz(npz_path)

        manifest["scenes"][name] = {
            "title": cfg["title"],
            "notes": cfg["notes"],
            "bbox_wgs84": list(cfg["bbox_wgs84"]),
            "usgs_url": url,
            "raw_png_sha256": raw_sha,
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
            "n_splats": scene.n_splats,
            "seed": cfg["seed"],
            "psnr_512_db": round(psnr, 2),
            "cpu_render_512_ms": round(render_ms, 1),
        }

    # Build organically MPS-fitted Task 4a hazard scene (exact same N=4,500 as 4b clean control!)
    haz_raw = out_dir / "long_beach_pier_t_hazard_raw.png"
    haz_mask = out_dir / "long_beach_pier_t_hazard_mask.png"
    haz_npz = out_dir / "long_beach_pier_t_hazard.npz"
    composite_realistic_hazard_tile(
        raw_dir / "long_beach_pier_t.png",
        haz_raw,
        haz_mask,
        center_xy=HAZARD_4A_SPEC["center_xy"],
        heading_deg=HAZARD_4A_SPEC["heading_deg"],
        length_norm=HAZARD_4A_SPEC["length_norm"],
        beam_norm=HAZARD_4A_SPEC["beam_norm"],
    )
    if haz_npz.exists():
        print(f"Loaded existing {haz_npz}.", flush=True)
        haz_sc = SplatScene2D.load_npz(haz_npz)
        target_h = np.asarray(Image.open(haz_raw).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        t0 = time.perf_counter()
        rec_h = render_2dgs(haz_sc, height=512, width=512)
        haz_ms = (time.perf_counter() - t0) * 1000.0
        haz_psnr = float(compute_psnr(rec_h, target_h))
    else:
        haz_sc, haz_psnr, haz_ms = fit_512_2dgs_mps(
            haz_raw,
            n_splats=4500,
            seed=int(HAZARD_4A_SPEC["seed"]),
        )
        haz_sc.save_npz(haz_npz)

    manifest["scenes"]["long_beach_pier_t_hazard"] = {
        "title": "Port of Long Beach — Pier T with Organically Fitted Basin Hazard (Task 4a)",
        "notes": "Composited drifted container barge refitted through identical N=4,500 MPS pipeline so 4a/4b share identical splat count and attribute distributions.",
        "hazard_spec": HAZARD_4A_SPEC,
        "raw_png_sha256": _sha256_file(haz_raw),
        "mask_png_path": str(haz_mask),
        "npz_path": str(haz_npz),
        "npz_sha256": _sha256_file(haz_npz),
        "n_splats": haz_sc.n_splats,
        "seed": HAZARD_4A_SPEC["seed"],
        "psnr_512_db": round(haz_psnr, 2),
        "cpu_render_512_ms": round(haz_ms, 1),
    }

    # Build organically MPS-fitted Task 2 Pier J slip obstruction (N=4,500 exact — zero index/opacity tells!)
    pj_haz_raw = out_dir / "long_beach_pier_j_hazard_raw.png"
    pj_haz_mask = out_dir / "long_beach_pier_j_hazard_mask.png"
    pj_haz_npz = out_dir / "long_beach_pier_j_hazard.npz"
    composite_realistic_hazard_tile(
        raw_dir / "long_beach_pier_j.png",
        pj_haz_raw,
        pj_haz_mask,
        center_xy=HAZARD_TASK2_SPEC["center_xy"],
        heading_deg=HAZARD_TASK2_SPEC["heading_deg"],
        length_norm=HAZARD_TASK2_SPEC["length_norm"],
        beam_norm=HAZARD_TASK2_SPEC["beam_norm"],
    )
    if pj_haz_npz.exists():
        print(f"Loaded existing {pj_haz_npz}.", flush=True)
        pj_haz_sc = SplatScene2D.load_npz(pj_haz_npz)
        target_pjh = np.asarray(Image.open(pj_haz_raw).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        t0 = time.perf_counter()
        rec_pjh = render_2dgs(pj_haz_sc, height=512, width=512)
        pj_haz_ms = (time.perf_counter() - t0) * 1000.0
        pj_haz_psnr = float(compute_psnr(rec_pjh, target_pjh))
    else:
        # Use Pier J slip dark-water RGB as background & shuffle init order so deleting the
        # fitted barge reveals clean deep water with ZERO in-box index or opacity tells!
        pj_haz_sc, pj_haz_psnr, pj_haz_ms = fit_512_2dgs_mps(
            pj_haz_raw,
            n_splats=4500,
            seed=int(HAZARD_TASK2_SPEC["seed"]),
            background_rgb=(0.2000, 0.2392, 0.2667),
            shuffle_init=True,
        )
        pj_haz_sc.save_npz(pj_haz_npz)

    manifest["scenes"]["long_beach_pier_j_hazard"] = {
        "title": "Port of Long Beach — Pier J with Organically Fitted Slip Obstruction (Task 2)",
        "notes": "Composited drifted container barge mid-slip refitted through identical N=4,500 MPS pipeline so zero in-box index or opacity tells exist.",
        "hazard_spec": HAZARD_TASK2_SPEC,
        "raw_png_sha256": _sha256_file(pj_haz_raw),
        "mask_png_path": str(pj_haz_mask),
        "npz_path": str(pj_haz_npz),
        "npz_sha256": _sha256_file(pj_haz_npz),
        "n_splats": pj_haz_sc.n_splats,
        "seed": HAZARD_TASK2_SPEC["seed"],
        "psnr_512_db": round(pj_haz_psnr, 2),
        "cpu_render_512_ms": round(pj_haz_ms, 1),
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()

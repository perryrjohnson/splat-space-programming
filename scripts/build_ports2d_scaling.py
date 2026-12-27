"""Offline Apple Silicon MPS builder for the controlled N-scaling satellite port ladder.

Fits the EXACT same real Port of Long Beach Pier J obstructed-slip NAIP composite
(`data/m4_ports/long_beach_pier_j_hazard_raw.png`, water-RGB background, randomly shuffled
initialization order -> ZERO in-box index or opacity tells!) at four additional splat densities:
    N = 500, N = 2,000, N = 15,000, N = 50,000
(paired with the existing N = 4,500 `data/m4_ports/long_beach_pier_j_hazard.npz`).

Run offline only (PyTorch is NEVER installed in the project venv or agent sandbox):
    uv run --with torch python scripts/build_ports2d_scaling.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from splat_space.gs2d.metrics import compute_psnr
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D
from splat_space.io_utils import sha256_file

PIER_J_WATER_BG = (0.2000, 0.2392, 0.2667)

SCALING_RUNGS: list[dict[str, Any]] = [
    {"n_splats": 500, "seed": 501, "edge_sc": 0.019, "grid_sc": 0.062, "min_sc": 0.0025, "it256": 120, "it512": 140, "tiles512": 4},
    {"n_splats": 2000, "seed": 502, "edge_sc": 0.010, "grid_sc": 0.036, "min_sc": 0.0020, "it256": 120, "it512": 140, "tiles512": 8},
    {"n_splats": 15000, "seed": 503, "edge_sc": 0.0040, "grid_sc": 0.015, "min_sc": 0.0014, "it256": 80, "it512": 90, "tiles512": 12},
    {"n_splats": 50000, "seed": 504, "edge_sc": 0.0024, "grid_sc": 0.0085, "min_sc": 0.0011, "it256": 60, "it512": 70, "tiles512": 16},
]


def fit_pier_j_scale_mps(
    img_path: Path,
    *,
    n_splats: int,
    seed: int,
    edge_sc: float,
    grid_sc: float,
    min_sc: float,
    it256: int,
    it512: int,
    tiles512: int,
) -> tuple[SplatScene2D, float, float]:
    """Tiled exact full-image MPS fitter with shuffled init & water background."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyTorch is required for offline satellite splat fitting. "
            "Run with `uv run --with torch python scripts/build_ports2d_scaling.py` "
            "or install the optional `fit` extra (`uv sync --extra fit`)."
        ) from exc
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()

    pil_512 = Image.open(img_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    target_512 = np.asarray(pil_512, dtype=np.float32) / 255.0
    bg_np = np.asarray(PIER_J_WATER_BG, dtype=np.float32)

    rng = np.random.default_rng(seed)
    gx = np.abs(np.diff(target_512, axis=1, prepend=target_512[:, :1, :])).mean(axis=2)
    gy = np.abs(np.diff(target_512, axis=0, prepend=target_512[:1, :, :])).mean(axis=2)
    grad_mag = (gx + gy + 0.015).ravel() ** 1.35
    prob = grad_mag / grad_mag.sum()

    n_edge = int(n_splats * 0.82)
    n_grid = n_splats - n_edge
    edge_idx = rng.choice(512 * 512, size=n_edge, replace=(n_edge > 512 * 512), p=prob)
    ey_idx, ex_idx = np.divmod(edge_idx, 512)

    g_side = math.ceil(math.sqrt(n_grid))
    gxx, gyy = np.meshgrid(np.linspace(3, 508, g_side), np.linspace(3, 508, g_side))
    gx_i = np.rint(gxx.ravel()[:n_grid]).astype(int)
    gy_i = np.rint(gyy.ravel()[:n_grid]).astype(int)

    px_i = np.concatenate([ex_idx, gx_i])
    py_i = np.concatenate([ey_idx, gy_i])

    init_means = np.stack(
        [(px_i + 0.5) / 512.0 * 2.0 - 1.0, (py_i + 0.5) / 512.0 * 2.0 - 1.0], axis=1
    ).astype(np.float32)
    init_cols = np.clip(target_512[py_i, px_i], 0.02, 0.98).astype(np.float32)
    init_scales = np.empty((n_splats, 2), dtype=np.float32)
    init_scales[:n_edge] = edge_sc
    init_scales[n_edge:] = grid_sc

    # Shuffle order so edge splats and smooth splats have ZERO index-order clustering!
    perm = rng.permutation(n_splats)
    init_means = init_means[perm]
    init_cols = init_cols[perm]
    init_scales = init_scales[perm]

    means_p = torch.tensor(init_means, device=device, requires_grad=True)
    log_scales_p = torch.tensor(np.log(init_scales), device=device, requires_grad=True)
    rots_p = torch.zeros((n_splats,), device=device, requires_grad=True)
    logit_ops_p = torch.full((n_splats,), 0.35, device=device, requires_grad=True)
    logit_cols_p = torch.tensor(np.log(init_cols / (1.0 - init_cols)), device=device, requires_grad=True)
    bg_t = torch.tensor(bg_np, device=device)

    total_iters = it256 + it512
    opt = torch.optim.Adam(
        [
            {"params": [means_p], "lr": 0.0022},
            {"params": [log_scales_p], "lr": 0.020},
            {"params": [rots_p], "lr": 0.030},
            {"params": [logit_ops_p], "lr": 0.035},
            {"params": [logit_cols_p], "lr": 0.035},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_iters, eta_min=1e-4)

    tiles256 = max(4, tiles512 // 2)
    for res, n_tiles_axis, n_iters in ((256, tiles256, it256), (512, tiles512, it512)):
        pil_r = pil_512 if res == 512 else pil_512.resize((res, res), Image.Resampling.LANCZOS)
        tgt_full = torch.tensor(np.asarray(pil_r, dtype=np.float32) / 255.0, device=device)
        xs_all = torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device)
        ys_all = torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device)
        tile_edges = np.linspace(0, res, n_tiles_axis + 1).round().astype(int)
        n_tiles = n_tiles_axis * n_tiles_axis

        tiles = []
        for ty in range(n_tiles_axis):
            y0, y1 = int(tile_edges[ty]), int(tile_edges[ty + 1])
            y_lo, y_hi = float(ys_all[y0]), float(ys_all[y1 - 1])
            for tx in range(n_tiles_axis):
                x0, x1 = int(tile_edges[tx]), int(tile_edges[tx + 1])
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

        max_sc = 0.18 if n_splats <= 4500 else 0.08
        for it in range(n_iters):
            opt.zero_grad()
            with torch.no_grad():
                sc_det = torch.exp(torch.clamp(log_scales_p, math.log(min_sc), math.log(max_sc)))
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
                sc = torch.exp(torch.clamp(log_scales_p[vis_idx], math.log(min_sc), math.log(max_sc)))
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

            if (it + 1) in (1, n_iters // 2, n_iters):
                cur_psnr = 10.0 * math.log10(1.0 / max(total_mse, 1e-12))
                print(
                    f"  [N={n_splats:5d} {res}px] {it + 1:3d}/{n_iters} | {time.perf_counter() - t0:5.1f}s | PSNR={cur_psnr:.2f} dB",
                    flush=True,
                )

    max_sc = 0.18 if n_splats <= 4500 else 0.08
    with torch.no_grad():
        scene = SplatScene2D(
            means=np.clip(means_p.cpu().numpy(), -1.0, 1.0).astype(np.float32),
            scales=torch.exp(torch.clamp(log_scales_p, math.log(min_sc), math.log(max_sc))).cpu().numpy().astype(np.float32),
            rotations=((rots_p.cpu().numpy() + np.pi) % (2 * np.pi) - np.pi).astype(np.float32),
            opacities=torch.sigmoid(logit_ops_p).cpu().numpy().astype(np.float32),
            colors=torch.sigmoid(logit_cols_p).cpu().numpy().astype(np.float32),
            background=PIER_J_WATER_BG,
        )
    scene.validate()

    t_r0 = time.perf_counter()
    rec = render_2dgs(scene, height=512, width=512)
    render_ms = (time.perf_counter() - t_r0) * 1000.0
    psnr = float(compute_psnr(rec, target_512))
    print(f"  DONE N={n_splats:5d}: 512px CPU render={render_ms:.1f} ms | PSNR={psnr:.2f} dB", flush=True)
    return scene, psnr, render_ms


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build the controlled N=500..50,000 satellite port 2DGS scaling ladder (requires torch)."
    )
    ap.parse_args()
    src_img = Path("data/m4_ports/long_beach_pier_j_hazard_raw.png")
    if not src_img.exists():
        sys.exit(f"Missing {src_img}; run `uv run --with torch python scripts/build_ports2d.py` first.")
    out_dir = Path("data/phase5a_scaling")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_512 = np.asarray(Image.open(src_img).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    manifest: dict[str, Any] = {
        "dataset_version": "gs2d_phase5a_scaling_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_image": str(src_img),
        "source_sha256": sha256_file(src_img),
        "background_rgb": list(PIER_J_WATER_BG),
        "rungs": {},
    }

    for cfg in SCALING_RUNGS:
        n = int(cfg["n_splats"])
        npz_path = out_dir / f"pier_j_hazard_n{n}.npz"
        if npz_path.exists():
            print(f"Loaded existing {npz_path}.", flush=True)
            sc = SplatScene2D.load_npz(npz_path)
            t0 = time.perf_counter()
            rec = render_2dgs(sc, height=512, width=512)
            render_ms = (time.perf_counter() - t0) * 1000.0
            psnr = float(compute_psnr(rec, target_512))
        else:
            sc, psnr, render_ms = fit_pier_j_scale_mps(
                src_img,
                n_splats=n,
                seed=int(cfg["seed"]),
                edge_sc=float(cfg["edge_sc"]),
                grid_sc=float(cfg["grid_sc"]),
                min_sc=float(cfg["min_sc"]),
                it256=int(cfg["it256"]),
                it512=int(cfg["it512"]),
                tiles512=int(cfg["tiles512"]),
            )
            sc.save_npz(npz_path)
        manifest["rungs"][str(n)] = {
            "n_splats": n,
            "npz_path": str(npz_path),
            "npz_sha256": sha256_file(npz_path),
            "seed": cfg["seed"],
            "psnr_512_db": round(psnr, 2),
            "cpu_render_512_ms": round(render_ms, 1),
        }

    # Include the existing N=4,500 rung in manifest for completeness
    p4500 = Path("data/m4_ports/long_beach_pier_j_hazard.npz")
    sc4500 = SplatScene2D.load_npz(p4500)
    t0 = time.perf_counter()
    rec4500 = render_2dgs(sc4500, height=512, width=512)
    ms4500 = (time.perf_counter() - t0) * 1000.0
    psnr4500 = float(compute_psnr(rec4500, target_512))
    manifest["rungs"]["4500"] = {
        "n_splats": 4500,
        "npz_path": str(p4500),
        "npz_sha256": sha256_file(p4500),
        "seed": 405,
        "psnr_512_db": round(psnr4500, 2),
        "cpu_render_512_ms": round(ms4500, 1),
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()

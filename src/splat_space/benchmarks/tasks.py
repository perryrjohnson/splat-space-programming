"""Task prompt and deterministic repair scorer for the synthetic 2DGS defect suite."""

from __future__ import annotations

from typing import Any

import numpy as np

from splat_space.benchmarks.baselines import run_all_repair_baselines
from splat_space.benchmarks.defects import CorruptedBenchmark
from splat_space.gs2d.metrics import (
    compute_defect_recovery_metrics,
    compute_image_metrics,
    compute_mse_reduction_ratio,
    compute_splat_diff,
)
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D


def format_raw_splat_table(
    scene: SplatScene2D,
    *,
    max_rows: int | None = None,
    precision: int = 3,
) -> str:
    """Serialize a 2DGS scene as a compact raw CSV table."""
    arr = scene.to_array()
    header = "idx,x,y,sx,sy,theta,opacity,r,g,b"
    bg = ",".join(f"{c:.{precision}f}" for c in scene.background)
    lines = [f"# n_splats={scene.n_splats} background_rgb=({bg})", header]
    limit = scene.n_splats if max_rows is None else min(scene.n_splats, max_rows)
    for i in range(limit):
        vals = ",".join(f"{float(v):.{precision}f}" for v in arr[i])
        lines.append(f"{i},{vals}")
    if limit < scene.n_splats:
        lines.append(f"# ... ({scene.n_splats - limit} more rows omitted)")
    return "\n".join(lines)


def build_exp2_prompt(*, defect_hint: str | None = None) -> str:
    hint = (
        f"Hint: the corruption type is `{defect_hint}`.\n"
        if defect_hint
        else (
            "The scene may contain visual artifacts or corruptions (e.g., misplaced blobs, "
            "localized color corruptions, or misplaced objects) — or it may already be clean.\n"
        )
    )
    return (
        "Inspect this 2D Gaussian Splat scene for visual artifacts or defects. "
        f"{hint}"
        "Coordinate convention: x in [-1, 1] runs left-to-right, y in [-1, 1] runs top-to-bottom "
        "(y=-1 is top, y=+1 is bottom), and splat index 0 is composited in front.\n"
        "Sandbox persistence: each `exec_python` call runs in a fresh Python process — local "
        "variables do NOT persist between turns; only `splats` and the `scratch` dict persist.\n"
        "Use `exec_python` (and spend your render budget wisely if > 0) to surgically "
        "remove or repair ONLY defective splats without degrading the underlying clean scene. "
        "If the scene is clean with no defects, leave `splats` untouched and call `finish`. "
        "Note: deleting splats fixes injected misplaced blobs/objects, whereas in-place "
        "color corruptions are best repaired by restoring RGB values from clean spatial neighbors. "
        "Gradient descent, optimization loops, and hand-rolled forward splat renderers are prohibited."
    )


def score_exp2_repair(
    benchmark: CorruptedBenchmark,
    edited_scene: SplatScene2D,
    *,
    target_image: np.ndarray | None = None,
    size: int = 64,
) -> dict[str, Any]:
    """Compute complete 2DGS repair metrics + MSE reduction + defect F1 + baselines."""
    clean_render = render_2dgs(benchmark.clean_scene, height=size, width=size)
    corrupted_render = render_2dgs(benchmark.corrupted_scene, height=size, width=size)
    edited_render = render_2dgs(edited_scene, height=size, width=size)

    before_m = compute_image_metrics(corrupted_render, clean_render)
    after_m = compute_image_metrics(edited_render, clean_render)
    mse_red = compute_mse_reduction_ratio(before_m.mse, after_m.mse)
    recovery = compute_defect_recovery_metrics(
        benchmark.corrupted_scene,
        edited_scene,
        benchmark.defect_mask,
        clean_scene=benchmark.clean_scene,
    )
    diff = compute_splat_diff(benchmark.corrupted_scene, edited_scene)
    baselines = run_all_repair_baselines(
        benchmark, target_image=target_image, height=size, width=size
    )
    non_oracle = [b for b in baselines if not b.name.startswith("oracle_")]
    best_non_llm = max(
        non_oracle,
        key=lambda b: b.mse_reduction_ratio if b.mse_reduction_ratio is not None else -1e9,
    )

    is_clean_control = int(np.sum(benchmark.defect_mask)) == 0
    out: dict[str, Any] = {
        "defect_type": benchmark.defect_type,
        "before_vs_clean_render": before_m.to_dict(),
        "after_vs_clean_render": after_m.to_dict(),
        "before_mse": round(before_m.mse, 7),
        "after_mse": round(after_m.mse, 7),
        "delta_mse": round(after_m.mse - before_m.mse, 7),
        "clean_control_passed": (after_m.mse <= 1e-12 and recovery.fp == 0)
        if is_clean_control
        else None,
        "psnr_gain_db": round(after_m.psnr - before_m.psnr, 3),
        "ssim_gain": round(after_m.ssim - before_m.ssim, 4),
        "mse_reduction_ratio": round(mse_red, 4),
        "defect_recovery": recovery.to_dict(),
        "splat_diff": diff.to_dict(),
        "best_non_llm_baseline": {
            "name": best_non_llm.name,
            "psnr": round(best_non_llm.metrics_vs_clean_render.psnr, 3),
            "mse_reduction_ratio": best_non_llm.mse_reduction_ratio,
            "f1": best_non_llm.defect_recovery.f1 if best_non_llm.defect_recovery else None,
        },
        "baselines": [b.to_dict() for b in baselines],
    }
    if target_image is not None:
        out["after_vs_target_image"] = compute_image_metrics(edited_render, target_image).to_dict()
    return out

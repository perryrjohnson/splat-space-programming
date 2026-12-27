"""Non-LLM heuristic, shortcut, spatial-KNN, and oracle baselines for 2DGS tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from splat_space.benchmarks.defects import CorruptedBenchmark
from splat_space.gs2d.metrics import (
    DefectRecoveryMetrics,
    ImageMetrics,
    SplatDiffReport,
    compute_defect_recovery_metrics,
    compute_image_metrics,
    compute_mse_reduction_ratio,
    compute_splat_diff,
)
from splat_space.gs2d.renderer import render_2dgs
from splat_space.gs2d.scene import SplatScene2D


@dataclass(frozen=True)
class BaselineResult:
    """Evaluation output of a non-LLM baseline on a benchmark instance."""

    name: str
    metrics_vs_clean_render: ImageMetrics
    metrics_vs_target_image: ImageMetrics | None
    diff: SplatDiffReport
    defect_recovery: DefectRecoveryMetrics | None = None
    mse_reduction_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metrics_vs_clean_render": self.metrics_vs_clean_render.to_dict(),
            "metrics_vs_target_image": (
                self.metrics_vs_target_image.to_dict() if self.metrics_vs_target_image else None
            ),
            "diff": asdict(self.diff),
            "defect_recovery": self.defect_recovery.to_dict() if self.defect_recovery else None,
            "mse_reduction_ratio": (
                round(self.mse_reduction_ratio, 4) if self.mse_reduction_ratio is not None else None
            ),
        }


def baseline_noop(scene: SplatScene2D) -> SplatScene2D:
    return scene.copy()


def baseline_delete_first_k_pct(scene: SplatScene2D, frac: float = 0.10) -> SplatScene2D:
    """Shortcut detector baseline: blindly deletes the front `frac` of splats."""
    if scene.n_splats == 0:
        return scene.copy()
    k = max(1, round(scene.n_splats * frac))
    keep = np.ones(scene.n_splats, dtype=bool)
    keep[:k] = False
    return scene.subset(keep)


def baseline_opacity_prune(scene: SplatScene2D, min_opacity: float = 0.15) -> SplatScene2D:
    if scene.n_splats == 0:
        return scene.copy()
    keep = scene.opacities >= min_opacity
    return scene.subset(keep)


def baseline_aspect_ratio_prune(scene: SplatScene2D, max_aspect: float = 6.0) -> SplatScene2D:
    if scene.n_splats == 0:
        return scene.copy()
    aspect = np.maximum(scene.scales[:, 0], scene.scales[:, 1]) / np.minimum(
        scene.scales[:, 0], scene.scales[:, 1]
    )
    keep = aspect <= max_aspect
    return scene.subset(keep)


def baseline_scale_outlier_prune(scene: SplatScene2D, z_thresh: float = 2.5) -> SplatScene2D:
    """Drop splats whose geometric mean scale exceeds median + z_thresh * MAD."""
    if scene.n_splats == 0:
        return scene.copy()
    eff_scale = np.sqrt(scene.scales[:, 0] * scene.scales[:, 1])
    med = float(np.median(eff_scale))
    mad = float(np.median(np.abs(eff_scale - med))) + 1e-6
    robust_z = 0.6745 * (eff_scale - med) / mad
    keep = robust_z <= z_thresh
    return scene.subset(keep)


def baseline_combined_heuristic(
    scene: SplatScene2D,
    min_opacity: float = 0.10,
    max_aspect: float = 6.0,
    z_thresh: float = 2.5,
) -> SplatScene2D:
    """Standard heuristic cleaner combining opacity, aspect-ratio, and scale outlier filters."""
    if scene.n_splats == 0:
        return scene.copy()
    aspect = np.maximum(scene.scales[:, 0], scene.scales[:, 1]) / np.minimum(
        scene.scales[:, 0], scene.scales[:, 1]
    )
    eff_scale = np.sqrt(scene.scales[:, 0] * scene.scales[:, 1])
    med = float(np.median(eff_scale))
    mad = float(np.median(np.abs(eff_scale - med))) + 1e-6
    robust_z = 0.6745 * (eff_scale - med) / mad

    keep = (scene.opacities >= min_opacity) & (aspect <= max_aspect) & (robust_z <= z_thresh)
    return scene.subset(keep)


def baseline_knn_color_outlier_prune(
    scene: SplatScene2D,
    k: int = 6,
    dist_thresh: float = 0.42,
) -> SplatScene2D:
    """Spatial k-NN color-outlier pruner: drops splats whose RGB clashes with local neighbors."""
    if scene.n_splats <= k:
        return scene.copy()
    tree = cKDTree(scene.means)
    _, nn_idx = tree.query(scene.means, k=k + 1)
    neighbor_cols = scene.colors[nn_idx[:, 1:]]  # (N, k, 3)
    med_cols = np.median(neighbor_cols, axis=1)
    rgb_diff = np.linalg.norm(scene.colors - med_cols, axis=1)
    keep = rgb_diff <= dist_thresh
    return scene.subset(keep)


def baseline_knn_color_repair(
    scene: SplatScene2D,
    k: int = 8,
    dist_thresh: float = 0.40,
) -> SplatScene2D:
    """Spatial k-NN in-place color imputation: replaces outlier splat RGBs with neighbor medians."""
    if scene.n_splats <= k:
        return scene.copy()
    out = scene.copy()
    tree = cKDTree(out.means)
    _, nn_idx = tree.query(out.means, k=k + 1)
    neighbor_cols = out.colors[nn_idx[:, 1:]]
    med_cols = np.median(neighbor_cols, axis=1)
    rgb_diff = np.linalg.norm(out.colors - med_cols, axis=1)
    outliers = rgb_diff > dist_thresh
    if np.any(outliers):
        out.colors[outliers] = np.clip(med_cols[outliers], 0.0, 1.0)
    return out


def baseline_importance_compress(scene: SplatScene2D, target_count: int) -> SplatScene2D:
    """Keep top-K splats ranked by opacity * effective radius (preserving front-to-back order)."""
    if target_count <= 0:
        return SplatScene2D.empty(background=scene.background)
    if scene.n_splats <= target_count:
        return scene.copy()
    importance = scene.opacities * np.sqrt(scene.scales[:, 0] * scene.scales[:, 1])
    top_idx = np.sort(np.argsort(importance)[-target_count:])
    return scene.subset(top_idx)


def baseline_oracle_defect_removal(scene: SplatScene2D, defect_mask: np.ndarray) -> SplatScene2D:
    """Theoretical upper bound for pure deletion tasks (never exposed to agents)."""
    return scene.subset(~np.asarray(defect_mask, dtype=bool))


def run_all_repair_baselines(
    benchmark: CorruptedBenchmark,
    target_image: np.ndarray | None = None,
    height: int = 64,
    width: int = 64,
) -> list[BaselineResult]:
    """Evaluate all non-LLM, shortcut, KNN, and oracle baselines on a benchmark."""
    clean_render = render_2dgs(benchmark.clean_scene, height=height, width=width)
    corrupted_render = render_2dgs(benchmark.corrupted_scene, height=height, width=width)
    before_mse = compute_image_metrics(corrupted_render, clean_render).mse

    candidates: list[tuple[str, SplatScene2D]] = [
        ("noop_corrupted", baseline_noop(benchmark.corrupted_scene)),
        ("delete_first_10pct", baseline_delete_first_k_pct(benchmark.corrupted_scene, frac=0.10)),
        ("opacity_prune", baseline_opacity_prune(benchmark.corrupted_scene)),
        ("aspect_ratio_prune", baseline_aspect_ratio_prune(benchmark.corrupted_scene)),
        ("scale_outlier_prune", baseline_scale_outlier_prune(benchmark.corrupted_scene)),
        ("combined_heuristic", baseline_combined_heuristic(benchmark.corrupted_scene)),
        ("knn_color_outlier_prune", baseline_knn_color_outlier_prune(benchmark.corrupted_scene)),
        ("knn_color_repair", baseline_knn_color_repair(benchmark.corrupted_scene)),
        (
            "oracle_delete_defects",
            baseline_oracle_defect_removal(benchmark.corrupted_scene, benchmark.defect_mask),
        ),
        ("oracle_restore_clean", benchmark.clean_scene.copy()),
    ]
    results: list[BaselineResult] = []
    for name, edited in candidates:
        rendered = render_2dgs(edited, height=height, width=width)
        m_clean = compute_image_metrics(rendered, clean_render)
        m_target = (
            compute_image_metrics(rendered, target_image) if target_image is not None else None
        )
        diff = compute_splat_diff(benchmark.corrupted_scene, edited)
        recovery = compute_defect_recovery_metrics(
            benchmark.corrupted_scene,
            edited,
            benchmark.defect_mask,
            clean_scene=benchmark.clean_scene,
        )
        mse_red = compute_mse_reduction_ratio(before_mse, m_clean.mse)
        results.append(
            BaselineResult(
                name=name,
                metrics_vs_clean_render=m_clean,
                metrics_vs_target_image=m_target,
                diff=diff,
                defect_recovery=recovery,
                mse_reduction_ratio=mse_red,
            )
        )
    return results

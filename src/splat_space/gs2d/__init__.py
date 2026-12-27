"""Canonical 2D Gaussian Splatting engine, renderer, offline fitter, and evaluation metrics."""

from splat_space.gs2d.fitter import FitResult, fit_2dgs
from splat_space.gs2d.metrics import (
    DefectRecoveryMetrics,
    ImageMetrics,
    SplatDiffReport,
    compute_defect_recovery_metrics,
    compute_image_metrics,
    compute_l1,
    compute_mse,
    compute_mse_reduction_ratio,
    compute_psnr,
    compute_splat_diff,
    compute_ssim,
)
from splat_space.gs2d.renderer import render_2dgs, render_to_pil, save_render
from splat_space.gs2d.scene import SplatScene2D

__all__ = [
    "DefectRecoveryMetrics",
    "FitResult",
    "ImageMetrics",
    "SplatDiffReport",
    "SplatScene2D",
    "compute_defect_recovery_metrics",
    "compute_image_metrics",
    "compute_l1",
    "compute_mse",
    "compute_mse_reduction_ratio",
    "compute_psnr",
    "compute_splat_diff",
    "compute_ssim",
    "fit_2dgs",
    "render_2dgs",
    "render_to_pil",
    "save_render",
]

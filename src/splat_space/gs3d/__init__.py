"""Pure-CPU Multi-View 3D Gaussian Splatting (3DGS) core (renderer, scene, quaternion math)."""

from splat_space.gs3d.renderer import (
    Camera3D,
    eval_density_field_3d,
    make_agent_cameras,
    make_grading_cameras,
    render_3dgs,
    save_multiview_sheet,
    save_render_3d,
)
from splat_space.gs3d.scene import (
    SplatDiff3D,
    SplatScene3D,
    compute_covariances_3d,
    compute_splat3d_diff,
    normalize_quats,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    scene3d_sha256,
)

__all__ = [
    "Camera3D",
    "SplatDiff3D",
    "SplatScene3D",
    "compute_covariances_3d",
    "compute_splat3d_diff",
    "eval_density_field_3d",
    "make_agent_cameras",
    "make_grading_cameras",
    "normalize_quats",
    "quat_from_axis_angle",
    "quat_mul",
    "quat_to_rotmat",
    "render_3dgs",
    "save_multiview_sheet",
    "save_render_3d",
    "scene3d_sha256",
]

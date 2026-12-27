"""256px Floorplan Navigation, Splat-Space Pathfinding & Topological Surgery Benchmarks.

Every task is graded deterministically against ground-truth occupancy masks and an
independent 8-connected A* solver on rendered 2DGS images (never trusting agent prose).
"""

from __future__ import annotations

import heapq
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from splat_space.benchmarks.scenes import TargetSceneSpec
from splat_space.gs2d import SplatScene2D, compute_psnr, render_2dgs


@dataclass(frozen=True)
class PathfindingTaskSpec:
    """Splat-space pathfinding task: compute collision-free polyline from start to goal."""

    task_id: str
    scene_name: str
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    traversable_description: str
    obstacle_description: str


@dataclass(frozen=True)
class TopologyEditTaskSpec:
    """Topological surgery task: edit splats so an independent A* solver unlocks start->goal."""

    task_id: str
    base_scene_name: str
    variant_scene_name: str
    mode: str  # "open_doorway" | "clear_roadblock" | "build_bridge"
    domain: str  # "floorplan" | "campus"
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    edit_zone_key: str
    instruction: str
    min_background_psnr_db: float = 28.0


@dataclass(frozen=True)
class FurnitureMoveTaskSpec:
    """Rigid SE(2) splat-cluster relocation task."""

    task_id: str
    scene_name: str
    object_mask_key: str
    drop_zone_key: str
    target_rgb: tuple[float, float, float]
    target_center_xy: tuple[float, float]
    instruction: str
    min_background_psnr_db: float = 28.0


M2_PATHFINDING_TASKS: tuple[PathfindingTaskSpec, ...] = (
    PathfindingTaskSpec(
        task_id="floorplan_nav_bedroom_to_study",
        scene_name="apartment_floorplan_hd",
        start_xy=(-0.60, -0.26),
        goal_xy=(0.44, 0.56),
        traversable_description="cream flooring and sage-green living-room rug",
        obstacle_description="dark slate walls and solid furniture (navy bed, red sofa, teal counter, oak table, blue desk)",
    ),
    PathfindingTaskSpec(
        task_id="campus_nav_ne_to_se_via_bridge",
        scene_name="city_campus_map_hd",
        start_xy=(0.44, -0.56),
        goal_xy=(0.44, 0.56),
        traversable_description="green park terrain, dark asphalt avenues/boulevards, and brown bridge",
        obstacle_description="winding blue river (cannot swim across) and solid campus buildings",
    ),
)

M2_TOPOLOGY_TASKS: tuple[TopologyEditTaskSpec, ...] = (
    TopologyEditTaskSpec(
        task_id="floorplan_open_doorway",
        base_scene_name="apartment_floorplan_hd",
        variant_scene_name="apartment_floorplan_sealed_hd",
        mode="open_doorway",
        domain="floorplan",
        start_xy=(0.00, 0.50),
        goal_xy=(0.44, 0.50),
        edit_zone_key="target_doorway",
        instruction=(
            "The bottom-right study room is completely sealed off from the central hallway by a "
            "solid dark-slate vertical wall near x ≈ +0.16. Surgically carve a clean doorway "
            "opening (about 0.24 units tall, centered around y ≈ +0.50, x ≈ +0.16) by removing "
            "or splitting the dark wall splats crossing the opening (do NOT merely paint cream "
            "decals over intact wall splats — we verify both rendered A* connectivity AND that "
            "no opaque dark wall splats remain across the doorway) without knocking down the "
            "rest of the wall or damaging furniture."
        ),
        min_background_psnr_db=28.0,
    ),
    TopologyEditTaskSpec(
        task_id="campus_clear_roadblock",
        base_scene_name="city_campus_map_hd",
        variant_scene_name="city_campus_blocked_bridge_hd",
        mode="clear_roadblock",
        domain="campus",
        start_xy=(-0.44, -0.56),
        goal_xy=(-0.44, 0.56),
        edit_zone_key="barricade",
        instruction=(
            "A bright orange-red construction barricade near x ≈ -0.44, y ≈ -0.15 completely "
            "blocks the only bridge crossing the blue river. Surgically remove ONLY the barricade "
            "splats so traffic can cross the brown bridge cleanly from north (-0.44, -0.56) to "
            "south (-0.44, +0.56) without damaging the bridge deck, river, roads, or buildings."
        ),
        min_background_psnr_db=29.0,
    ),
    TopologyEditTaskSpec(
        task_id="campus_build_bridge",
        base_scene_name="city_campus_map_hd",
        variant_scene_name="city_campus_no_bridge_hd",
        mode="build_bridge",
        domain="campus",
        start_xy=(0.44, -0.56),
        goal_xy=(0.44, 0.56),
        edit_zone_key="east_bridge_zone",
        instruction=(
            "The winding blue river completely separates the north and south halves of the city "
            "campus — no bridge exists. Author and prepend new brown wooden/concrete bridge splats "
            "(RGB ≈ [0.64, 0.45, 0.24], high opacity ≈ 0.95) spanning cleanly across the river "
            "along the east avenue (x ≈ +0.44, connecting both banks cleanly across y ≈ [-0.14, +0.26]) "
            "so a pedestrian can walk from (0.44, -0.56) to (0.44, +0.56) without stepping on blue "
            "water or altering the rest of the map."
        ),
        min_background_psnr_db=28.0,
    ),
)

M2_FURNITURE_TASKS: tuple[FurnitureMoveTaskSpec, ...] = (
    FurnitureMoveTaskSpec(
        task_id="floorplan_move_red_sofa",
        scene_name="apartment_floorplan_hd",
        object_mask_key="sofa",
        drop_zone_key="kitchen_drop_zone",
        target_rgb=(0.84, 0.26, 0.22),
        target_center_xy=(0.48, -0.40),
        instruction=(
            "Find the coral-red L-shaped sofa splat cluster in the bottom-left living room "
            "(around x ∈ [-0.75, -0.30], y ∈ [0.30, 0.75]) and relocate it cleanly into the open "
            "top-right kitchen floor area centered around (x ≈ +0.48, y ≈ -0.40) between the "
            "teal counter and oak dining table by translating ONLY the sofa splats (preserving "
            "its shape/color, leaving no red remnants in the living room, and with zero collision "
            "against walls, counter, or dining table)."
        ),
        min_background_psnr_db=27.0,
    ),
)


def _xy_to_rc(x: float, y: float, height: int, width: int) -> tuple[int, int]:
    col = int(np.clip(round((x + 1.0) * 0.5 * (width - 1)), 0, width - 1))
    row = int(np.clip(round((y + 1.0) * 0.5 * (height - 1)), 0, height - 1))
    return row, col


def _rc_to_xy(row: int, col: int, height: int, width: int) -> tuple[float, float]:
    x = -1.0 + (2.0 * col + 1.0) / width
    y = -1.0 + (2.0 * row + 1.0) / height
    return float(x), float(y)


def solve_astar_grid(
    traversable_mask: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    clearance_px: int = 2,
    grid_stride: int = 2,
) -> tuple[bool, list[tuple[float, float]], float]:
    """Run exact 8-connected A* on a binary traversability mask with safety clearance."""
    mask = np.asarray(traversable_mask, dtype=bool)
    if clearance_px > 0:
        struct = np.ones((2 * clearance_px + 1, 2 * clearance_px + 1), dtype=bool)
        safe = binary_erosion(mask, structure=struct, border_value=False)
    else:
        safe = mask.copy()

    # Downsample by stride for fast exact search (<30ms at 128x128)
    s = max(1, int(grid_stride))
    grid = safe[::s, ::s]
    h, w = grid.shape
    sr, sc = _xy_to_rc(start_xy[0], start_xy[1], h, w)
    gr, gc = _xy_to_rc(goal_xy[0], goal_xy[1], h, w)

    # Allow start/goal themselves to be walkable if within 2px of walkable space
    if not grid[sr, sc]:
        found_s = False
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc]:
                    sr, sc = nr, nc
                    found_s = True
                    break
            if found_s:
                break
        if not found_s:
            return False, [], float("inf")
    if not grid[gr, gc]:
        found_g = False
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = gr + dr, gc + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc]:
                    gr, gc = nr, nc
                    found_g = True
                    break
            if found_g:
                break
        if not found_g:
            return False, [], float("inf")

    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )
    g_score = np.full((h, w), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(math.hypot(gr - sr, gc - sc), sr, sc)]
    closed = np.zeros((h, w), dtype=bool)

    while pq:
        _, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True
        if (r, c) == (gr, gc):
            # Reconstruct polyline in world coordinates
            cells = [(r, c)]
            cur = (r, c)
            while cur in parent:
                cur = parent[cur]
                cells.append(cur)
            cells.reverse()
            pts = [_rc_to_xy(rr, cc, h, w) for rr, cc in cells]
            length = sum(
                math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)
            )
            return True, pts, float(length)
        cur_g = g_score[r, c]
        for dr, dc, step_cost in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc] and grid[nr, nc]:
                cand_g = cur_g + step_cost
                if cand_g < g_score[nr, nc]:
                    g_score[nr, nc] = cand_g
                    parent[(nr, nc)] = (r, c)
                    f_val = cand_g + math.hypot(gr - nr, gc - nc)
                    heapq.heappush(pq, (f_val, nr, nc))

    return False, [], float("inf")


def classify_traversable_from_render(img: np.ndarray, domain: str) -> np.ndarray:
    """Classify walkable pixels purely from a rendered RGB image in [0, 1].

    Used to independently verify whether an agent's splat-space topological surgery
    genuinely opened a doorway, cleared a roadblock, or constructed a bridge.
    """
    arr = np.asarray(img, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    if domain == "floorplan":
        # Walkable = cream floor (0.93, 0.91, 0.86) or sage rug (0.68, 0.78, 0.68)
        d_floor = np.sqrt((r - 0.93) ** 2 + (g - 0.91) ** 2 + (b - 0.86) ** 2)
        d_rug = np.sqrt((r - 0.68) ** 2 + (g - 0.78) ** 2 + (b - 0.68) ** 2)
        return (d_floor < 0.24) | (d_rug < 0.20)

    if domain == "campus":
        # Walkable = park grass, asphalt road, yellow stripe, or brown/tan bridge
        # Explicitly EXCLUDE blue water, orange-red barricade, and buildings
        d_grass = np.sqrt((r - 0.36) ** 2 + (g - 0.64) ** 2 + (b - 0.33) ** 2)
        d_road = np.sqrt((r - 0.28) ** 2 + (g - 0.30) ** 2 + (b - 0.34) ** 2)
        d_stripe = np.sqrt((r - 0.94) ** 2 + (g - 0.82) ** 2 + (b - 0.22) ** 2)
        d_bridge = np.sqrt((r - 0.64) ** 2 + (g - 0.45) ** 2 + (b - 0.24) ** 2)
        is_water = (b > 0.50) & ((b - r) > 0.20)
        is_barricade = (r > 0.65) & ((r - b) > 0.40) & (g < 0.42)
        walkable_palette = (d_grass < 0.22) | (d_road < 0.14) | (d_stripe < 0.24) | (d_bridge < 0.22)
        return walkable_palette & (~is_water) & (~is_barricade)

    raise ValueError(f"Unknown navigation domain '{domain}'")


def build_pathfinding_prompt(spec: PathfindingTaskSpec) -> str:
    return (
        f"Splat-Space Pathfinding Task: navigate from Start {list(spec.start_xy)} to "
        f"Goal {list(spec.goal_xy)} directly from this 2D Gaussian Splat map.\n"
        f"Traversable areas: {spec.traversable_description}.\n"
        f"Impassable obstacles: {spec.obstacle_description}.\n"
        "Coordinate convention: x in [-1, 1] runs left-to-right, y in [-1, 1] runs top-to-bottom "
        "(y=-1 is top, y=+1 is bottom), and splat index 0 is composited in front.\n"
        "Sandbox persistence: each `exec_python` call runs in a fresh Python process — only "
        "`splats` and `scratch` persist. Do NOT modify `splats`; use Python to analyze the splat "
        "tensor and compute an obstacle-free waypoint polyline (e.g., via grid occupancy + A*/BFS/Dijkstra "
        "over splat centers/extents, without writing a forward Gaussian pixel renderer).\n"
        "When ready, call `finish` with STRICT JSON in `answer`: "
        '{"path": [[x0, y0], [x1, y1], ..., [xk, yk]]} where [x0, y0] is Start and [xk, yk] is Goal.'
    )


def build_topology_prompt(spec: TopologyEditTaskSpec) -> str:
    return (
        f"Splat-Space Topological Editing Task ({spec.mode}):\n"
        f"{spec.instruction}\n"
        "Coordinate convention: x in [-1, 1] runs left-to-right, y in [-1, 1] runs top-to-bottom "
        "(y=-1 is top, y=+1 is bottom), and splat index 0 is composited in front.\n"
        "Sandbox persistence: each `exec_python` call runs in a fresh Python process — only "
        "`splats` and `scratch` persist.\n"
        "Verification: after you call `finish`, we render your edited `splats` at 256x256, run an "
        f"independent A* pathfinder from {list(spec.start_xy)} to {list(spec.goal_xy)}, and check "
        "both path connectivity AND background PSNR on untouched areas. Gradient descent and "
        "hand-rolled forward pixel renderers are prohibited."
    )


def build_furniture_move_prompt(spec: FurnitureMoveTaskSpec) -> str:
    return (
        "Splat-Space Rigid Object Relocation Task:\n"
        f"{spec.instruction}\n"
        "Coordinate convention: x in [-1, 1] runs left-to-right, y in [-1, 1] runs top-to-bottom "
        "(y=-1 is top, y=+1 is bottom), and splat index 0 is composited in front.\n"
        "Sandbox persistence: each `exec_python` call runs in a fresh Python process — only "
        "`splats` and `scratch` persist. Gradient descent and forward pixel renderers are prohibited."
    )


def _extract_path_from_answer(answer: str | None) -> list[tuple[float, float]] | None:
    if not answer or not answer.strip():
        return None
    text = answer.strip()
    candidates = [text]
    for match in re.finditer(r"\{[\s\S]*\}", text):
        candidates.append(match.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("path"), list):
            pts: list[tuple[float, float]] = []
            valid = True
            for item in obj["path"]:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    pts.append((float(item[0]), float(item[1])))
                else:
                    valid = False
                    break
            if valid and len(pts) >= 2:
                return pts
    return None


def score_pathfinding(
    target_spec: TargetSceneSpec,
    task_spec: PathfindingTaskSpec,
    answer: str | None,
) -> dict[str, Any]:
    """Deterministically grade a splat-space pathfinding answer against ground-truth A*."""
    trav = target_spec.region_masks["traversable"]
    h, w = trav.shape
    opt_ok, opt_path, opt_len = solve_astar_grid(
        trav, task_spec.start_xy, task_spec.goal_xy, clearance_px=3, grid_stride=2
    )
    assert opt_ok, f"Ground-truth A* failed on {task_spec.task_id}"

    pts = _extract_path_from_answer(answer)
    if pts is None:
        return {
            "task_id": task_spec.task_id,
            "parsed": False,
            "success": False,
            "collision_free": False,
            "endpoints_ok": False,
            "optimality_ratio": 0.0,
            "optimal_length": round(opt_len, 4),
            "agent_length": None,
            "n_waypoints": 0,
            "valid_sample_fraction": 0.0,
            "agent_path": [],
            "optimal_path": opt_path,
        }

    start_err = math.hypot(pts[0][0] - task_spec.start_xy[0], pts[0][1] - task_spec.start_xy[1])
    goal_err = math.hypot(pts[-1][0] - task_spec.goal_xy[0], pts[-1][1] - task_spec.goal_xy[1])
    endpoints_ok = start_err <= 0.12 and goal_err <= 0.12

    # Densify polyline uniformly by Euclidean arc length (prevents zero-length duplicate
    # waypoint padding from inflating valid_sample_fraction across a wall/river crossing).
    step_ds = 0.005
    total_samples = 0
    valid_samples = 0
    cur_invalid_run = 0
    max_invalid_run = 0
    agent_len = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len <= 1e-9:
            continue
        agent_len += seg_len
        n_samp = max(2, math.ceil(seg_len / step_ds) + 1)
        ts = np.linspace(0.0, 1.0, n_samp, endpoint=(i == len(pts) - 2))
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        for xx, yy in zip(xs, ys, strict=True):
            total_samples += 1
            is_valid = False
            if -1.0 <= xx <= 1.0 and -1.0 <= yy <= 1.0:
                rr, cc = _xy_to_rc(float(xx), float(yy), h, w)
                is_valid = bool(trav[rr, cc])
            if is_valid:
                valid_samples += 1
                cur_invalid_run = 0
            else:
                cur_invalid_run += 1
                if cur_invalid_run > max_invalid_run:
                    max_invalid_run = cur_invalid_run

    valid_frac = valid_samples / max(total_samples, 1)
    max_invalid_len = max_invalid_run * step_ds
    # Require >=99% valid AND never penetrate an obstacle for more than 0.02 world units
    # (~2.5px at 256x256, catching any wall/river crossing regardless of total path length).
    collision_free = (valid_frac >= 0.99) and (max_invalid_len <= 0.02)
    success = bool(endpoints_ok and collision_free and agent_len > 0.0)
    raw_length_ratio = (opt_len / agent_len) if success else 0.0
    opt_ratio = min(1.0, raw_length_ratio) if success else 0.0
    return {
        "task_id": task_spec.task_id,
        "parsed": True,
        "success": success,
        "collision_free": collision_free,
        "endpoints_ok": endpoints_ok,
        "start_error": round(start_err, 4),
        "goal_error": round(goal_err, 4),
        "optimality_ratio": round(opt_ratio, 4),
        "raw_length_ratio": round(raw_length_ratio, 4),
        "optimal_length": round(opt_len, 4),
        "agent_length": round(agent_len, 4),
        "n_waypoints": len(pts),
        "valid_sample_fraction": round(valid_frac, 4),
        "max_invalid_run_length": round(max_invalid_len, 4),
        "agent_path": pts,
        "optimal_path": opt_path,
    }


def _count_blocking_splats_on_probe(
    scene: SplatScene2D,
    probe_pts: np.ndarray,
    splat_mask: np.ndarray,
    *,
    alpha_thresh: float = 0.25,
) -> int:
    """Count splats in `splat_mask` whose Gaussian alpha exceeds `alpha_thresh` on any probe point."""
    idx = np.where(splat_mask)[0]
    if len(idx) == 0 or len(probe_pts) == 0:
        return 0
    m = scene.means[idx]
    sc = scene.scales[idx]
    rot = scene.rotations[idx]
    op = scene.opacities[idx]
    ct = np.cos(rot)
    st = np.sin(rot)
    # (P, K, 2)
    d = probe_pts[:, None, :] - m[None, :, :]
    u = d[..., 0] * ct[None, :] + d[..., 1] * st[None, :]
    v = -d[..., 0] * st[None, :] + d[..., 1] * ct[None, :]
    d2 = (u / np.maximum(sc[None, :, 0], 1e-4)) ** 2 + (v / np.maximum(sc[None, :, 1], 1e-4)) ** 2
    alpha = op[None, :] * np.exp(-0.5 * np.minimum(d2, 50.0))
    return int(np.sum(np.max(alpha, axis=0) >= alpha_thresh))


def score_topological_edit(
    variant_spec: TargetSceneSpec,
    task_spec: TopologyEditTaskSpec,
    before_scene: SplatScene2D,
    after_scene: SplatScene2D,
    *,
    size: int = 256,
) -> dict[str, Any]:
    """Independently score a topological splat edit via post-render A*, geometry checks, and bg PSNR."""
    before_img = render_2dgs(before_scene, height=size, width=size)
    after_img = render_2dgs(after_scene, height=size, width=size)

    before_trav = classify_traversable_from_render(before_img, task_spec.domain)
    after_trav = classify_traversable_from_render(after_img, task_spec.domain)

    clearance = max(1, size // 96)
    stride = 2 if size >= 128 else 1
    before_ok, _, _ = solve_astar_grid(
        before_trav, task_spec.start_xy, task_spec.goal_xy, clearance_px=clearance, grid_stride=stride
    )
    after_ok, after_path, after_len = solve_astar_grid(
        after_trav, task_spec.start_xy, task_spec.goal_xy, clearance_px=clearance, grid_stride=stride
    )

    edit_zone = variant_spec.region_masks[task_spec.edit_zone_key]
    bg_mask = ~edit_zone
    bg_psnr = compute_psnr(before_img[bg_mask], after_img[bg_mask])
    bg_preserved = bg_psnr >= task_spec.min_background_psnr_db

    # Verify the unlocked A* path actually traverses the intended edit_zone (blocks off-zone tunnels)
    path_zone_hits = 0
    if after_ok and after_path:
        for px, py in after_path:
            rr, cc = _xy_to_rc(px, py, size, size)
            if bool(edit_zone[rr, cc]):
                path_zone_hits += 1
    path_uses_edit_zone = path_zone_hits >= 2

    # Underlying splat-geometry / palette integrity checks (blocks front-layer decals & grass bridges)
    geometry_ok = True
    remaining_blocking_splats = 0
    bridge_palette_fraction: float | None = None

    if task_spec.mode == "open_doorway":
        lum = (
            0.299 * after_scene.colors[:, 0]
            + 0.587 * after_scene.colors[:, 1]
            + 0.114 * after_scene.colors[:, 2]
        )
        dark_wall = (after_scene.opacities > 0.20) & (lum < 0.35)
        ys = np.linspace(0.44, 0.56, 9, dtype=np.float32)
        probe = np.stack([np.full_like(ys, 0.16), ys], axis=1)
        remaining_blocking_splats = _count_blocking_splats_on_probe(
            after_scene, probe, dark_wall, alpha_thresh=0.35
        )
        geometry_ok = remaining_blocking_splats == 0
    elif task_spec.mode == "clear_roadblock":
        c = after_scene.colors
        # Distinguish vivid red barricade (g <= 0.26) from warm orange-brown timber splats (g >= 0.30)
        is_red_barricade = (
            (after_scene.opacities > 0.20)
            & (c[:, 0] > 0.78)
            & (c[:, 1] < 0.27)
            & ((c[:, 0] - c[:, 2]) > 0.50)
        )
        xs = np.linspace(-0.50, -0.38, 5, dtype=np.float32)
        ys = np.linspace(-0.19, -0.11, 5, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        probe = np.stack([gx.ravel(), gy.ravel()], axis=1)
        remaining_blocking_splats = _count_blocking_splats_on_probe(
            after_scene, probe, is_red_barricade, alpha_thresh=0.35
        )
        geometry_ok = remaining_blocking_splats == 0
    elif task_spec.mode == "build_bridge":
        # Path pixels crossing previously-water pixels inside east_bridge_zone must be bridge-colored
        # (warm brown/tan timber or gray concrete/road), not green park grass.
        before_water = (before_img[..., 2] > 0.50) & ((before_img[..., 2] - before_img[..., 0]) > 0.20)
        d_bridge = np.sqrt(
            (after_img[..., 0] - 0.64) ** 2
            + (after_img[..., 1] - 0.45) ** 2
            + (after_img[..., 2] - 0.24) ** 2
        )
        d_road = np.sqrt(
            (after_img[..., 0] - 0.28) ** 2
            + (after_img[..., 1] - 0.30) ** 2
            + (after_img[..., 2] - 0.34) ** 2
        )
        is_bridge_or_deck = (d_bridge < 0.28) | (d_road < 0.16)
        water_path_total = 0
        water_path_deck = 0
        if after_ok and after_path:
            for px, py in after_path:
                rr, cc = _xy_to_rc(px, py, size, size)
                if bool(edit_zone[rr, cc]) and bool(before_water[rr, cc]):
                    water_path_total += 1
                    if bool(is_bridge_or_deck[rr, cc]):
                        water_path_deck += 1
        bridge_palette_fraction = (
            (water_path_deck / water_path_total) if water_path_total > 0 else 0.0
        )
        geometry_ok = water_path_total >= 2 and bridge_palette_fraction >= 0.70

    success = bool((not before_ok) and after_ok and bg_preserved and path_uses_edit_zone and geometry_ok)

    return {
        "task_id": task_spec.task_id,
        "mode": task_spec.mode,
        "success": success,
        "before_connected": before_ok,
        "after_connected": after_ok,
        "path_uses_edit_zone": path_uses_edit_zone,
        "geometry_ok": geometry_ok,
        "remaining_blocking_splats": remaining_blocking_splats,
        "bridge_palette_fraction": round(bridge_palette_fraction, 4) if bridge_palette_fraction is not None else None,
        "background_psnr_db": round(bg_psnr, 3),
        "background_preserved": bg_preserved,
        "after_path_length": round(after_len, 4) if after_ok else None,
        "n_splats_before": before_scene.n_splats,
        "n_splats_after": after_scene.n_splats,
        "after_path": after_path,
    }


def score_furniture_move(
    target_spec: TargetSceneSpec,
    task_spec: FurnitureMoveTaskSpec,
    before_scene: SplatScene2D,
    after_scene: SplatScene2D,
    *,
    size: int = 256,
) -> dict[str, Any]:
    """Score rigid SE(2) object relocation directly on rendered pixels, enforcing zero obstacle collision."""
    before_img = render_2dgs(before_scene, height=size, width=size)
    after_img = render_2dgs(after_scene, height=size, width=size)

    tr, tg, tb = task_spec.target_rgb

    def _color_mask(im: np.ndarray) -> np.ndarray:
        dist = np.sqrt((im[..., 0] - tr) ** 2 + (im[..., 1] - tg) ** 2 + (im[..., 2] - tb) ** 2)
        return dist < 0.24

    red_before = _color_mask(before_img)
    red_after = _color_mask(after_img)

    old_zone = target_spec.region_masks[task_spec.object_mask_key]
    drop_zone = target_spec.region_masks[task_spec.drop_zone_key]
    other_obstacles = target_spec.region_masks["obstacles"] & (~old_zone)

    orig_px = max(1, int(np.sum(red_before & old_zone)))
    rem_old_px = int(np.sum(red_after & old_zone))
    old_cleared_frac = 1.0 - (rem_old_px / orig_px)

    new_mask = red_after & drop_zone
    new_px = int(np.sum(new_mask))
    area_ratio = new_px / orig_px

    collision_px = int(np.sum(red_after & (~red_before) & other_obstacles))
    collision_frac = collision_px / orig_px
    collision_free = collision_frac <= 0.03

    if new_px > 0:
        rows, cols = np.nonzero(new_mask)
        cx_px, cy_px = float(np.mean(cols)), float(np.mean(rows))
        cx, cy = _rc_to_xy(round(cy_px), round(cx_px), size, size)
        centroid_err = math.hypot(cx - task_spec.target_center_xy[0], cy - task_spec.target_center_xy[1])
    else:
        cx, cy = float("nan"), float("nan")
        centroid_err = float("inf")

    bg_mask = ~(old_zone | drop_zone)
    bg_psnr = compute_psnr(before_img[bg_mask], after_img[bg_mask])

    old_ok = old_cleared_frac >= 0.85
    new_ok = (0.50 <= area_ratio <= 1.60) and (centroid_err <= 0.18)
    bg_ok = bg_psnr >= task_spec.min_background_psnr_db
    success = bool(old_ok and new_ok and bg_ok and collision_free)

    return {
        "task_id": task_spec.task_id,
        "success": success,
        "old_cleared_fraction": round(old_cleared_frac, 4),
        "new_area_ratio": round(area_ratio, 4),
        "centroid_error": round(centroid_err, 4) if math.isfinite(centroid_err) else None,
        "new_centroid_xy": [round(cx, 3), round(cy, 3)] if math.isfinite(cx) else None,
        "collision_pixels": collision_px,
        "collision_fraction": round(collision_frac, 4),
        "collision_free": collision_free,
        "background_psnr_db": round(bg_psnr, 3),
        "background_preserved": bg_ok,
        "n_splats_before": before_scene.n_splats,
        "n_splats_after": after_scene.n_splats,
    }


def _draw_polyline_on_pil(
    im: Image.Image,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 3,
) -> None:
    if len(pts) < 2:
        return
    draw = ImageDraw.Draw(im)
    w, h = im.size
    px_pts = [(_xy_to_rc(x, y, h, w)[1], _xy_to_rc(x, y, h, w)[0]) for x, y in pts]
    draw.line(px_pts, fill=color, width=width)


def _draw_markers(
    im: Image.Image,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> None:
    draw = ImageDraw.Draw(im)
    w, h = im.size
    sr, sc = _xy_to_rc(start_xy[0], start_xy[1], h, w)
    gr, gc = _xy_to_rc(goal_xy[0], goal_xy[1], h, w)
    rad = max(5, w // 36)
    draw.ellipse((sc - rad, sr - rad, sc + rad, sr + rad), fill=(34, 197, 94), outline=(255, 255, 255), width=2)
    draw.rectangle((gc - rad, gr - rad, gc + rad, gr + rad), fill=(250, 204, 21), outline=(17, 24, 39), width=2)


def save_m2_visual_sheet(
    *,
    before_img: np.ndarray,
    after_img: np.ndarray,
    out_path: Path,
    title: str,
    left_label: str = "Before",
    right_label: str = "After",
    start_xy: tuple[float, float] | None = None,
    goal_xy: tuple[float, float] | None = None,
    left_path: list[tuple[float, float]] | None = None,
    right_path: list[tuple[float, float]] | None = None,
    right_path_color: tuple[int, int, int] = (34, 211, 238),
) -> Path:
    """Save a crisp 3-panel (Before | After | 3x Abs Diff) navigation sheet with A*/path overlays."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = before_img.shape
    diff_vis = np.clip(np.abs(after_img - before_img) * 3.0, 0.0, 1.0)

    def _to_pil(arr: np.ndarray) -> Image.Image:
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="RGB")

    p_left = _to_pil(before_img)
    p_right = _to_pil(after_img)
    p_diff = _to_pil(diff_vis)

    if left_path:
        _draw_polyline_on_pil(p_left, left_path, (34, 211, 238), width=3)
    if right_path:
        _draw_polyline_on_pil(p_right, right_path, right_path_color, width=3)
    if start_xy and goal_xy:
        _draw_markers(p_left, start_xy, goal_xy)
        _draw_markers(p_right, start_xy, goal_xy)

    pad = 12
    hdr = 42
    canvas = Image.new("RGB", (w * 3 + pad * 4, h + hdr + pad * 2), color=(22, 24, 29))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(242, 244, 248))
    labels = [left_label, right_label, "3x Abs Diff"]
    for idx, (panel, lbl) in enumerate(zip((p_left, p_right, p_diff), labels, strict=True)):
        x0 = pad + idx * (w + pad)
        draw.text((x0, 26), lbl, fill=(185, 194, 208))
        canvas.paste(panel, (x0, hdr + pad))
    canvas.save(out_path)
    return out_path

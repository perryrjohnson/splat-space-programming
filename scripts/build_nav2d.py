"""Build the 256px floorplan navigation & topology (~450-splat) dataset and verify offline A* invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from splat_space.benchmarks import (
    build_target_scene,
    inject_clean_control,
    inject_in_distribution_floaters,
    inject_semantic_intruder,
    run_all_repair_baselines,
)
from splat_space.benchmarks.navigation import (
    M2_FURNITURE_TASKS,
    M2_PATHFINDING_TASKS,
    M2_TOPOLOGY_TASKS,
    classify_traversable_from_render,
    save_m2_visual_sheet,
    score_furniture_move,
    score_topological_edit,
    solve_astar_grid,
)
from splat_space.gs2d import SplatScene2D, compute_psnr, fit_2dgs, render_2dgs, save_render
from splat_space.sandbox.executor import scene_sha256

M2_SCENES: list[tuple[str, int, int]] = [
    ("apartment_floorplan_hd", 450, 201),
    ("apartment_floorplan_sealed_hd", 450, 202),
    ("city_campus_map_hd", 460, 203),
    ("city_campus_blocked_bridge_hd", 460, 204),
    ("city_campus_no_bridge_hd", 460, 205),
]


def _save_rgb_png(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _build_barricade_overlay_scene(clean_campus: SplatScene2D) -> SplatScene2D:
    """Prepend 12 crisp orange-red barricade splats on top of the intact fitted west bridge.

    Guarantees that surgically deleting ONLY the barricade splats exposes a complete,
    traversable timber bridge deck underneath (no prompt-vs-scene contradiction).
    """
    y_bridge_center = float(-0.04 + 0.12 * np.sin(2.5 * (-0.44)))
    xs = np.linspace(-0.55, -0.33, 6, dtype=np.float32)
    ys = np.array([y_bridge_center - 0.025, y_bridge_center + 0.025], dtype=np.float32)
    pts = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
    n = len(pts)
    bar_scales = np.tile(np.array([0.032, 0.026], dtype=np.float32), (n, 1))
    bar_rots = np.zeros(n, dtype=np.float32)
    bar_ops = np.full(n, 0.96, dtype=np.float32)
    bar_cols = np.tile(np.array([0.94, 0.16, 0.12], dtype=np.float32), (n, 1))
    return SplatScene2D(
        means=np.concatenate([pts, clean_campus.means], axis=0),
        scales=np.concatenate([bar_scales, clean_campus.scales], axis=0),
        rotations=np.concatenate([bar_rots, clean_campus.rotations], axis=0),
        opacities=np.concatenate([bar_ops, clean_campus.opacities], axis=0),
        colors=np.concatenate([bar_cols, clean_campus.colors], axis=0),
        background=clean_campus.background,
    )


def build_m2_dataset(
    out_dir: Path,
    *,
    size: int = 256,
    steps: int = 420,
    batch_pixels: int = 4096,
    reuse_from: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "version": out_dir.name,
        "size": size,
        "fit_steps": steps,
        "batch_pixels": batch_pixels,
        "scenes": {},
        "verification": {},
    }

    fitted_scenes: dict[str, Any] = {}
    specs: dict[str, Any] = {}

    for name, n_splats, seed in M2_SCENES:
        spec = build_target_scene(name, height=size, width=size)
        specs[name] = spec

        if name == "city_campus_blocked_bridge_hd":
            # Build by overlaying removable barricade splats onto the intact clean campus bridge
            sc = _build_barricade_overlay_scene(fitted_scenes["city_campus_map_hd"])
            rendered = render_2dgs(sc, height=size, width=size)
            psnr = compute_psnr(spec.image, rendered)
            mse = float(np.mean((spec.image - rendered) ** 2))
            fitted_scenes[name] = sc
            n_actual = sc.n_splats
            print(f"[{name:30s}] overlaid 12 barricade splats onto clean bridge ({n_actual} splats) -> PSNR={psnr:.2f} dB")
        elif (
            reuse_from is not None
            and (reuse_from / name / "clean.npz").exists()
        ):
            sc = SplatScene2D.load_npz(reuse_from / name / "clean.npz")
            rendered = render_2dgs(sc, height=size, width=size)
            psnr = compute_psnr(spec.image, rendered)
            mse = float(np.mean((spec.image - rendered) ** 2))
            fitted_scenes[name] = sc
            n_actual = sc.n_splats
            print(f"[{name:30s}] reused clean fit from {reuse_from.name} ({n_actual} splats) -> PSNR={psnr:.2f} dB")
        else:
            fit_res = fit_2dgs(
                spec.image,
                n_splats=n_splats,
                steps=steps,
                lr=0.045,
                seed=seed,
                background=spec.background,
                batch_pixels=batch_pixels,
            )
            sc = fit_res.scene
            psnr = fit_res.final_psnr
            mse = fit_res.final_mse
            fitted_scenes[name] = sc
            n_actual = sc.n_splats
            print(f"[{name:30s}] fitted {n_actual} splats @ {size}x{size} -> PSNR={psnr:.2f} dB")

        sdir = out_dir / name
        sdir.mkdir(parents=True, exist_ok=True)
        _save_rgb_png(spec.image, sdir / "target.png")
        sc.save_npz(sdir / "clean.npz")
        save_render(sc, sdir / "clean_render.png", height=size, width=size)
        manifest["scenes"][name] = {
            "category": spec.category,
            "description": spec.description,
            "n_splats": n_actual,
            "fit_seed": seed,
            "clean_sha256": scene_sha256(sc),
            "fit_psnr": round(psnr, 3),
            "fit_mse": round(mse, 6),
            "defects": {},
        }

    # Build 256px repair defects on the two primary HD scenes (including cross-scene semantic_intruder)
    donor_pairs = {
        "apartment_floorplan_hd": "city_campus_map_hd",
        "city_campus_map_hd": "apartment_floorplan_hd",
    }
    for s_idx, (sname, donor_name) in enumerate(donor_pairs.items()):
        clean = fitted_scenes[sname]
        donor = fitted_scenes[donor_name]
        spec = specs[sname]
        sdir = out_dir / sname

        defect_bms = {
            "hard_floaters": inject_in_distribution_floaters(
                clean, seed=3001 + s_idx * 31, severity="severe", count=35
            ),
            "semantic_intruder_v2": inject_semantic_intruder(
                clean, seed=3101 + s_idx * 31, severity="severe", donor_scene=donor, count=16
            ),
            "clean_control": inject_clean_control(clean, seed=3201 + s_idx * 31),
        }
        for dname, bm in defect_bms.items():
            ddir = sdir / "defects" / dname
            ddir.mkdir(parents=True, exist_ok=True)
            bm.corrupted_scene.save_npz(ddir / "corrupted.npz")
            save_render(bm.corrupted_scene, ddir / "corrupted_render.png", height=size, width=size)
            np.save(ddir / "defect_mask.npy", bm.defect_mask)
            baselines = run_all_repair_baselines(bm, target_image=spec.image, height=size, width=size)
            manifest["scenes"][sname]["defects"][dname] = {
                "injection_seed": bm.seed,
                "corrupted_sha256": scene_sha256(bm.corrupted_scene),
                "metadata": bm.metadata,
                "baselines": [b.to_dict() for b in baselines],
            }
            best = max(
                [b for b in baselines if not b.name.startswith("oracle_")],
                key=lambda b: b.mse_reduction_ratio if b.mse_reduction_ratio is not None else -1e9,
            )
            f1_b = best.defect_recovery.f1 if best.defect_recovery else 0.0
            if dname == "semantic_intruder_v2":
                # Guarantee zero boundary-clipping oracle leak (no repeated exact coordinates)
                inj_m = bm.corrupted_scene.means[bm.defect_mask]
                _, x_cnt = np.unique(np.round(inj_m[:, 0], 5), return_counts=True)
                _, y_cnt = np.unique(np.round(inj_m[:, 1], 5), return_counts=True)
                assert int(np.max(x_cnt)) <= 1 and int(np.max(y_cnt)) <= 1, (
                    f"Duplicate/clipped coordinate leak in {sname}/{dname}!"
                )
            print(
                f"  defect {sname}/{dname:20s}: best baseline={best.name} "
                f"(F1={f1_b:.2f}, MSEred={best.mse_reduction_ratio:+.2f})"
            )

    # Verify offline A* invariants on ALL pathfinding & topology tasks!
    print("\n--- Offline A* Connectivity Verification ---")
    preview_dir = out_dir / "_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    for ptask in M2_PATHFINDING_TASKS:
        spec = specs[ptask.scene_name]
        ok, opt_path, opt_len = solve_astar_grid(
            spec.region_masks["traversable"],
            ptask.start_xy,
            ptask.goal_xy,
            clearance_px=3,
            grid_stride=2,
        )
        manifest["verification"][ptask.task_id] = {
            "gt_connected": ok,
            "optimal_length": round(opt_len, 4) if ok else None,
        }
        print(f"  pathfind {ptask.task_id:32s}: connected={ok}, opt_len={opt_len:.3f}")
        assert ok, f"Ground-truth pathfinding task {ptask.task_id} must be connected!"
        clean_img = render_2dgs(fitted_scenes[ptask.scene_name], height=size, width=size)
        save_m2_visual_sheet(
            before_img=spec.image,
            after_img=clean_img,
            out_path=preview_dir / f"preview_{ptask.task_id}.png",
            title=f"Navigation Preview: {ptask.task_id} | opt_len={opt_len:.2f}",
            left_label="Target + GT A*",
            right_label="Fitted 256px 2DGS + GT A*",
            start_xy=ptask.start_xy,
            goal_xy=ptask.goal_xy,
            left_path=opt_path,
            right_path=opt_path,
        )

    topo_clearance = max(1, size // 96)
    for ttask in M2_TOPOLOGY_TASKS:
        v_img = render_2dgs(fitted_scenes[ttask.variant_scene_name], height=size, width=size)
        b_img = render_2dgs(fitted_scenes[ttask.base_scene_name], height=size, width=size)
        v_trav = classify_traversable_from_render(v_img, ttask.domain)
        b_trav = classify_traversable_from_render(b_img, ttask.domain)
        v_ok, _, _ = solve_astar_grid(
            v_trav, ttask.start_xy, ttask.goal_xy, clearance_px=topo_clearance, grid_stride=2
        )
        b_ok, b_path, b_len = solve_astar_grid(
            b_trav, ttask.start_xy, ttask.goal_xy, clearance_px=topo_clearance, grid_stride=2
        )
        manifest["verification"][ttask.task_id] = {
            "variant_before_connected": v_ok,
            "base_reference_connected": b_ok,
            "base_path_length": round(b_len, 4) if b_ok else None,
        }
        print(
            f"  topology {ttask.task_id:32s}: before_connected={v_ok} (expect False) "
            f"| reference_open_connected={b_ok}"
        )
        assert not v_ok, f"Topology task {ttask.task_id} MUST be disconnected before editing!"
        if ttask.mode == "clear_roadblock":
            # Verify pure deletion of the 12 barricade splats passes the hardened scorer
            v_sc = fitted_scenes[ttask.variant_scene_name]
            cleared = SplatScene2D(
                means=v_sc.means[12:].copy(),
                scales=v_sc.scales[12:].copy(),
                rotations=v_sc.rotations[12:].copy(),
                opacities=v_sc.opacities[12:].copy(),
                colors=v_sc.colors[12:].copy(),
                background=v_sc.background,
            )
            ev_rb = score_topological_edit(specs[ttask.variant_scene_name], ttask, v_sc, cleared, size=size)
            assert ev_rb["success"], f"Barricade deletion must pass hardened scorer: {ev_rb}"
            print(f"    -> verified pure barricade deletion: PASS (bgPSNR={ev_rb['background_psnr_db']:.1f} dB)")
        save_m2_visual_sheet(
            before_img=v_img,
            after_img=b_img,
            out_path=preview_dir / f"preview_{ttask.task_id}.png",
            title=f"Topology Preview: {ttask.task_id} (before_ok={v_ok} | ref_ok={b_ok})",
            left_label="Initial Disconnected Fit",
            right_label="Reference Open Fit",
            start_xy=ttask.start_xy,
            goal_xy=ttask.goal_xy,
            right_path=b_path if b_ok else None,
        )

    # Verify rigid SE(2) furniture relocation is geometrically feasible with ZERO collision!
    for ftask in M2_FURNITURE_TASKS:
        fp_sc = fitted_scenes[ftask.scene_name]
        fp_spec = specs[ftask.scene_name]
        c = fp_sc.colors
        m = fp_sc.means
        sofa_mask = (
            (c[:, 0] > 0.55)
            & (c[:, 1] < 0.42)
            & (c[:, 2] < 0.38)
            & (m[:, 0] >= -0.78)
            & (m[:, 0] <= -0.28)
            & (m[:, 1] >= 0.28)
            & (m[:, 1] <= 0.78)
        )
        moved = fp_sc.copy()
        w_s = fp_sc.opacities[sofa_mask] * np.prod(fp_sc.scales[sofa_mask], axis=1)
        cur_cen = (m[sofa_mask] * w_s[:, None]).sum(axis=0) / max(float(w_s.sum()), 1e-6)
        delta = np.asarray(ftask.target_center_xy, dtype=np.float32) - cur_cen
        moved.means[sofa_mask] += delta[None, :]
        ev_f = score_furniture_move(fp_spec, ftask, fp_sc, moved, size=size)
        manifest["verification"][ftask.task_id] = ev_f
        print(
            f"  furniture {ftask.task_id:31s}: feasible={ev_f['success']} "
            f"clr={ev_f['old_cleared_fraction']:.2f} coll={ev_f['collision_fraction']:.4f} "
            f"bgPSNR={ev_f['background_psnr_db']:.1f} dB"
        )
        assert ev_f["success"], f"Furniture task {ftask.task_id} must be cleanly solvable: {ev_f}"

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n256px navigation dataset built cleanly at {out_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 256px floorplan navigation 2DGS benchmark dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/gs2d_m2_hd"))
    parser.add_argument("--reuse-from", type=Path, default=None)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=420)
    parser.add_argument("--batch-pixels", type=int, default=4096)
    args = parser.parse_args()
    build_m2_dataset(
        args.out_dir,
        size=args.size,
        steps=args.steps,
        batch_pixels=args.batch_pixels,
        reuse_from=args.reuse_from,
    )


if __name__ == "__main__":
    main()

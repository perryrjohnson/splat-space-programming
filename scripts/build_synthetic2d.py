"""Deterministically generate and fit the synthetic 2DGS repair dataset + baseline scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from splat_space.benchmarks import (
    SCENE_NAMES,
    build_target_scene,
    inject_clean_control,
    inject_color_smear,
    inject_floaters,
    inject_glare_needles,
    inject_in_distribution_floaters,
    inject_mixed_artifacts,
    inject_semantic_intruder,
    run_all_repair_baselines,
)
from splat_space.gs2d import fit_2dgs, save_render
from splat_space.sandbox.executor import scene_sha256

DEFECT_INJECTORS = {
    "clean_control": inject_clean_control,
    "floaters": inject_floaters,
    "hard_floaters": inject_in_distribution_floaters,
    "glare_needles": inject_glare_needles,
    "color_smear": inject_color_smear,
    "semantic_intruder": inject_semantic_intruder,
    "mixed_artifacts": inject_mixed_artifacts,
}

# Varied per-scene clean splat counts prevent agents from inferring injected counts from a fixed N.
SCENE_SPLAT_OFFSETS: dict[str, int] = {
    "park_river_map": 0,
    "street_intersection": 6,
    "floorplan_studio": 12,
    "coastal_harbor": -4,
    "stop_sign": 8,
    "compass_rose": -6,
}


def _save_rgb_png(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="RGB").save(path)


def build_dataset(
    out_dir: Path,
    *,
    version: str = "gs2d_v2",
    scenes: tuple[str, ...] = SCENE_NAMES,
    size: int = 64,
    n_splats: int = 110,
    steps: int = 360,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "version": version,
        "size": size,
        "base_n_splats": n_splats,
        "fit_steps": steps,
        "seed": seed,
        "scenes": {},
    }

    for idx, scene_name in enumerate(scenes):
        spec = build_target_scene(scene_name, height=size, width=size)
        scene_seed = seed + idx * 101
        scene_n_splats = max(32, n_splats + SCENE_SPLAT_OFFSETS.get(scene_name, 0))
        fit_res = fit_2dgs(
            spec.image,
            n_splats=scene_n_splats,
            steps=steps,
            seed=scene_seed,
            background=spec.background,
        )

        scene_dir = out_dir / scene_name
        scene_dir.mkdir(parents=True, exist_ok=True)
        _save_rgb_png(spec.image, scene_dir / "target.png")
        fit_res.scene.save_npz(scene_dir / "clean.npz")
        save_render(fit_res.scene, scene_dir / "clean_render.png", height=size, width=size)

        defects_summary: dict = {}
        for d_idx, (defect_name, injector) in enumerate(DEFECT_INJECTORS.items()):
            inj_seed = scene_seed + 1000 + d_idx * 17
            bm = injector(fit_res.scene, seed=inj_seed, severity="medium")
            d_dir = scene_dir / "defects" / defect_name
            d_dir.mkdir(parents=True, exist_ok=True)
            bm.corrupted_scene.save_npz(d_dir / "corrupted.npz")
            save_render(bm.corrupted_scene, d_dir / "corrupted_render.png", height=size, width=size)
            np.save(d_dir / "defect_mask.npy", bm.defect_mask)

            baselines = run_all_repair_baselines(
                bm, target_image=spec.image, height=size, width=size
            )
            defects_summary[defect_name] = {
                "injection_seed": inj_seed,
                "corrupted_sha256": scene_sha256(bm.corrupted_scene),
                "metadata": bm.metadata,
                "baselines": [b.to_dict() for b in baselines],
            }

        manifest["scenes"][scene_name] = {
            "category": spec.category,
            "description": spec.description,
            "n_splats": scene_n_splats,
            "fit_seed": scene_seed,
            "clean_sha256": scene_sha256(fit_res.scene),
            "fit_psnr": round(fit_res.final_psnr, 3),
            "fit_mse": round(fit_res.final_mse, 6),
            "defects": defects_summary,
        }
        print(
            f"[{scene_name}] fitted {scene_n_splats} splats ({steps} steps) -> "
            f"PSNR={fit_res.final_psnr:.2f} dB"
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Print concise calibration summary across defect types (using MSE reduction + F1!)
    print("\n--- Baseline Calibration (mean MSE reduction / F1 vs clean render) ---")
    print(
        f"{'defect':<18} {'del10%':>11} {'combined':>11} {'knn_prune':>11} "
        f"{'knn_repair':>11} {'oracle_cln':>11}"
    )
    for defect_name in DEFECT_INJECTORS:
        cols = []
        for bname in (
            "delete_first_10pct",
            "combined_heuristic",
            "knn_color_outlier_prune",
            "knn_color_repair",
            "oracle_restore_clean",
        ):
            reds, f1s = [], []
            for s_info in manifest["scenes"].values():
                by_name = {b["name"]: b for b in s_info["defects"][defect_name]["baselines"]}
                reds.append(by_name[bname]["mse_reduction_ratio"])
                f1s.append((by_name[bname].get("defect_recovery") or {}).get("f1", 0.0))
            cols.append(f"{np.mean(reds):+4.2f}/{np.mean(f1s):.2f}")
        print(f"{defect_name:<18} " + " ".join(f"{c:>11}" for c in cols))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seeded 2DGS benchmark dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/gs2d_v2"))
    parser.add_argument("--version", type=str, default="gs2d_v2")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--n-splats", type=int, default=110)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(
        args.out_dir,
        version=args.version,
        size=args.size,
        n_splats=args.n_splats,
        steps=args.steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

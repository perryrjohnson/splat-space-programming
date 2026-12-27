"""Cost-capped, crash-safe frontier canary benchmark runner with resume support.

Loads pre-fitted scenes and defects from `data/gs2d_v2/`, previews estimated spend
(`--dry-run`), runs a hard-capped `run_benchmark_sweep` in fair interleaved order,
saves/scores each episode immediately as it finishes (`--resume` supported), never
scores `api_error` runs as F1=0, and writes immutable audit bundles.

Examples:
    # Preview the frontier-open canary matrix & estimated cost ($0)
    uv run python scripts/run_synthetic2d.py --preset frontier-open --dry-run

    # Verify the full pipeline end-to-end with the $0 heuristic mock agent
    uv run python scripts/run_synthetic2d.py --preset mock

    # Run the frontier-open canary with matched medium reasoning effort & $7 cap
    uv run python scripts/run_synthetic2d.py --preset frontier-open --reasoning-effort medium --max-cost-usd 7.00

    # Resume an interrupted canary directory without re-running completed episodes
    uv run python scripts/run_synthetic2d.py --preset frontier-open --out-dir outputs/canaries/<dir> --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from splat_space.benchmarks import (
    SCENE_NAMES,
    CorruptedBenchmark,
    apply_gauge_symmetry_transform,
    baseline_combined_heuristic,
    build_target_scene,
)
from splat_space.benchmarks.tasks import build_exp2_prompt, score_exp2_repair
from splat_space.gs2d import SplatScene2D, render_2dgs
from splat_space.io_utils import atomic_write_json as _atomic_write_json
from splat_space.models import (
    CostBudget,
    create_adapter,
    estimate_episode_cost,
    get_model_pricing,
    load_dotenv_if_present,
)
from splat_space.runner import SweepEpisodeOutcome, SweepEpisodeTask, run_benchmark_sweep
from splat_space.sandbox import RunAuditLogger, SandboxConfig, SplatSandbox
from splat_space.viz import save_repair_contact_sheet

PRESETS: dict[str, dict[str, Any]] = {
    "frontier-open": {
        "models": [
            "anthropic:claude-haiku-5-5",
            "fireworks:deepseek-v4p1-flash",
            "fireworks:kimi-k3p1-pro",
            "gemini:gemini-4-neon",
            "anthropic:claude-opus-5-5",
            "openai:gpt-6.3-astra",
        ],
        "default_max_cost_usd": 7.00,
        "default_max_episode_cost_usd": 1.50,
    },
    "mock": {
        "models": ["mock:heuristic"],
        "default_max_cost_usd": 0.0,
        "default_max_episode_cost_usd": 0.0,
    },
}


def _load_corrupted_benchmark(
    dataset_dir: Path,
    scene_name: str,
    defect_name: str,
    manifest: dict[str, Any],
) -> CorruptedBenchmark:
    scene_dir = dataset_dir / scene_name
    d_dir = scene_dir / "defects" / defect_name
    clean = SplatScene2D.load_npz(scene_dir / "clean.npz")
    corrupted = SplatScene2D.load_npz(d_dir / "corrupted.npz")
    mask = np.load(d_dir / "defect_mask.npy").astype(bool)
    d_info = manifest["scenes"][scene_name]["defects"][defect_name]
    meta = dict(d_info.get("metadata", {}))
    inj_seed = int(d_info.get("injection_seed", manifest.get("seed", 42)))
    return CorruptedBenchmark(
        clean_scene=clean,
        corrupted_scene=corrupted,
        defect_type=defect_name,
        severity="medium",
        seed=inj_seed,
        defect_mask=mask,
        metadata=meta,
    )


def _print_cost_preview(
    models: list[str],
    scenes: list[str],
    defects: list[str],
    render_budgets: list[int],
    *,
    render_px: int,
    max_cost_usd: float,
    max_episode_cost_usd: float,
) -> None:
    n_cells = len(scenes) * len(defects)
    total_std = 0.0
    total_reas = 0.0
    print(
        f"\nCanary Matrix: {len(models)} models x {len(scenes)} scene(s) x "
        f"{len(defects)} defect(s) x {len(render_budgets)} render budget(s) = "
        f"{len(models) * n_cells * len(render_budgets)} episodes"
    )
    print(
        f"Scenes: {scenes} | Defects: {defects} | Render budgets: {render_budgets} "
        f"| VLM PNG size: {render_px}x{render_px}"
    )
    print(f"Hard Kill-Switch: sweep <= ${max_cost_usd:.2f}, episode <= ${max_episode_cost_usd:.2f}\n")
    print(f"{'Model':<32} {'In/Out $/1M':>13} {'Eps':>4} {'Est (Std)':>11} {'Est (Reas)':>11}")
    print("-" * 76)
    for m in models:
        pricing = get_model_pricing(m, strict=True)
        assert pricing is not None
        m_std = 0.0
        m_reas = 0.0
        for rb in render_budgets:
            turns = 8 if rb == 0 else min(15, 7 + rb)
            est_std = estimate_episode_cost(
                m, turns=turns, renders=rb, render_size=render_px, output_tokens_per_turn=450
            )
            est_reas = estimate_episode_cost(
                m, turns=turns, renders=rb, render_size=render_px, output_tokens_per_turn=1300
            )
            m_std += n_cells * est_std.uncached_cost_usd
            m_reas += n_cells * est_reas.uncached_cost_usd
        total_std += m_std
        total_reas += m_reas
        rate_str = f"${pricing.input_per_mtok:.2f}/${pricing.output_per_mtok:.2f}"
        print(
            f"{m:<32} {rate_str:>13} {n_cells * len(render_budgets):>4} "
            f"${m_std:>10.3f} ${m_reas:>10.3f}"
        )
    print("-" * 76)
    print(f"{'TOTAL':<51} ${total_std:>10.3f} ${total_reas:>10.3f}\n")


def _compute_harness_config_hash(
    *,
    sandbox_config: SandboxConfig,
    adapter_config: dict[str, Any],
    dataset_version: Any,
    defect_type: str,
    prompt_text: str,
    placebo_scene_name: str | None = None,
    gauge_transform: bool = False,
) -> str:
    payload = {
        "sandbox_config": asdict(sandbox_config),
        "adapter_config": adapter_config,
        "dataset_version": dataset_version,
        "defect_type": defect_type,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "placebo_scene_name": placebo_scene_name,
        "gauge_transform": gauge_transform,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a hard-capped Splat-Space frontier canary.")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="frontier-open",
        help="Model set preset (default: frontier-open).",
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--scenes", nargs="+", default=["park_river_map"])
    parser.add_argument(
        "--defects",
        nargs="+",
        default=["hard_floaters", "color_smear", "clean_control"],
        help="Defects to evaluate (default: hard_floaters color_smear clean_control).",
    )
    parser.add_argument("--render-budgets", nargs="+", type=int, default=[0, 3])
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-output-chars", type=int, default=4000)
    parser.add_argument("--display-scale", type=int, default=4)
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="medium",
        help="Matched reasoning effort / thinking level across providers (default: medium; use 'none' for provider default).",
    )
    parser.add_argument(
        "--render-first",
        action="store_true",
        help="Append a workflow hint advising the agent to call render_scene first when renders > 0.",
    )
    parser.add_argument(
        "--placebo-render",
        action="store_true",
        help="Causal visual-grounding control: render a deterministic mismatched scene on render_scene calls.",
    )
    parser.add_argument(
        "--gauge-transform",
        action="store_true",
        help="Apply an exact render-invariant gauge symmetry transform (90 deg axis swap + pi flip) to initial splats.",
    )
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--max-episode-cost-usd", type=float, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/gs2d_v2"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip task_ids that already have a matching, cleanly scored evaluation.json in --out-dir.",
    )
    parser.add_argument(
        "--allow-mismatched-resume",
        action="store_true",
        help="Allow --resume even when prior runs have a different harness_config_hash.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv_if_present()

    preset = PRESETS[args.preset]
    models: list[str] = args.models or list(preset["models"])
    effort = None if args.reasoning_effort.lower() in ("none", "default", "") else args.reasoning_effort
    max_cost_usd = (
        args.max_cost_usd if args.max_cost_usd is not None else preset["default_max_cost_usd"]
    )
    max_episode_cost_usd = (
        args.max_episode_cost_usd
        if args.max_episode_cost_usd is not None
        else preset["default_max_episode_cost_usd"]
    )

    manifest_path = args.dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing dataset manifest at {manifest_path}. "
            "Run `uv run splat-space build synthetic2d` (or `scripts/build_synthetic2d.py`) first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    size = int(manifest["size"])

    _print_cost_preview(
        models,
        args.scenes,
        args.defects,
        args.render_budgets,
        render_px=size * max(1, args.display_scale),
        max_cost_usd=max_cost_usd,
        max_episode_cost_usd=max_episode_cost_usd,
    )
    if args.dry_run:
        return

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sweep_dir = args.out_dir or (Path("outputs/canaries") / f"{ts}_{args.preset}")
    sweep_dir.mkdir(parents=True, exist_ok=True)
    summary_path = sweep_dir / "canary_summary.json"

    benchmarks: dict[tuple[str, str], CorruptedBenchmark] = {}
    specs = {s: build_target_scene(s, height=size, width=size) for s in args.scenes}
    placebo_scenes_by_name: dict[str, tuple[str, SplatScene2D]] = {}
    all_manifest_scenes = list(manifest.get("scenes", {}).keys()) or list(SCENE_NAMES)
    for s in args.scenes:
        if args.placebo_render:
            idx = all_manifest_scenes.index(s) if s in all_manifest_scenes else 0
            other_name = all_manifest_scenes[(idx + 1) % len(all_manifest_scenes)]
            other_clean = SplatScene2D.load_npz(args.dataset_dir / other_name / "clean.npz")
            placebo_scenes_by_name[s] = (other_name, other_clean)
        for d in args.defects:
            bm = _load_corrupted_benchmark(args.dataset_dir, s, d, manifest)
            if args.gauge_transform:
                # Apply the exact same gauge transform to both clean & corrupted splats so
                # ground-truth matching & rendering remain exact while parameter coords rotate.
                g_seed = bm.seed + 777
                g_corr = apply_gauge_symmetry_transform(bm.corrupted_scene, seed=g_seed)
                # For in-place defects (same splat count), apply identical seed to clean_scene
                g_clean = (
                    apply_gauge_symmetry_transform(bm.clean_scene, seed=g_seed)
                    if bm.clean_scene.n_splats == bm.corrupted_scene.n_splats
                    else bm.clean_scene
                )
                bm = CorruptedBenchmark(
                    defect_type=bm.defect_type,
                    severity=bm.severity,
                    seed=bm.seed,
                    corrupted_scene=g_corr,
                    clean_scene=g_clean,
                    defect_mask=bm.defect_mask,
                    metadata={**bm.metadata, "gauge_transform_seed": g_seed},
                )
            benchmarks[(s, d)] = bm

    tasks: list[SweepEpisodeTask] = []
    loggers_by_task: dict[str, RunAuditLogger] = {}
    sandboxes_by_task: dict[str, SplatSandbox] = {}
    resumed_rows: list[dict[str, Any]] = []

    adapter_cfg_by_model: dict[str, dict[str, Any]] = {}
    for m in models:
        preview_adapter = create_adapter(
            m,
            reasoning_effort=effort,
            native_tool_history=True,
        )
        adapter_cfg_by_model[m] = preview_adapter.config_summary()

    # Outer loop: (scene, defect, render_budget) -> inner loop: models (fair across providers!)
    for scene_name in args.scenes:
        for defect_name in args.defects:
            bm = benchmarks[(scene_name, defect_name)]
            for max_renders in args.render_budgets:
                prompt_txt = build_exp2_prompt(defect_hint=None)
                if args.render_first and max_renders > 0:
                    prompt_txt += (
                        "\nWorkflow guidance: since you have render budget > 0, call "
                        "`render_scene` FIRST to visually inspect the scene before running "
                        "Python edits, so you do not mistake real scene objects for defects."
                    )
                cfg = SandboxConfig(
                    max_renders=max_renders,
                    max_exec_steps=args.max_turns,
                    max_output_chars=args.max_output_chars,
                    render_height=size,
                    render_width=size,
                    render_display_scale=args.display_scale,
                    block_self_render=True,  # Always block self-rendering to prevent r>0 confounds
                )
                for model_spec in models:
                    safe_model = model_spec.replace(":", "_").replace("/", "_")
                    task_id = f"{safe_model}__{scene_name}__{defect_name}__r{max_renders}"
                    run_dir = sweep_dir / task_id
                    adapter_cfg_preview = adapter_cfg_by_model[model_spec]
                    placebo_pair = placebo_scenes_by_name.get(scene_name)
                    placebo_name = placebo_pair[0] if (placebo_pair and max_renders > 0) else None
                    placebo_obj = placebo_pair[1] if (placebo_pair and max_renders > 0) else None
                    cfg_hash = _compute_harness_config_hash(
                        sandbox_config=cfg,
                        adapter_config=adapter_cfg_preview,
                        dataset_version=manifest.get("version"),
                        defect_type=bm.defect_type,
                        prompt_text=prompt_txt,
                        placebo_scene_name=placebo_name,
                        gauge_transform=bool(args.gauge_transform),
                    )
                    if args.resume and (run_dir / "evaluation.json").exists():
                        prior = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
                        ev = prior.get("evaluation", {})
                        prior_stop = ev.get("stopped_reason", "resumed")
                        if prior_stop in ("api_error", "cost_budget_exceeded") or not ev.get("scored", True):
                            print(f"Re-running incomplete prior episode {task_id} (stopped={prior_stop}).")
                        else:
                            if not args.allow_mismatched_resume:
                                mf_path = run_dir / "manifest.json"
                                prior_hash = None
                                if mf_path.exists():
                                    mf = json.loads(mf_path.read_text(encoding="utf-8"))
                                    prior_hash = (mf.get("extra_metadata") or {}).get(
                                        "harness_config_hash"
                                    )
                                if prior_hash != cfg_hash:
                                    raise ValueError(
                                        f"Resume config mismatch for '{task_id}': prior hash="
                                        f"{prior_hash!r} != current hash={cfg_hash!r}. "
                                        "Start a fresh --out-dir or pass --allow-mismatched-resume."
                                    )
                            resumed_rows.append(
                                {
                                    "task_id": task_id,
                                    "model": model_spec,
                                    "scene": scene_name,
                                    "defect": defect_name,
                                    "max_renders": max_renders,
                                    "resumed": True,
                                    "scored": ev.get("scored", True),
                                    "completed": prior_stop == "finished",
                                    "mse_reduction_ratio": ev.get("mse_reduction_ratio"),
                                    "psnr_gain_db": ev.get("psnr_gain_db"),
                                    "defect_f1": (ev.get("defect_recovery") or {}).get("f1"),
                                    "localization_f1": (ev.get("defect_recovery") or {}).get(
                                        "localization_f1"
                                    ),
                                    "cost_usd": (ev.get("model_usage") or {}).get("cost_usd", 0.0),
                                    "stopped_reason": prior_stop,
                                    "harness_config_hash": cfg_hash,
                                }
                            )
                            continue

                    def _make_logger(
                        rd: Path = run_dir,
                        sn: str = scene_name,
                        ms: str = model_spec,
                        c: SandboxConfig = cfg,
                        b: CorruptedBenchmark = bm,
                        tid: str = task_id,
                        acfg: dict[str, Any] = adapter_cfg_preview,
                        chash: str = cfg_hash,
                        pname: str | None = placebo_name,
                    ) -> RunAuditLogger:
                        lg = RunAuditLogger(
                            rd,
                            experiment="canary_exp2_repair",
                            scene_name=sn,
                            model_name=ms,
                            seed=b.seed,
                            sandbox_config=c,
                            initial_scene=b.corrupted_scene,
                            adapter_config=acfg,
                            extra_metadata={
                                "dataset_version": manifest.get("version"),
                                "defect_type": b.defect_type,
                                "defect_meta": b.metadata,
                                "render_first_hint": bool(args.render_first and c.max_renders > 0),
                                "placebo_scene_name": pname,
                                "gauge_transform": bool(args.gauge_transform),
                                "harness_config_hash": chash,
                            },
                        )
                        loggers_by_task[tid] = lg
                        return lg

                    def _make_sandbox(
                        rd: Path = run_dir,
                        c: SandboxConfig = cfg,
                        b: CorruptedBenchmark = bm,
                        tid: str = task_id,
                        p_scene: SplatScene2D | None = placebo_obj,
                    ) -> SplatSandbox:
                        sb = SplatSandbox(
                            b.corrupted_scene,
                            config=c,
                            render_dir=rd / "renders",
                            placebo_scene=p_scene,
                        )
                        sandboxes_by_task[tid] = sb
                        return sb

                    def _make_adapter(
                        budget: CostBudget | None,
                        ms: str = model_spec,
                        eff: str | None = effort,
                    ):
                        return create_adapter(
                            ms,
                            reasoning_effort=eff,
                            native_tool_history=True,
                            cost_budget=budget,
                        )

                    tasks.append(
                        SweepEpisodeTask(
                            task_id=task_id,
                            adapter_factory=_make_adapter,
                            sandbox_factory=_make_sandbox,
                            task_prompt=prompt_txt,
                            logger_factory=_make_logger,
                            max_turns=args.max_turns,
                            metadata={
                                "model": model_spec,
                                "scene": scene_name,
                                "defect": defect_name,
                                "max_renders": max_renders,
                                "render_first_hint": bool(args.render_first and max_renders > 0),
                                "placebo_scene_name": placebo_name,
                                "gauge_transform": bool(args.gauge_transform),
                                "harness_config_hash": cfg_hash,
                            },
                        )
                    )

    rows: list[dict[str, Any]] = list(resumed_rows)
    if resumed_rows:
        print(f"Resumed {len(resumed_rows)} already-completed episodes from {sweep_dir}.")

    print(
        f"{'Model':<28} {'Defect':<17} {'R':>3} {'Turns':>5} "
        f"{'MSEred':>7} {'F1':>6} {'Cost':>8} {'Status':<20}"
    )
    print("-" * 102)

    def _on_episode_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        bm = benchmarks[(meta["scene"], meta["defect"])]
        spec = specs[meta["scene"]]
        lg = loggers_by_task[outcome.task_id]
        sb = sandboxes_by_task[outcome.task_id]

        is_unscored = outcome.episode.stopped_reason in ("api_error", "cost_budget_exceeded")
        if is_unscored:
            evaluation: dict[str, Any] = {
                "scored": False,
                "completed": False,
                "defect_type": bm.defect_type,
                "stopped_reason": outcome.episode.stopped_reason,
                "error": outcome.episode.error,
                "model_usage": outcome.usage,
            }
            mse_red_str = "   CAP" if outcome.episode.stopped_reason == "cost_budget_exceeded" else "   ERR"
            f1_str = "   CAP" if outcome.episode.stopped_reason == "cost_budget_exceeded" else "   ERR"
            row: dict[str, Any] = {
                "task_id": outcome.task_id,
                **meta,
                "scored": False,
                "completed": False,
                "turns": outcome.episode.n_turns,
                "renders_used": outcome.episode.renders_used,
                "mse_reduction_ratio": None,
                "psnr_gain_db": None,
                "defect_f1": None,
                "localization_f1": None,
                "cost_usd": outcome.episode.cost_usd,
                "stopped_reason": outcome.episode.stopped_reason,
                "error": outcome.episode.error,
                "usage": outcome.usage,
            }
        else:
            evaluation = score_exp2_repair(
                bm,
                outcome.episode.final_scene,
                target_image=spec.image,
                size=size,
            )
            evaluation["scored"] = True
            evaluation["completed"] = outcome.episode.stopped_reason == "finished"
            evaluation["model_usage"] = outcome.usage
            evaluation["stopped_reason"] = outcome.episode.stopped_reason
            save_repair_contact_sheet(
                target_img=spec.image,
                clean_fit_img=render_2dgs(bm.clean_scene, height=size, width=size),
                corrupted_img=render_2dgs(bm.corrupted_scene, height=size, width=size),
                heuristic_img=render_2dgs(
                    baseline_combined_heuristic(bm.corrupted_scene), height=size, width=size
                ),
                repaired_img=render_2dgs(outcome.episode.final_scene, height=size, width=size),
                out_path=lg.run_dir / "contact_sheet.png",
                title=(
                    f"{meta['scene']} ({meta['defect']}) | {meta['model']} | "
                    f"r={outcome.episode.renders_used}/{meta['max_renders']} | "
                    f"${outcome.episode.cost_usd:.3f}"
                ),
            )
            mse_red = evaluation["mse_reduction_ratio"]
            f1 = evaluation["defect_recovery"]["f1"]
            mse_red_str = f"{mse_red:>+7.3f}"
            f1_str = f"{f1:>6.3f}"
            row = {
                "task_id": outcome.task_id,
                **meta,
                "scored": True,
                "completed": outcome.episode.stopped_reason == "finished",
                "turns": outcome.episode.n_turns,
                "renders_used": outcome.episode.renders_used,
                "mse_reduction_ratio": mse_red,
                "psnr_gain_db": evaluation["psnr_gain_db"],
                "defect_f1": f1,
                "localization_f1": evaluation["defect_recovery"].get("localization_f1"),
                "best_non_llm_baseline": evaluation["best_non_llm_baseline"],
                "cost_usd": outcome.episode.cost_usd,
                "stopped_reason": outcome.episode.stopped_reason,
                "usage": outcome.usage,
            }

        lg.finalize(
            final_scene=outcome.episode.final_scene,
            budget=sb.budget,
            evaluation=evaluation,
            final_answer=outcome.episode.final_answer,
        )
        rows.append(row)
        print(
            f"{meta['model']:<28} {meta['defect']:<17} "
            f"{outcome.episode.renders_used}/{meta['max_renders']} "
            f"{outcome.episode.n_turns:>5} {mse_red_str} {f1_str} "
            f"${outcome.episode.cost_usd:>7.4f} {outcome.episode.stopped_reason:<20}",
            flush=True,
        )
        # Incremental atomic checkpoint after EVERY episode so Ctrl-C never loses paid results
        _atomic_write_json(
            summary_path,
            {
                "preset": args.preset,
                "dataset_version": manifest.get("version"),
                "reasoning_effort": effort,
                "status": "in_progress",
                "total_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
                "max_cost_usd": max_cost_usd,
                "rows": rows,
            },
        )

    sweep = run_benchmark_sweep(
        tasks,
        max_cost_usd=max_cost_usd,
        max_episode_cost_usd=max_episode_cost_usd,
        on_episode_complete=_on_episode_complete,
    )

    final_summary = {
        "preset": args.preset,
        "dataset_version": manifest.get("version"),
        "reasoning_effort": effort,
        "status": sweep.stopped_reason,
        "total_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
        "sweep_run_cost_usd": sweep.total_cost_usd,
        "max_cost_usd": sweep.max_cost_usd,
        "n_executed": len(sweep.outcomes),
        "n_resumed": len(resumed_rows),
        "n_skipped": len(sweep.skipped_task_ids),
        "skipped_task_ids": list(sweep.skipped_task_ids),
        "rows": rows,
    }
    _atomic_write_json(summary_path, final_summary)

    print("-" * 102)
    print(
        f"Canary finished ({sweep.stopped_reason}): "
        f"{len(sweep.outcomes)} executed, {len(resumed_rows)} resumed, "
        f"{len(sweep.skipped_task_ids)} skipped, "
        f"total spend=${sweep.total_cost_usd:.4f} / ${max_cost_usd:.2f}"
    )
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()

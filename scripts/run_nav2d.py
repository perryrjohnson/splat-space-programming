"""Cost-capped, crash-safe 256px floorplan navigation & topology benchmark runner.

Runs all four 256x256 (~450-500 splat) task families (repair, pathfinding, topology, relayout)
with per-sweep and per-episode hard USD caps, incremental checkpointing, config-hash resume,
and visual contact sheets with A* path overlays.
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
    CorruptedBenchmark,
    baseline_combined_heuristic,
    build_target_scene,
)
from splat_space.benchmarks.navigation import (
    M2_FURNITURE_TASKS,
    M2_PATHFINDING_TASKS,
    M2_TOPOLOGY_TASKS,
    build_furniture_move_prompt,
    build_pathfinding_prompt,
    build_topology_prompt,
    save_m2_visual_sheet,
    score_furniture_move,
    score_pathfinding,
    score_topological_edit,
)
from splat_space.benchmarks.tasks import build_exp2_prompt, score_exp2_repair
from splat_space.gs2d import SplatScene2D, render_2dgs
from splat_space.io_utils import atomic_write_json as _atomic_write_json
from splat_space.models import (
    CostBudget,
    create_adapter,
    load_dotenv_if_present,
)
from splat_space.runner import SweepEpisodeOutcome, SweepEpisodeTask, run_benchmark_sweep
from splat_space.sandbox import RunAuditLogger, SandboxConfig, SplatSandbox
from splat_space.viz import save_repair_contact_sheet


def _cfg_hash(cfg: SandboxConfig, acfg: dict[str, Any], prompt: str, task_id: str) -> str:
    blob = json.dumps(
        {
            "sandbox": asdict(cfg),
            "adapter": acfg,
            "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "task_id": task_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 256px floorplan navigation & topology 2DGS benchmark suite.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["repair", "pathfind", "topology", "furniture"],
        default=["repair", "pathfind", "topology", "furniture"],
    )
    parser.add_argument(
        "--repair-defects",
        nargs="+",
        default=["hard_floaters", "semantic_intruder_v2", "clean_control"],
    )
    parser.add_argument(
        "--repair-scenes",
        nargs="+",
        default=["apartment_floorplan_hd", "city_campus_map_hd"],
    )
    parser.add_argument("--pathfind-render-budgets", nargs="+", type=int, default=[0, 2])
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--max-output-chars", type=int, default=4000)
    parser.add_argument("--reasoning-effort", type=str, default="medium")
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--max-episode-cost-usd", type=float, default=0.80)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/gs2d_m2_hd"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv_if_present()

    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    size = int(manifest["size"])
    effort = None if args.reasoning_effort.lower() in ("none", "default", "") else args.reasoning_effort

    # Pre-load adapter configs once
    adapter_cfgs: dict[str, dict[str, Any]] = {}
    for m in args.models:
        a = create_adapter(m, reasoning_effort=effort)
        adapter_cfgs[m] = a.config_summary() if hasattr(a, "config_summary") else {"model": m}

    # Assemble flat list of episode specs
    episode_specs: list[dict[str, Any]] = []
    if "repair" in args.families:
        for sc in args.repair_scenes:
            for d in args.repair_defects:
                episode_specs.append(
                    {
                        "family": "repair",
                        "key": f"{sc}__{d}__r3",
                        "scene_name": sc,
                        "defect": d,
                        "max_renders": 3,
                    }
                )
    if "pathfind" in args.families:
        for ptask in M2_PATHFINDING_TASKS:
            for rb in args.pathfind_render_budgets:
                episode_specs.append(
                    {
                        "family": "pathfind",
                        "key": f"{ptask.task_id}__r{rb}",
                        "ptask": ptask,
                        "max_renders": rb,
                    }
                )
    if "topology" in args.families:
        for ttask in M2_TOPOLOGY_TASKS:
            episode_specs.append(
                {
                    "family": "topology",
                    "key": f"{ttask.task_id}__r3",
                    "ttask": ttask,
                    "max_renders": 3,
                }
            )
    if "furniture" in args.families:
        for ftask in M2_FURNITURE_TASKS:
            episode_specs.append(
                {
                    "family": "furniture",
                    "key": f"{ftask.task_id}__r3",
                    "ftask": ftask,
                    "max_renders": 3,
                }
            )

    print(
        f"\nM2 HD Matrix: {len(args.models)} model(s) x {len(episode_specs)} task(s) = "
        f"{len(args.models) * len(episode_specs)} episodes @ native {size}x{size}"
    )
    print(f"Hard Kill-Switch: sweep <= ${args.max_cost_usd:.2f}, episode <= ${args.max_episode_cost_usd:.2f}")
    if args.dry_run:
        for sp in episode_specs:
            print(f"  - [{sp['family']:9s}] {sp['key']} (r={sp['max_renders']})")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "m2_summary.json"

    # Cache loaded scenes & target specs
    target_specs: dict[str, Any] = {}

    def _get_spec(name: str) -> Any:
        if name not in target_specs:
            target_specs[name] = build_target_scene(name, height=size, width=size)
        return target_specs[name]

    tasks: list[SweepEpisodeTask] = []
    loggers_by_task: dict[str, RunAuditLogger] = {}
    sandboxes_by_task: dict[str, SplatSandbox] = {}
    context_by_task: dict[str, dict[str, Any]] = {}
    resumed_rows: list[dict[str, Any]] = []

    for sp in episode_specs:
        for model_spec in args.models:
            safe_m = model_spec.replace(":", "_").replace("/", "_")
            task_id = f"{safe_m}__{sp['family']}__{sp['key']}"
            run_dir = args.out_dir / task_id
            max_renders = int(sp["max_renders"])
            cfg = SandboxConfig(
                max_renders=max_renders,
                max_exec_steps=args.max_turns,
                max_output_chars=args.max_output_chars,
                max_splats=900,
                render_height=size,
                render_width=size,
                render_display_scale=1,  # Native 256x256 PNGs!
                block_self_render=True,
            )

            fam = sp["family"]
            if fam == "repair":
                sc_name = sp["scene_name"]
                defect = sp["defect"]
                clean_sc = SplatScene2D.load_npz(args.dataset_dir / sc_name / "clean.npz")
                corr_sc = SplatScene2D.load_npz(
                    args.dataset_dir / sc_name / "defects" / defect / "corrupted.npz"
                )
                dmask = np.load(args.dataset_dir / sc_name / "defects" / defect / "defect_mask.npy")
                dinfo = manifest["scenes"][sc_name]["defects"][defect]
                bm = CorruptedBenchmark(
                    defect_type=defect,
                    severity="severe",
                    seed=int(dinfo["injection_seed"]),
                    corrupted_scene=corr_sc,
                    clean_scene=clean_sc,
                    defect_mask=dmask,
                    metadata=dinfo["metadata"],
                )
                init_scene = corr_sc
                prompt = build_exp2_prompt(defect_hint=None)
                ctx: dict[str, Any] = {"family": fam, "bm": bm, "scene_name": sc_name, "defect": defect}
            elif fam == "pathfind":
                ptask = sp["ptask"]
                init_scene = SplatScene2D.load_npz(args.dataset_dir / ptask.scene_name / "clean.npz")
                prompt = build_pathfinding_prompt(ptask)
                ctx = {"family": fam, "ptask": ptask, "scene_name": ptask.scene_name}
            elif fam == "topology":
                ttask = sp["ttask"]
                init_scene = SplatScene2D.load_npz(
                    args.dataset_dir / ttask.variant_scene_name / "clean.npz"
                )
                prompt = build_topology_prompt(ttask)
                ctx = {"family": fam, "ttask": ttask, "scene_name": ttask.variant_scene_name, "init_scene": init_scene}
            else:
                ftask = sp["ftask"]
                init_scene = SplatScene2D.load_npz(args.dataset_dir / ftask.scene_name / "clean.npz")
                prompt = build_furniture_move_prompt(ftask)
                ctx = {"family": fam, "ftask": ftask, "scene_name": ftask.scene_name, "init_scene": init_scene}

            acfg = adapter_cfgs[model_spec]
            chash = _cfg_hash(cfg, acfg, prompt, task_id)

            if args.resume and (run_dir / "evaluation.json").exists():
                prior = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
                prior_meta = (
                    json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                    if (run_dir / "manifest.json").exists()
                    else {}
                )
                prior_hash = (prior_meta.get("extra_metadata") or {}).get("harness_config_hash")
                ev = prior.get("evaluation", {})
                pstop = ev.get("stopped_reason", "resumed")
                if (
                    prior_hash == chash
                    and pstop not in ("api_error", "cost_budget_exceeded")
                    and ev.get("scored", True)
                ):
                    resumed_rows.append(
                        {
                            "task_id": task_id,
                            "model": model_spec,
                            "family": fam,
                            "key": sp["key"],
                            "max_renders": max_renders,
                            "harness_config_hash": chash,
                            "scored": True,
                            "resumed": True,
                            "turns": int(prior.get("total_events") or 0),
                            "renders_used": int((prior.get("render_budget") or {}).get("used") or 0),
                            "primary_score": ev.get("primary_score"),
                            "success": ev.get("success"),
                            "cost_usd": (ev.get("model_usage") or {}).get("cost_usd", 0.0),
                            "stopped_reason": pstop,
                            "details": {
                                k: v
                                for k, v in ev.items()
                                if k
                                in (
                                    "mse_reduction_ratio",
                                    "background_psnr_db",
                                    "after_connected",
                                    "geometry_ok",
                                    "remaining_blocking_splats",
                                    "collision_free",
                                    "collision_fraction",
                                    "old_cleared_fraction",
                                    "centroid_error",
                                    "raw_length_ratio",
                                )
                            },
                        }
                    )
                    continue
                # Archive prior failed/mismatched attempt so immutable logs are never mixed or clobbered
                if run_dir.exists():
                    arch_root = args.out_dir / "_archived_attempts"
                    arch_root.mkdir(parents=True, exist_ok=True)
                    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
                    run_dir.rename(arch_root / f"{run_dir.name}__{ts_tag}")

            context_by_task[task_id] = ctx

            def _make_logger(
                rd: Path = run_dir,
                sn: str = ctx["scene_name"],
                ms: str = model_spec,
                c: SandboxConfig = cfg,
                isc: SplatScene2D = init_scene,
                tid: str = task_id,
                a_cfg: dict[str, Any] = acfg,
                ch: str = chash,
                f_name: str = fam,
            ) -> RunAuditLogger:
                lg = RunAuditLogger(
                    rd,
                    experiment=f"m2_{f_name}",
                    scene_name=sn,
                    model_name=ms,
                    seed=0,
                    sandbox_config=c,
                    initial_scene=isc,
                    adapter_config=a_cfg,
                    extra_metadata={"dataset_version": "gs2d_m2_hd", "harness_config_hash": ch},
                )
                loggers_by_task[tid] = lg
                return lg

            def _make_sandbox(
                rd: Path = run_dir,
                c: SandboxConfig = cfg,
                isc: SplatScene2D = init_scene,
                tid: str = task_id,
            ) -> SplatSandbox:
                sb = SplatSandbox(isc, config=c, render_dir=rd / "renders")
                sandboxes_by_task[tid] = sb
                return sb

            def _make_adapter(
                budget: CostBudget | None,
                ms: str = model_spec,
                eff: str | None = effort,
            ):
                return create_adapter(ms, reasoning_effort=eff, cost_budget=budget)

            tasks.append(
                SweepEpisodeTask(
                    task_id=task_id,
                    adapter_factory=_make_adapter,
                    sandbox_factory=_make_sandbox,
                    task_prompt=prompt,
                    logger_factory=_make_logger,
                    max_turns=args.max_turns,
                    metadata={
                        "model": model_spec,
                        "family": fam,
                        "key": sp["key"],
                        "max_renders": max_renders,
                        "harness_config_hash": chash,
                    },
                )
            )

    rows: list[dict[str, Any]] = list(resumed_rows)
    if resumed_rows:
        print(f"Resumed {len(resumed_rows)} episodes from {args.out_dir}.")

    print(f"{'Model':<26} {'Fam':<9} {'Task':<36} {'R':>3} {'T':>3} {'Score':>7} {'OK':>4} {'Cost':>7} {'Status'}")
    print("-" * 114)

    def _on_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        tid = outcome.task_id
        ctx = context_by_task[tid]
        lg = loggers_by_task[tid]
        fam = ctx["family"]
        unscored = outcome.episode.stopped_reason in ("api_error", "cost_budget_exceeded")

        if unscored:
            evaluation: dict[str, Any] = {
                "scored": False,
                "family": fam,
                "stopped_reason": outcome.episode.stopped_reason,
                "error": outcome.episode.error,
                "model_usage": outcome.usage,
            }
            p_score = None
            ok_flag = False
            score_str = "   CAP" if outcome.episode.stopped_reason == "cost_budget_exceeded" else "   ERR"
        else:
            if fam == "repair":
                bm = ctx["bm"]
                spec = _get_spec(ctx["scene_name"])
                evaluation = score_exp2_repair(bm, outcome.episode.final_scene, target_image=spec.image, size=size)
                p_score = float(evaluation["defect_recovery"]["f1"])
                ok_flag = (p_score >= 0.70) if bm.defect_type != "clean_control" else (p_score == 1.0)
                save_repair_contact_sheet(
                    target_img=spec.image,
                    clean_fit_img=render_2dgs(bm.clean_scene, height=size, width=size),
                    corrupted_img=render_2dgs(bm.corrupted_scene, height=size, width=size),
                    heuristic_img=render_2dgs(baseline_combined_heuristic(bm.corrupted_scene), height=size, width=size),
                    repaired_img=render_2dgs(outcome.episode.final_scene, height=size, width=size),
                    out_path=lg.run_dir / "contact_sheet.png",
                    title=f"{ctx['scene_name']} ({ctx['defect']}) | {meta['model']} | F1={p_score:.2f} | ${outcome.episode.cost_usd:.3f}",
                    scale=1,
                )
            elif fam == "pathfind":
                ptask = ctx["ptask"]
                spec = _get_spec(ptask.scene_name)
                evaluation = score_pathfinding(spec, ptask, outcome.episode.final_answer)
                p_score = float(evaluation["optimality_ratio"])
                ok_flag = bool(evaluation["success"])
                sc_img = render_2dgs(outcome.episode.final_scene, height=size, width=size)
                save_m2_visual_sheet(
                    before_img=spec.image,
                    after_img=sc_img,
                    out_path=lg.run_dir / "contact_sheet.png",
                    title=f"{ptask.task_id} | {meta['model']} | r={outcome.episode.renders_used}/{meta['max_renders']} | ok={ok_flag} opt={p_score:.2f}",
                    left_label="Target + GT A*",
                    right_label=f"Agent Path ({'PASS' if ok_flag else 'FAIL'})",
                    start_xy=ptask.start_xy,
                    goal_xy=ptask.goal_xy,
                    left_path=evaluation.get("optimal_path"),
                    right_path=evaluation.get("agent_path"),
                    right_path_color=(34, 197, 94) if ok_flag else (239, 68, 68),
                )
                # Strip verbose polylines before dumping JSON summary
                evaluation.pop("optimal_path", None)
            elif fam == "topology":
                ttask = ctx["ttask"]
                v_spec = _get_spec(ttask.variant_scene_name)
                evaluation = score_topological_edit(
                    v_spec, ttask, ctx["init_scene"], outcome.episode.final_scene, size=size
                )
                p_score = 1.0 if evaluation["success"] else 0.0
                ok_flag = bool(evaluation["success"])
                b_img = render_2dgs(ctx["init_scene"], height=size, width=size)
                a_img = render_2dgs(outcome.episode.final_scene, height=size, width=size)
                save_m2_visual_sheet(
                    before_img=b_img,
                    after_img=a_img,
                    out_path=lg.run_dir / "contact_sheet.png",
                    title=f"{ttask.task_id} | {meta['model']} | ok={ok_flag} bgPSNR={evaluation['background_psnr_db']:.1f}dB | ${outcome.episode.cost_usd:.3f}",
                    left_label="Before (Blocked)",
                    right_label=f"After ({'UNLOCKED' if evaluation['after_connected'] else 'STILL BLOCKED'})",
                    start_xy=ttask.start_xy,
                    goal_xy=ttask.goal_xy,
                    right_path=evaluation.get("after_path"),
                    right_path_color=(34, 197, 94),
                )
                evaluation.pop("after_path", None)
            else:
                ftask = ctx["ftask"]
                spec = _get_spec(ftask.scene_name)
                evaluation = score_furniture_move(
                    spec, ftask, ctx["init_scene"], outcome.episode.final_scene, size=size
                )
                p_score = 1.0 if evaluation["success"] else 0.0
                ok_flag = bool(evaluation["success"])
                b_img = render_2dgs(ctx["init_scene"], height=size, width=size)
                a_img = render_2dgs(outcome.episode.final_scene, height=size, width=size)
                save_m2_visual_sheet(
                    before_img=b_img,
                    after_img=a_img,
                    out_path=lg.run_dir / "contact_sheet.png",
                    title=f"{ftask.task_id} | {meta['model']} | ok={ok_flag} clr={evaluation['old_cleared_fraction']:.2f} bgPSNR={evaluation['background_psnr_db']:.1f}dB",
                    left_label="Before (Sofa in Living)",
                    right_label=f"After ({'MOVED' if ok_flag else 'FAIL'})",
                )

            evaluation["scored"] = True
            evaluation["family"] = fam
            evaluation["primary_score"] = round(p_score, 4)
            evaluation["success"] = ok_flag
            evaluation["model_usage"] = outcome.usage
            evaluation["stopped_reason"] = outcome.episode.stopped_reason
            score_str = f"{p_score:>7.3f}"

        lg.finalize(
            final_scene=outcome.episode.final_scene,
            final_answer=outcome.episode.final_answer,
            budget=sandboxes_by_task[tid].budget,
            evaluation=evaluation,
        )
        row = {
            "task_id": tid,
            **meta,
            "scored": not unscored,
            "turns": outcome.episode.n_turns,
            "renders_used": outcome.episode.renders_used,
            "primary_score": p_score,
            "success": ok_flag,
            "cost_usd": outcome.episode.cost_usd,
            "stopped_reason": outcome.episode.stopped_reason,
            "details": {
                k: v
                for k, v in evaluation.items()
                if k
                in (
                    "mse_reduction_ratio",
                    "background_psnr_db",
                    "after_connected",
                    "geometry_ok",
                    "remaining_blocking_splats",
                    "collision_free",
                    "collision_fraction",
                    "old_cleared_fraction",
                    "centroid_error",
                    "raw_length_ratio",
                )
            },
        }
        rows.append(row)
        print(
            f"{meta['model']:<26} {fam:<9} {meta['key']:<36} "
            f"{outcome.episode.renders_used}/{meta['max_renders']} {outcome.episode.n_turns:>3} "
            f"{score_str} {'YES' if ok_flag else 'no ':>4} ${outcome.episode.cost_usd:>6.3f} {outcome.episode.stopped_reason}",
            flush=True,
        )
        _atomic_write_json(
            summary_path,
            {
                "dataset_version": "gs2d_m2_hd",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in rows), 6),
                "rows": rows,
            },
        )

    resumed_cost = sum(float(r.get("cost_usd") or 0.0) for r in resumed_rows)
    remaining_cap = max(0.0, args.max_cost_usd - resumed_cost)
    res = run_benchmark_sweep(
        tasks,
        max_cost_usd=remaining_cap,
        max_episode_cost_usd=args.max_episode_cost_usd,
        on_episode_complete=_on_complete,
    )
    print("-" * 114)
    print(
        f"256px navigation sweep finished ({res.stopped_reason}): {len(res.outcomes)} executed, "
        f"{len(resumed_rows)} resumed, {len(res.skipped_task_ids)} skipped, "
        f"spend=${res.total_cost_usd:.4f} / ${args.max_cost_usd:.2f}"
    )


if __name__ == "__main__":
    main()

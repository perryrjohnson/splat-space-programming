"""Cost-capped, crash-safe synthetic multi-view 3DGS benchmark runner.

Runs the 4-task 3DGS suite (`courtyard_3d_intruder`, `gallery_carve_3d_archway`,
`canyon_build_3d_bridge`, `studio_relocate_rotate_3d_sofa`) with active multi-view
camera selection, 6 held-out orbit grading cameras, 3D volumetric A* / collision / SO(3)
scoring, hard per-sweep and per-episode USD caps, and attempt-isolated `--resume`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from splat_space.gs3d.renderer import (
    make_agent_cameras,
    make_grading_cameras,
    render_3dgs,
    save_multiview_sheet,
)
from splat_space.gs3d.sandbox import RunAuditLogger3D, SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.scene import scene3d_sha256
from splat_space.gs3d.tasks import (
    M3_SCORER_VERSION,
    build_all_m3_tasks,
    build_m3_prompt,
    score_m3_build_bridge,
    score_m3_carve_archway,
    score_m3_intruder_repair,
    score_m3_se3_sofa,
)
from splat_space.io_utils import append_spend_ledger as _append_spend_ledger
from splat_space.io_utils import atomic_write_json as _atomic_write_json
from splat_space.io_utils import read_spend_ledger as _read_spend_ledger
from splat_space.models import CostBudget, create_adapter, load_dotenv_if_present
from splat_space.models.providers import SYSTEM_INSTRUCTIONS_3D, TOOL_SPECS_3D
from splat_space.runner import SweepEpisodeOutcome, SweepEpisodeTask, run_benchmark_sweep


def _cfg_hash(
    cfg: SandboxConfig3D,
    acfg: dict[str, Any],
    prompt: str,
    run_id: str,
    *,
    seed: int,
    scene_sha: str,
) -> str:
    blob = json.dumps(
        {
            "sandbox": asdict(cfg),
            "adapter": acfg,
            "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "system_sha": hashlib.sha256(SYSTEM_INSTRUCTIONS_3D.encode("utf-8")).hexdigest(),
            "tools_sha": hashlib.sha256(json.dumps(TOOL_SPECS_3D, sort_keys=True).encode("utf-8")).hexdigest(),
            "scorer_version": M3_SCORER_VERSION,
            "seed": seed,
            "initial_scene_sha256": scene_sha,
            "run_id": run_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _score_m3(task_spec: dict[str, Any], after_scene: Any, render_size: int = 160) -> dict[str, Any]:
    tid = task_spec["task_id"]
    if tid == "courtyard_3d_intruder":
        return score_m3_intruder_repair(task_spec, after_scene, render_size=render_size)
    if tid == "gallery_carve_3d_archway":
        return score_m3_carve_archway(task_spec, after_scene, render_size=render_size)
    if tid == "canyon_build_3d_bridge":
        return score_m3_build_bridge(task_spec, after_scene, render_size=render_size)
    if tid == "studio_relocate_rotate_3d_sofa":
        return score_m3_se3_sofa(task_spec, after_scene, render_size=render_size)
    raise ValueError(f"Unknown synthetic 3DGS task_id: {tid}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic multi-view 3DGS benchmark suite.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "courtyard_3d_intruder",
            "gallery_carve_3d_archway",
            "canyon_build_3d_bridge",
            "studio_relocate_rotate_3d_sofa",
        ],
    )
    parser.add_argument("--max-renders", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--render-size", type=int, default=192)
    parser.add_argument("--max-output-chars", type=int, default=4000)
    parser.add_argument("--reasoning-effort", type=str, default="medium")
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--max-episode-cost-usd", type=float, default=0.60)
    parser.add_argument("--seed-base", type=int, default=301)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv_if_present()

    effort = None if args.reasoning_effort.lower() in ("none", "default", "") else args.reasoning_effort
    all_specs = {t["task_id"]: t for t in build_all_m3_tasks(seed_base=args.seed_base)}
    selected_specs = [all_specs[tid] for tid in args.tasks]
    cam_names = tuple(make_agent_cameras(size=args.render_size).keys())

    adapter_cfgs: dict[str, dict[str, Any]] = {}
    for m in args.models:
        a = create_adapter(
            m,
            reasoning_effort=effort,
            system_instructions=SYSTEM_INSTRUCTIONS_3D,
            tool_specs=TOOL_SPECS_3D,
        )
        adapter_cfgs[m] = a.config_summary() if hasattr(a, "config_summary") else {"model": m}

    print(
        f"\nM3 Multi-View 3DGS Matrix: {len(args.models)} model(s) x {len(selected_specs)} task(s) = "
        f"{len(args.models) * len(selected_specs)} episodes @ {args.render_size}x{args.render_size} (r={args.max_renders})"
    )
    print(f"Hard Kill-Switch: sweep <= ${args.max_cost_usd:.2f}, episode <= ${args.max_episode_cost_usd:.2f}")
    if args.dry_run:
        for sp in selected_specs:
            print(f"  - [{sp['family']:11s}] {sp['task_id']} (N={sp['initial_scene'].n_splats})")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "m3_summary.json"
    ledger_path = args.out_dir / "spend_ledger.jsonl"

    tasks: list[SweepEpisodeTask] = []
    loggers_by_task: dict[str, RunAuditLogger3D] = {}
    sandboxes_by_task: dict[str, SplatSandbox3D] = {}
    context_by_task: dict[str, dict[str, Any]] = {}
    resumed_rows: list[dict[str, Any]] = []

    for sp in selected_specs:
        for model_spec in args.models:
            safe_m = model_spec.replace(":", "_").replace("/", "_")
            run_id = f"{safe_m}__{sp['task_id']}__s{args.seed_base}__r{args.max_renders}"
            run_dir = args.out_dir / run_id
            cfg = SandboxConfig3D(
                max_renders=args.max_renders,
                max_exec_steps=args.max_turns,
                max_output_chars=args.max_output_chars,
                max_splats=1200,
                render_size=args.render_size,
                block_self_render=True,
            )
            prompt = build_m3_prompt(sp, cam_names)
            acfg = adapter_cfgs[model_spec]
            init_sc = sp["initial_scene"]
            chash = _cfg_hash(
                cfg,
                acfg,
                prompt,
                run_id,
                seed=args.seed_base,
                scene_sha=scene3d_sha256(init_sc),
            )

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
                if prior_hash == chash and pstop != "api_error" and ev.get("scored", True):
                    resumed_rows.append(
                        {
                            "run_id": run_id,
                            "model": model_spec,
                            "family": sp["family"],
                            "task_id": sp["task_id"],
                            "seed": args.seed_base,
                            "max_renders": args.max_renders,
                            "harness_config_hash": chash,
                            "scored": True,
                            "resumed": True,
                            "turns": int(ev.get("n_turns") or prior.get("total_events") or 0),
                            "renders_used": int((prior.get("render_budget") or {}).get("used") or 0),
                            "primary_score": ev.get("primary_score"),
                            "success": ev.get("success"),
                            "cost_usd": (ev.get("model_usage") or {}).get("cost_usd", 0.0),
                            "stopped_reason": pstop,
                        }
                    )
                    continue

            # Always archive any pre-existing directory before running so old/new events never mix
            if run_dir.exists():
                arch_root = args.out_dir / "_archived_attempts"
                arch_root.mkdir(parents=True, exist_ok=True)
                ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
                run_dir.rename(arch_root / f"{run_dir.name}__{ts_tag}")

            context_by_task[run_id] = {"spec": sp, "init_scene": init_sc}

            def _make_logger(
                rd: Path = run_dir,
                sn: str = sp["task_id"],
                ms: str = model_spec,
                c: SandboxConfig3D = cfg,
                isc: Any = init_sc,
                rid: str = run_id,
                a_cfg: dict[str, Any] = acfg,
                ch: str = chash,
                fam: str = sp["family"],
            ) -> RunAuditLogger3D:
                lg = RunAuditLogger3D(
                    rd,
                    experiment=f"m3_{fam}",
                    scene_name=sn,
                    model_name=ms,
                    seed=args.seed_base,
                    sandbox_config=c,
                    initial_scene=isc,
                    adapter_config=a_cfg,
                    extra_metadata={"dataset_version": "gs3d_m3_v1", "harness_config_hash": ch},
                )
                loggers_by_task[rid] = lg
                return lg

            def _make_sandbox(
                rd: Path = run_dir,
                c: SandboxConfig3D = cfg,
                isc: Any = init_sc,
                rid: str = run_id,
            ) -> SplatSandbox3D:
                sb = SplatSandbox3D(isc, config=c, render_dir=rd / "renders")
                sandboxes_by_task[rid] = sb
                return sb

            def _make_adapter(
                budget: CostBudget | None,
                ms: str = model_spec,
                eff: str | None = effort,
            ) -> Any:
                return create_adapter(
                    ms,
                    reasoning_effort=eff,
                    cost_budget=budget,
                    system_instructions=SYSTEM_INSTRUCTIONS_3D,
                    tool_specs=TOOL_SPECS_3D,
                )

            tasks.append(
                SweepEpisodeTask(
                    task_id=run_id,
                    adapter_factory=_make_adapter,
                    sandbox_factory=_make_sandbox,  # type: ignore[arg-type]
                    task_prompt=prompt,
                    logger_factory=_make_logger,  # type: ignore[arg-type]
                    max_turns=args.max_turns,
                    metadata={
                        "model": model_spec,
                        "family": sp["family"],
                        "task_name": sp["task_id"],
                        "max_renders": args.max_renders,
                        "harness_config_hash": chash,
                    },
                )
            )

    # Preserve untouched run_ids from any existing m3_summary.json when resuming a subset
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and summary_path.exists():
        try:
            old_payload = json.loads(summary_path.read_text(encoding="utf-8"))
            for r in old_payload.get("rows", []):
                if isinstance(r, dict) and r.get("run_id"):
                    existing_by_id[str(r["run_id"])] = r
        except json.JSONDecodeError:
            pass

    rows: list[dict[str, Any]] = list(resumed_rows)
    if resumed_rows:
        print(f"Resumed {len(resumed_rows)} episodes from {args.out_dir}.")

    def _write_summary() -> None:
        merged = dict(existing_by_id)
        for r in rows:
            merged[str(r["run_id"])] = r
        merged_rows = list(merged.values())
        _atomic_write_json(
            summary_path,
            {
                "dataset_version": "gs3d_m3_v1",
                "scorer_version": M3_SCORER_VERSION,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in merged_rows), 6),
                "ledger_cumulative_cost_usd": round(_read_spend_ledger(ledger_path), 6),
                "rows": merged_rows,
            },
        )

    print(f"{'Model':<28} {'Fam':<11} {'Task':<32} {'R':>3} {'T':>3} {'Score':>7} {'OK':>4} {'Cost':>7} {'Status'}")
    print("-" * 112)

    grading_cams = make_grading_cameras(size=160)

    def _on_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        rid = outcome.task_id
        ctx = context_by_task[rid]
        lg = loggers_by_task[rid]
        sp = ctx["spec"]
        ep = outcome.episode
        # Mark api_error AND sweep-budget-exhausted / 0-turn budget stops as unscored so `--resume`
        # with a raised `--max-cost-usd` re-runs them rather than locking a 0-turn bogus failure!
        # Genuine per-episode cap stops (scope=="episode" with n_turns > 0) ARE scored honestly.
        unscored = (ep.stopped_reason == "api_error") or (
            ep.stopped_reason == "cost_budget_exceeded"
            and (ep.n_turns == 0 or ep.stopped_budget_scope == "sweep")
        )

        if unscored:
            evaluation: dict[str, Any] = {
                "scored": False,
                "family": sp["family"],
                "task_id": sp["task_id"],
                "n_turns": ep.n_turns,
                "stopped_reason": ep.stopped_reason,
                "stopped_budget_scope": ep.stopped_budget_scope,
                "error": ep.error,
                "model_usage": outcome.usage,
            }
            p_score = None
            ok_flag = False
            score_str = "   ERR" if ep.stopped_reason == "api_error" else "   CAP"
        else:
            evaluation = _score_m3(sp, ep.final_scene, render_size=160)
            p_score = float(evaluation["primary_score"])
            ok_flag = bool(evaluation["success"])
            evaluation["scored"] = True
            evaluation["n_turns"] = ep.n_turns
            evaluation["capped"] = ep.stopped_reason == "cost_budget_exceeded"
            evaluation["stopped_budget_scope"] = ep.stopped_budget_scope
            evaluation["model_usage"] = outcome.usage
            evaluation["stopped_reason"] = ep.stopped_reason
            score_str = f"{p_score:>7.3f}"

            # Save 6-view held-out orbit comparison sheet (3 before + 3 after key views, plus full 6-view after)
            panels_after = [(c.name, render_3dgs(ep.final_scene, c)) for c in grading_cams]
            save_multiview_sheet(
                panels_after,
                lg.run_dir / "contact_sheet_6view.png",
                title=(
                    f"{sp['task_id']} | {meta['model']} | ok={ok_flag} score={p_score:.2f} | "
                    f"${ep.cost_usd:.3f}"
                ),
                cols=3,
            )
            key_cams = (grading_cams[0], grading_cams[2], grading_cams[4])
            panels_ba = [(f"Before ({c.name})", render_3dgs(ctx["init_scene"], c)) for c in key_cams] + [
                (f"After ({c.name})", render_3dgs(ep.final_scene, c)) for c in key_cams
            ]
            save_multiview_sheet(
                panels_ba,
                lg.run_dir / "contact_sheet.png",
                title=(
                    f"{sp['task_id']} | {meta['model']} | ok={ok_flag} score={p_score:.2f} | "
                    f"${ep.cost_usd:.3f}"
                ),
                cols=3,
            )

        lg.finalize(
            final_scene=ep.final_scene,  # type: ignore[arg-type]
            final_answer=ep.final_answer,
            budget=sandboxes_by_task[rid].budget,
            evaluation=evaluation,
        )
        row = {
            "run_id": rid,
            "model": meta["model"],
            "family": sp["family"],
            "task_id": sp["task_id"],
            "seed": args.seed_base,
            "max_renders": meta["max_renders"],
            "harness_config_hash": meta["harness_config_hash"],
            "scored": not unscored,
            "resumed": False,
            "turns": ep.n_turns,
            "renders_used": ep.renders_used,
            "primary_score": p_score,
            "success": ok_flag,
            "cost_usd": ep.cost_usd,
            "stopped_reason": ep.stopped_reason,
        }
        rows.append(row)
        print(
            f"{meta['model']:<28} {sp['family']:<11} {sp['task_id']:<32} "
            f"{ep.renders_used}/{meta['max_renders']} {ep.n_turns:>3} "
            f"{score_str} {'YES' if ok_flag else 'no ':>4} ${ep.cost_usd:>6.3f} {ep.stopped_reason}",
            flush=True,
        )
        _append_spend_ledger(
            ledger_path,
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "run_id": rid,
                "model": meta["model"],
                "task_id": sp["task_id"],
                "cost_usd": round(float(ep.cost_usd), 6),
                "stopped_reason": ep.stopped_reason,
            },
        )
        _write_summary()

    prior_ledger_spend = _read_spend_ledger(ledger_path)
    resumed_cost = sum(float(r.get("cost_usd") or 0.0) for r in resumed_rows)
    already_spent = max(prior_ledger_spend, resumed_cost)
    remaining_cap = max(0.0, args.max_cost_usd - already_spent)
    if already_spent > 0:
        print(f"Prior ledger spend in {args.out_dir}: ${already_spent:.4f} -> remaining sweep cap ${remaining_cap:.4f}")
    res = run_benchmark_sweep(
        tasks,
        max_cost_usd=remaining_cap,
        max_episode_cost_usd=args.max_episode_cost_usd,
        on_episode_complete=_on_complete,
    )
    _write_summary()
    total_cumulative = already_spent + res.total_cost_usd
    print("-" * 112)
    print(
        f"Synthetic 3DGS sweep finished ({res.stopped_reason}): {len(res.outcomes)} executed, "
        f"{len(resumed_rows)} resumed, {len(res.skipped_task_ids)} skipped, "
        f"session=${res.total_cost_usd:.4f}, cumulative=${total_cumulative:.4f} / ${args.max_cost_usd:.2f}"
    )


if __name__ == "__main__":
    main()

"""Cost-capped, crash-safe real Mip-NeRF 360 Bonsai 3DGS benchmark runner.

Runs the 3 zero-hint real-world Mip-NeRF 360 Bonsai 3DGS tasks (`N = 14,913` real
splats in an unrectified tilted 3D world frame):
- `bonsai_real3d_floaters`      (3 mid-air multi-view floater clouds)
- `bonsai_real3d_grounding`     (SE(3) grounded ceramic lantern on tilted tabletop)
- `bonsai_real3d_clean_control` (paired clean real-scan no-op control)

Features hard per-sweep and per-episode USD kill-switches, persistent spend-ledger
accounting (always read, never reset on rerun), stale run-dir archiving, exception-safe
scoring, `--resume` with `harness_config_hash`, and 6-view unseen orbit contact sheets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from splat_space.gs3d import real3d as real3d_mod
from splat_space.gs3d.real3d import (
    DEFAULT_PHASE5B_DIR,
    Real3DTask,
    evaluate_phase5b_task,
    load_phase5b_tasks,
)
from splat_space.gs3d.renderer import render_3dgs, save_multiview_sheet
from splat_space.gs3d.sandbox import RunAuditLogger3D, SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.scene import scene3d_sha256
from splat_space.io_utils import append_spend_ledger as _append_spend_ledger
from splat_space.io_utils import archive_stale_run_dir as _archive_stale_run_dir
from splat_space.io_utils import atomic_write_json as _atomic_write_json
from splat_space.io_utils import read_spend_ledger as _read_spend_ledger
from splat_space.models import CostBudget, create_adapter, load_dotenv_if_present
from splat_space.models.providers import TOOL_SPECS_3D
from splat_space.runner import SweepEpisodeOutcome, SweepEpisodeTask, run_benchmark_sweep

PHASE5B_SCORER_VERSION = "phase5b_real3d_v2_audited"


def _cfg_hash(
    cfg: SandboxConfig3D,
    acfg: dict[str, Any],
    task: Real3DTask,
    run_id: str,
    *,
    seed: int,
    scene_sha: str,
    manifest_sha: str,
    scorer_src_sha: str,
) -> str:
    blob = json.dumps(
        {
            "sandbox": asdict(cfg),
            "adapter": acfg,
            "prompt_sha": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
            "system_sha": hashlib.sha256(task.system_prompt.encode("utf-8")).hexdigest(),
            "tools_sha": hashlib.sha256(json.dumps(TOOL_SPECS_3D, sort_keys=True).encode("utf-8")).hexdigest(),
            "scorer_version": PHASE5B_SCORER_VERSION,
            "scorer_src_sha": scorer_src_sha,
            "manifest_sha": manifest_sha,
            "seed": seed,
            "initial_scene_sha256": scene_sha,
            "run_id": run_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def run_phase5b_sweep(
    *,
    models: list[str],
    task_ids: list[str],
    data_dir: Path = DEFAULT_PHASE5B_DIR,
    out_dir: Path = Path("outputs/phase5b_real3d"),
    max_renders: int = 4,
    max_turns: int = 18,
    render_size: int = 256,
    timeout_seconds: float = 12.0,
    max_cost_usd: float = 3.0,
    max_episode_cost_usd: float = 0.80,
    reasoning_effort: str | None = None,
    seed: int = 501,
    resume: bool = False,
    adapter_builder: Any | None = None,
) -> dict[str, Any]:
    """Execute a cost-capped Bonsai 3DGS sweep (injectable `adapter_builder` enables offline tests)."""
    all_tasks = load_phase5b_tasks(data_dir, render_size=render_size)
    selected_tasks: list[Real3DTask] = []
    for tid in task_ids:
        if tid not in all_tasks:
            raise ValueError(f"Unknown task '{tid}'. Available: {list(all_tasks.keys())}")
        selected_tasks.append(all_tasks[tid])

    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    dataset_version = str(json.loads(manifest_bytes.decode("utf-8")).get("dataset_version", "gs3d_phase5b_real_v3"))
    scorer_src_sha = hashlib.sha256(Path(real3d_mod.__file__).read_bytes()).hexdigest()[:16]

    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "spend_ledger.jsonl"
    summary_path = out_dir / "phase5b_summary.json"
    # Always read prior spend from ledger so reruns into the same out_dir never reset the hard cap!
    prior_spend = _read_spend_ledger(ledger_path)
    remaining_sweep_budget = max(0.0, float(max_cost_usd) - prior_spend)

    print(
        f"\nBonsai Real-3DGS Matrix: {len(models)} model(s) x {len(selected_tasks)} task(s) = "
        f"{len(models) * len(selected_tasks)} episodes @ {render_size}x{render_size} (r={max_renders})"
    )
    print(
        f"Hard Kill-Switch: sweep <= ${max_cost_usd:.2f} "
        f"(prior=${prior_spend:.4f}, remaining=${remaining_sweep_budget:.4f}), "
        f"episode <= ${max_episode_cost_usd:.2f}"
    )

    tasks: list[SweepEpisodeTask] = []
    context_by_task: dict[str, dict[str, Any]] = {}
    loggers_by_task: dict[str, RunAuditLogger3D] = {}
    sandboxes_by_task: dict[str, SplatSandbox3D] = {}
    resumed_rows: list[dict[str, Any]] = []

    eff_suffix = f"__e{reasoning_effort}" if reasoning_effort else ""

    for model_spec in models:
        model_slug = model_spec.replace(":", "_").replace("/", "_")
        acfg: dict[str, Any] = {"model": model_spec, "reasoning_effort": reasoning_effort}

        for task in selected_tasks:
            init_sc = task.load_initial_scene()
            scene_sha = scene3d_sha256(init_sc)
            cfg = SandboxConfig3D(
                max_renders=max_renders,
                max_exec_steps=max_turns,
                timeout_seconds=timeout_seconds,
                max_output_chars=5_000,
                max_memory_mb=1536,
                max_splats=25_000,
                render_size=render_size,
                allow_python=True,
                block_self_render=True,
                default_camera="iso_se",
            )
            run_id = f"{model_slug}__{task.task_id}__s{seed}__r{max_renders}{eff_suffix}"
            chash = _cfg_hash(
                cfg,
                acfg,
                task,
                run_id,
                seed=seed,
                scene_sha=scene_sha,
                manifest_sha=manifest_sha,
                scorer_src_sha=scorer_src_sha,
            )
            run_dir = out_dir / run_id
            eval_path = run_dir / "evaluation.json"
            manifest_path = run_dir / "manifest.json"

            if resume and eval_path.exists() and manifest_path.exists():
                try:
                    ev_doc = json.loads(eval_path.read_text(encoding="utf-8"))
                    mf_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                    ev = ev_doc.get("evaluation", {})
                    if (
                        ev.get("scored") is True
                        and mf_doc.get("extra_metadata", {}).get("harness_config_hash") == chash
                    ):
                        resumed_rows.append(
                            {
                                "run_id": run_id,
                                "model": model_spec,
                                "family": task.family,
                                "task_id": task.task_id,
                                "n_splats": int(init_sc.n_splats),
                                "seed": seed,
                                "max_renders": max_renders,
                                "harness_config_hash": chash,
                                "scored": True,
                                "resumed": True,
                                "turns": int(ev.get("n_turns", 0)),
                                "renders_used": int(ev_doc.get("render_budget", {}).get("used", 0)),
                                "primary_score": float(ev.get("primary_score", 0.0)),
                                "success": bool(ev.get("success", False)),
                                "cost_usd": float(ev.get("model_usage", {}).get("cost_usd", 0.0) or 0.0),
                                "stopped_reason": str(ev.get("stopped_reason", "finished")),
                            }
                        )
                        continue
                except (json.JSONDecodeError, OSError):
                    pass

            # Archive any stale/unscored attempt directory so old step files never mix into new logs
            _archive_stale_run_dir(run_dir)

            context_by_task[run_id] = {
                "task": task,
                "initial_scene": init_sc,
                "harness_config_hash": chash,
            }

            def _make_logger(
                rd: Path = run_dir,
                c: SandboxConfig3D = cfg,
                ms: str = model_spec,
                isc: Any = init_sc,
                rid: str = run_id,
                a_cfg: dict[str, Any] = acfg,
                ch: str = chash,
                t_obj: Real3DTask = task,
            ) -> RunAuditLogger3D:
                lg = RunAuditLogger3D(
                    rd,
                    experiment=f"phase5b_{t_obj.family}",
                    scene_name=t_obj.task_id,
                    model_name=ms,
                    seed=seed,
                    sandbox_config=c,
                    initial_scene=isc,
                    adapter_config=a_cfg,
                    extra_metadata={
                        "dataset_version": dataset_version,
                        "scorer_version": PHASE5B_SCORER_VERSION,
                        "harness_config_hash": ch,
                    },
                )
                loggers_by_task[rid] = lg
                return lg

            def _make_sandbox(
                rd: Path = run_dir,
                c: SandboxConfig3D = cfg,
                isc: Any = init_sc,
                rid: str = run_id,
                t_obj: Real3DTask = task,
            ) -> SplatSandbox3D:
                sb = SplatSandbox3D(
                    isc,
                    config=c,
                    render_dir=rd / "renders",
                    cameras=t_obj.agent_cameras,
                )
                sandboxes_by_task[rid] = sb
                return sb

            def _make_adapter(
                budget: CostBudget | None,
                ms: str = model_spec,
                eff: str | None = reasoning_effort,
                sys_prompt: str = task.system_prompt,
            ) -> Any:
                if adapter_builder is not None:
                    return adapter_builder(ms, budget, sys_prompt)
                return create_adapter(
                    ms,
                    reasoning_effort=eff,
                    cost_budget=budget,
                    system_instructions=sys_prompt,
                    tool_specs=TOOL_SPECS_3D,
                )

            tasks.append(
                SweepEpisodeTask(
                    task_id=run_id,
                    adapter_factory=_make_adapter,
                    sandbox_factory=_make_sandbox,  # type: ignore[arg-type]
                    task_prompt=task.prompt,
                    logger_factory=_make_logger,  # type: ignore[arg-type]
                    max_turns=max_turns,
                    metadata={
                        "model": model_spec,
                        "family": task.family,
                        "task_id": task.task_id,
                        "n_splats": int(init_sc.n_splats),
                        "max_renders": max_renders,
                        "harness_config_hash": chash,
                    },
                )
            )

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and summary_path.exists():
        try:
            old_payload = json.loads(summary_path.read_text(encoding="utf-8"))
            for r in old_payload.get("rows", []):
                if isinstance(r, dict) and r.get("run_id"):
                    existing_by_id[str(r["run_id"])] = r
        except json.JSONDecodeError:
            pass

    rows: list[dict[str, Any]] = list(resumed_rows)
    if resumed_rows:
        print(f"Resumed {len(resumed_rows)} episodes from {out_dir}.")

    def _write_summary() -> dict[str, Any]:
        merged = dict(existing_by_id)
        for r in rows:
            merged[str(r["run_id"])] = r
        merged_rows = list(merged.values())
        payload = {
            "dataset_version": dataset_version,
            "scorer_version": PHASE5B_SCORER_VERSION,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in merged_rows), 6),
            "ledger_cumulative_cost_usd": round(_read_spend_ledger(ledger_path), 6),
            "rows": merged_rows,
        }
        _atomic_write_json(summary_path, payload)
        return payload

    print(f"{'Model':<28} {'Task':<28} {'N':>6} {'R':>2} {'T':>3} {'Score':>7} {'OK':>4} {'Cost':>7} {'Status'}")
    print("-" * 104)

    def _on_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        rid = outcome.task_id
        ctx = context_by_task[rid]
        lg = loggers_by_task[rid]
        sb = sandboxes_by_task[rid]
        t_obj: Real3DTask = ctx["task"]
        init_sc = ctx["initial_scene"]
        ep = outcome.episode

        _append_spend_ledger(
            ledger_path,
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "run_id": rid,
                "model": meta["model"],
                "task_id": meta["task_id"],
                "cost_usd": round(float(ep.cost_usd), 6),
                "turns": ep.n_turns,
                "stopped_reason": ep.stopped_reason,
            },
        )

        unscored = (ep.stopped_reason == "api_error") or (
            ep.stopped_reason == "cost_budget_exceeded"
            and (ep.n_turns == 0 or ep.stopped_budget_scope == "sweep")
        )

        if unscored:
            evaluation: dict[str, Any] = {
                "scored": False,
                "family": t_obj.family,
                "task_id": t_obj.task_id,
                "n_turns": ep.n_turns,
                "stopped_reason": ep.stopped_reason,
                "stopped_budget_scope": ep.stopped_budget_scope,
                "error": ep.error,
                "model_usage": outcome.usage,
            }
            p_score: float | None = None
            ok_flag = False
            score_str = "   ERR" if ep.stopped_reason == "api_error" else "   CAP"
        else:
            try:
                evaluation = evaluate_phase5b_task(init_sc, ep.final_scene, t_obj)
                p_score = float(evaluation["primary_score"])
                ok_flag = bool(evaluation["success"])
                evaluation["scored"] = True
                score_str = f"{p_score:>7.3f}"
            except Exception as exc:
                evaluation = {
                    "scored": False,
                    "family": t_obj.family,
                    "task_id": t_obj.task_id,
                    "success": False,
                    "primary_score": 0.0,
                    "scorer_error": f"{type(exc).__name__}: {exc}",
                }
                p_score = None
                ok_flag = False
                score_str = "  SERR"

            evaluation["n_turns"] = ep.n_turns
            evaluation["capped"] = ep.stopped_reason == "cost_budget_exceeded"
            evaluation["stopped_budget_scope"] = ep.stopped_budget_scope
            evaluation["model_usage"] = outcome.usage
            evaluation["stopped_reason"] = ep.stopped_reason

            if evaluation.get("scored"):
                panels_after = [(c.name, render_3dgs(ep.final_scene, c)) for c in t_obj.grading_cameras]
                save_multiview_sheet(
                    panels_after,
                    lg.run_dir / "contact_sheet_6view.png",
                    title=f"{t_obj.task_id} | {meta['model']} | ok={ok_flag} score={p_score:.2f} | ${ep.cost_usd:.3f}",
                    cols=3,
                )

        lg.finalize(
            final_scene=ep.final_scene,
            budget=sb.budget,
            evaluation=evaluation,
            final_answer=ep.final_answer,
        )

        row = {
            "run_id": rid,
            "model": meta["model"],
            "family": meta["family"],
            "task_id": meta["task_id"],
            "n_splats": int(meta["n_splats"]),
            "seed": seed,
            "max_renders": int(meta["max_renders"]),
            "harness_config_hash": meta["harness_config_hash"],
            "scored": bool(evaluation.get("scored", False)),
            "resumed": False,
            "turns": ep.n_turns,
            "renders_used": ep.renders_used,
            "primary_score": p_score,
            "success": ok_flag,
            "cost_usd": round(float(ep.cost_usd), 6),
            "stopped_reason": ep.stopped_reason,
        }
        rows.append(row)
        _write_summary()
        ok_str = "YES" if ok_flag else ("---" if not row["scored"] else " NO")
        print(
            f"{meta['model']:<28} {meta['task_id']:<28} {meta['n_splats']:>6} "
            f"{ep.renders_used:>2} {ep.n_turns:>3} {score_str} {ok_str:>4} "
            f"${ep.cost_usd:>6.3f} {ep.stopped_reason}",
            flush=True,
        )

    sweep = run_benchmark_sweep(
        tasks,
        max_cost_usd=remaining_sweep_budget,
        max_episode_cost_usd=max_episode_cost_usd,
        on_episode_complete=_on_complete,
    )
    summary_payload = _write_summary()
    cum = _read_spend_ledger(ledger_path)
    print("-" * 104)
    print(
        f"Bonsai 3DGS sweep finished ({sweep.stopped_reason}): "
        f"{len(sweep.outcomes)} executed, {len(resumed_rows)} resumed, "
        f"session=${sweep.total_cost_usd:.4f}, cumulative=${cum:.4f} / ${max_cost_usd:.2f}"
    )
    print(f"Saved Bonsai 3DGS summary -> {summary_path}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real Mip-NeRF 360 Bonsai 3DGS benchmark suite.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["bonsai_real3d_floaters", "bonsai_real3d_grounding", "bonsai_real3d_clean_control"],
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PHASE5B_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase5b_real3d"))
    parser.add_argument("--max-renders", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=12.0)
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Hard sweep USD cap (required unless --dry-run).")
    parser.add_argument("--max-episode-cost-usd", type=float, default=0.80)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the matrix and exit without calling APIs.")
    args = parser.parse_args()

    if args.dry_run:
        print(
            f"Dry run: {len(args.models)} model(s) x {len(args.tasks)} task(s) = "
            f"{len(args.models) * len(args.tasks)} episodes | data_dir={args.data_dir} | out_dir={args.out_dir} | "
            f"max_cost_usd={args.max_cost_usd} | max_episode_cost_usd={args.max_episode_cost_usd}"
        )
        return
    if args.max_cost_usd is None:
        parser.error("--max-cost-usd is required unless --dry-run is set")

    load_dotenv_if_present()
    run_phase5b_sweep(
        models=args.models,
        task_ids=args.tasks,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_renders=args.max_renders,
        max_turns=args.max_turns,
        render_size=args.render_size,
        timeout_seconds=args.timeout_seconds,
        max_cost_usd=args.max_cost_usd,
        max_episode_cost_usd=args.max_episode_cost_usd,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

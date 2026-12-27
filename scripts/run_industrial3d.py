"""Cost-capped, crash-safe real-world industrial Tanks & Temples 3DGS runner (Zero Synthetic Insertions).

Runs the 4 real-world industrial Tanks & Temples 3DGS tasks (`Truck` in FARO real meters
+ `Train` locomotive & native orange safety cone, `N = 28,000` real splats):
- `truck_level_and_turn_90`       (T1: level crooked lot onto z=0 + turn truck 90° CCW about rear axle)
- `train_double_cone_clearance`   (T2: double native orange safety cone's clearance from loco side wall)
- `truck_metric_metrology`        (T3: read-only wheelbase & flatbed deck height in FARO meters, r=0 or r=4)
- `train_clean_clearance_control` (T4: paired zero-edit control on identical `train_yard.npz`)

Features hard per-sweep and per-episode USD kill-switches, persistent spend ledger,
`max_tokens=32768`, `--resume`, final scene `.npz` persistence (for WebGL2 viewer &
offline trace replay), and Before/After rendered contact sheets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from splat_space.gs3d import industrial as ind_mod
from splat_space.gs3d.industrial import (
    DEFAULT_PHASE6_DIR,
    Industrial3DTask,
    load_phase6_tasks,
    run_preregistered_baselines,
    score_industrial_task,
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

PHASE6_SCORER_VERSION = "phase6_industrial_v2_locked"


def _cfg_hash(
    cfg: SandboxConfig3D,
    acfg: dict[str, Any],
    task: Industrial3DTask,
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
            "scorer_version": PHASE6_SCORER_VERSION,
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


def run_phase6_sweep(
    *,
    models: list[str],
    task_ids: list[str],
    data_dir: Path = DEFAULT_PHASE6_DIR,
    out_dir: Path = Path("outputs/phase6_industrial"),
    max_renders: int = 4,
    max_turns: int = 22,
    max_tokens: int = 32768,
    render_size: int = 256,
    timeout_seconds: float = 15.0,
    max_cost_usd: float = 4.0,
    max_episode_cost_usd: float = 1.0,
    reasoning_effort: str | None = None,
    seed: int = 601,
    resume: bool = False,
    adapter_builder: Any | None = None,
) -> dict[str, Any]:
    """Execute a cost-capped industrial Tanks & Temples 3DGS sweep."""
    all_tasks = load_phase6_tasks(data_dir)
    selected_tasks: list[Industrial3DTask] = []
    for tid in task_ids:
        if tid not in all_tasks:
            raise ValueError(f"Unknown task '{tid}'. Available: {list(all_tasks.keys())}")
        selected_tasks.append(all_tasks[tid])

    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    dataset_version = str(json.loads(manifest_bytes.decode("utf-8")).get("schema_version", "phase6_industrial_v1"))
    scorer_src_sha = hashlib.sha256(Path(ind_mod.__file__).read_bytes()).hexdigest()[:16]

    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "spend_ledger.jsonl"
    summary_path = out_dir / "phase6_summary.json"
    prior_spend = _read_spend_ledger(ledger_path)
    remaining_sweep_budget = max(0.0, float(max_cost_usd) - prior_spend)

    print(
        f"\nIndustrial Tanks & Temples 3DGS Matrix: {len(models)} model(s) x {len(selected_tasks)} task(s) = "
        f"{len(models) * len(selected_tasks)} episodes @ {render_size}px (r={max_renders}, t={max_turns})"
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
        acfg: dict[str, Any] = {
            "model": model_spec,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }

        for task in selected_tasks:
            init_sc = task.load_initial_scene()
            scene_sha = scene3d_sha256(init_sc)
            cfg = SandboxConfig3D(
                max_renders=max_renders,
                max_exec_steps=max_turns,
                timeout_seconds=timeout_seconds,
                max_output_chars=6_000,
                max_memory_mb=2048,
                max_splats=40_000,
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

            _archive_stale_run_dir(run_dir)
            context_by_task[run_id] = {
                "task": task,
                "initial_scene": init_sc,
                "harness_config_hash": chash,
                "run_dir": run_dir,
            }

            def _make_logger(
                rd: Path = run_dir,
                c: SandboxConfig3D = cfg,
                ms: str = model_spec,
                isc: Any = init_sc,
                rid: str = run_id,
                a_cfg: dict[str, Any] = acfg,
                ch: str = chash,
                t_obj: Industrial3DTask = task,
            ) -> RunAuditLogger3D:
                lg = RunAuditLogger3D(
                    rd,
                    experiment=f"phase6_{t_obj.family}",
                    scene_name=t_obj.task_id,
                    model_name=ms,
                    seed=seed,
                    sandbox_config=c,
                    initial_scene=isc,
                    adapter_config=a_cfg,
                    extra_metadata={
                        "dataset_version": dataset_version,
                        "scorer_version": PHASE6_SCORER_VERSION,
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
                t_obj: Industrial3DTask = task,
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
                mtok: int = max_tokens,
            ) -> Any:
                if adapter_builder is not None:
                    return adapter_builder(ms, budget, sys_prompt)
                return create_adapter(
                    ms,
                    reasoning_effort=eff,
                    max_tokens=mtok,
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
            "scorer_version": PHASE6_SCORER_VERSION,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in merged_rows), 6),
            "ledger_cumulative_cost_usd": round(_read_spend_ledger(ledger_path), 6),
            "rows": merged_rows,
        }
        _atomic_write_json(summary_path, payload)
        return payload

    print(f"{'Model':<28} {'Task':<30} {'N':>6} {'R':>2} {'T':>3} {'Score':>7} {'OK':>4} {'Cost':>7} {'Status'}")
    print("-" * 108)

    def _on_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        rid = outcome.task_id
        ctx = context_by_task[rid]
        lg = loggers_by_task[rid]
        sb = sandboxes_by_task[rid]
        t_obj: Industrial3DTask = ctx["task"]
        init_sc = ctx["initial_scene"]
        run_dir: Path = ctx["run_dir"]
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
            eval_metrics: dict[str, Any] = {
                "scored": False,
                "success": False,
                "primary_score": 0.0,
                "stopped_reason": ep.stopped_reason,
                "stopped_budget_scope": ep.stopped_budget_scope,
                "api_error": ep.error,
                "n_turns": ep.n_turns,
                "model_usage": outcome.usage,
                "final_summary": ep.final_answer,
            }
            lg.finalize(final_scene=sb.scene, budget=sb.budget, evaluation=eval_metrics, final_answer=ep.final_answer)
            row = {
                "run_id": rid,
                "model": meta["model"],
                "family": meta["family"],
                "task_id": meta["task_id"],
                "n_splats": int(init_sc.n_splats),
                "seed": seed,
                "max_renders": max_renders,
                "harness_config_hash": ctx["harness_config_hash"],
                "scored": False,
                "resumed": False,
                "turns": ep.n_turns,
                "renders_used": sb.budget.used,
                "primary_score": 0.0,
                "success": False,
                "cost_usd": round(float(ep.cost_usd), 6),
                "stopped_reason": ep.stopped_reason,
            }
            rows.append(row)
            _write_summary()
            print(
                f"{meta['model']:<28} {meta['task_id']:<30} {init_sc.n_splats:>6} "
                f"{sb.budget.used:>2} {ep.n_turns:>3} {'--':>7} {'ERR':>4} "
                f"${ep.cost_usd:>6.3f} {ep.stopped_reason}"
            )
            return

        # Score deterministically in parameter space (final_splats.npz is persisted by lg.finalize)
        metrics = score_industrial_task(init_sc, sb.scene, t_obj, ep.final_answer or "")
        passed = bool(metrics.get("passed", False))
        score_val = float(metrics.get("score", 0.0))

        # Render quick 3-view Before vs After visual comparison sheet for non-read-only edits
        if t_obj.family in ("truck_t1", "train_t2"):
            cams_vis = [t_obj.agent_cameras["iso_se"], t_obj.agent_cameras["iso_nw"], t_obj.agent_cameras["top_down"]]
            panels = [(f"before_{c.name}", render_3dgs(init_sc, c)) for c in cams_vis] + [
                (f"after_{c.name}", render_3dgs(sb.scene, c)) for c in cams_vis
            ]
            save_multiview_sheet(
                panels,
                run_dir / "before_after_sheet.png",
                title=f"{meta['model']} | {t_obj.task_id} | {'PASS' if passed else 'FAIL'} ({score_val:.3f})",
                cols=3,
            )

        eval_metrics = {
            "scored": True,
            "success": passed,
            "primary_score": score_val,
            "metrics": metrics,
            "stopped_reason": ep.stopped_reason,
            "stopped_budget_scope": ep.stopped_budget_scope,
            "n_turns": ep.n_turns,
            "model_usage": outcome.usage,
            "final_summary": ep.final_answer,
        }
        lg.finalize(final_scene=sb.scene, budget=sb.budget, evaluation=eval_metrics, final_answer=ep.final_answer)
        row = {
            "run_id": rid,
            "model": meta["model"],
            "family": meta["family"],
            "task_id": meta["task_id"],
            "n_splats": int(init_sc.n_splats),
            "seed": seed,
            "max_renders": max_renders,
            "harness_config_hash": ctx["harness_config_hash"],
            "scored": True,
            "resumed": False,
            "turns": ep.n_turns,
            "renders_used": sb.budget.used,
            "primary_score": round(score_val, 4),
            "success": passed,
            "cost_usd": round(float(ep.cost_usd), 6),
            "stopped_reason": ep.stopped_reason,
            "metrics": metrics,
        }
        rows.append(row)
        _write_summary()
        print(
            f"{meta['model']:<28} {meta['task_id']:<30} {init_sc.n_splats:>6} "
            f"{sb.budget.used:>2} {ep.n_turns:>3} {score_val:>7.3f} {'PASS' if passed else 'FAIL':>4} "
            f"${ep.cost_usd:>6.3f} {ep.stopped_reason}"
        )

    if tasks:
        run_benchmark_sweep(
            tasks,
            max_cost_usd=remaining_sweep_budget,
            max_episode_cost_usd=max_episode_cost_usd,
            on_episode_complete=_on_complete,
        )
    return _write_summary()


def main() -> None:
    load_dotenv_if_present()
    ap = argparse.ArgumentParser(description="Run industrial Tanks & Temples 3DGS benchmark sweep.")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "truck_level_and_turn_90",
            "train_double_cone_clearance",
            "truck_metric_metrology",
            "train_clean_clearance_control",
        ],
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_PHASE6_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/phase6_industrial"))
    ap.add_argument("--max-renders", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=22)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument(
        "--max-cost-usd",
        "--max-cost",
        dest="max_cost_usd",
        type=float,
        default=None,
        help="Hard sweep USD cap (required unless --baselines-only or --dry-run).",
    )
    ap.add_argument(
        "--max-episode-cost-usd",
        "--max-episode-cost",
        dest="max_episode_cost_usd",
        type=float,
        default=1.0,
    )
    ap.add_argument("--reasoning-effort", type=str, default=None)
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print the matrix and exit without calling APIs.")
    ap.add_argument("--baselines-only", action="store_true", help="Run $0 pre-registered baselines & oracles only.")
    ap.add_argument(
        "--baselines-out",
        type=Path,
        default=None,
        help="Output JSON path for --baselines-only (default: <out-dir>/phase6_baselines_rerun.json).",
    )
    args = ap.parse_args()

    if args.baselines_only:
        manifest_path = args.data_dir / "manifest.json"
        if not manifest_path.exists():
            sys.exit(
                f"Missing industrial 3DGS dataset manifest at {manifest_path}.\n"
                "Run `uv run splat-space download industrial && uv run splat-space build industrial` first."
            )
        tasks = load_phase6_tasks(args.data_dir)
        res = run_preregistered_baselines(tasks)
        out_path = args.baselines_out or (args.out_dir / "phase6_baselines_rerun.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_path, res)
        print(f"Wrote $0 baselines & oracles to {out_path}")
        for tid, d in res.items():
            print(f"\n[{tid}]")
            for k, v in d.items():
                print(f"  {k:<36s} pass={v['passed']!s:<5s} score={v['score']:.4f}")
        return

    if not args.models:
        ap.error("--models is required unless --baselines-only is set")

    if args.dry_run:
        print(
            f"Dry run: {len(args.models)} model(s) x {len(args.tasks)} task(s) = "
            f"{len(args.models) * len(args.tasks)} episodes | data_dir={args.data_dir} | out_dir={args.out_dir} | "
            f"max_cost_usd={args.max_cost_usd} | max_episode_cost_usd={args.max_episode_cost_usd}"
        )
        return

    if args.max_cost_usd is None:
        ap.error("--max-cost-usd is required unless --baselines-only or --dry-run is set")

    summary = run_phase6_sweep(
        models=args.models,
        task_ids=args.tasks,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_renders=args.max_renders,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        max_episode_cost_usd=args.max_episode_cost_usd,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
        resume=args.resume,
    )
    print(f"\nDone! Total cost in summary: ${summary['total_cost_usd']:.4f} | Ledger: ${summary['ledger_cumulative_cost_usd']:.4f}")


if __name__ == "__main__":
    main()

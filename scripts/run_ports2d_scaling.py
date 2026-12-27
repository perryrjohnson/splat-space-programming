"""Cost-capped, crash-safe satellite port zero-hint, blind-probe, and N-scaling runner:
Zero-Hint Self-Measured Tasks, Blind vs. Sighted Splat-Reading Probes (r=0 vs r=1),
and Controlled N-Scaling Complexity-Cliff Ladder (N = 500 -> 50,000 splats).

Records spend to `spend_ledger.jsonl` BEFORE scoring so even a scorer error never drops spend,
strictly passes ONLY `initial_scene.copy()` into the isolated subprocess sandbox, and adapts
`max_splats` / `timeout_seconds` / `max_memory_mb` cleanly for up to N = 50,000 splats.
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
from PIL import Image, ImageDraw

from splat_space.benchmarks.port_scaling import (
    DEFAULT_SCALING_DIR,
    PHASE5A_SCORER_VERSION,
    build_phase5a_prompt,
    build_phase5a_tasks,
    score_phase5a_task,
)
from splat_space.gs2d import SplatScene2D, render_2dgs
from splat_space.io_utils import append_spend_ledger as _append_spend_ledger
from splat_space.io_utils import atomic_write_json as _atomic_write_json
from splat_space.io_utils import read_spend_ledger as _read_spend_ledger
from splat_space.io_utils import scene2d_sha256_short as _scene_sha256
from splat_space.models import CostBudget, create_adapter, load_dotenv_if_present
from splat_space.runner import SweepEpisodeOutcome, SweepEpisodeTask, run_benchmark_sweep
from splat_space.sandbox import RunAuditLogger, SandboxConfig, SplatSandbox


def _cfg_hash(
    cfg: SandboxConfig,
    acfg: dict[str, Any],
    prompt: str,
    run_id: str,
    *,
    seed_base: int,
    scene_sha: str,
) -> str:
    blob = json.dumps(
        {
            "sandbox": asdict(cfg),
            "adapter": acfg,
            "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "scorer_version": PHASE5A_SCORER_VERSION,
            "seed_base": seed_base,
            "initial_scene_sha256": scene_sha,
            "run_id": run_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _save_contact_sheet(
    *,
    sp: dict[str, Any],
    after_scene: SplatScene2D,
    out_path: Path,
    title: str,
    render_size: int = 512,
) -> None:
    before_img = render_2dgs(sp["initial_scene"], height=render_size, width=render_size)
    after_img = render_2dgs(after_scene, height=render_size, width=render_size)
    p_before = Image.fromarray(np.clip(np.rint(before_img * 255.0), 0, 255).astype(np.uint8))
    p_after = Image.fromarray(np.clip(np.rint(after_img * 255.0), 0, 255).astype(np.uint8))

    canvas = Image.new("RGB", (render_size * 2 + 24, render_size + 44), color=(22, 24, 29))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill=(242, 244, 248))
    draw.text((10, 25), f"BEFORE (N={sp['initial_scene'].n_splats:,})", fill=(180, 190, 205))
    draw.text((render_size + 16, 25), f"AFTER (N={after_scene.n_splats:,})", fill=(180, 190, 205))
    canvas.paste(p_before, (8, 40))
    canvas.paste(p_after, (render_size + 16, 40))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run satellite port zero-hint, blind-probe, and N-scaling suite.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--tasks", nargs="+", default=None, help="Specific task IDs to run (default: all).")
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["zero_hint_se2", "zero_hint_inspection", "splat_probe", "scale_ladder"],
        default=None,
    )
    parser.add_argument("--max-renders", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--max-output-chars", type=int, default=4000)
    parser.add_argument("--reasoning-effort", type=str, default="medium")
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--max-episode-cost-usd", type=float, default=0.80)
    parser.add_argument("--seed-base", type=int, default=401)
    parser.add_argument("--scaling-dir", type=Path, default=DEFAULT_SCALING_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv_if_present()

    effort = None if args.reasoning_effort.lower() in ("none", "default", "") else args.reasoning_effort
    all_list = build_phase5a_tasks(scaling_dir=args.scaling_dir, seed_base=args.seed_base)
    all_specs = {t["task_id"]: t for t in all_list}

    if args.tasks:
        selected_specs = [all_specs[tid] for tid in args.tasks]
    elif args.families:
        fams = set(args.families)
        selected_specs = [t for t in all_list if t["family"] in fams]
    else:
        selected_specs = all_list

    adapter_cfgs: dict[str, dict[str, Any]] = {}
    for m in args.models:
        a = create_adapter(m, reasoning_effort=effort)
        adapter_cfgs[m] = a.config_summary() if hasattr(a, "config_summary") else {"model": m}

    print(
        f"\nPhase 5A Matrix: {len(args.models)} model(s) x {len(selected_specs)} task(s) = "
        f"{len(args.models) * len(selected_specs)} episodes @ {args.render_size}x{args.render_size} (r={args.max_renders})"
    )
    print(f"Hard Kill-Switch: sweep <= ${args.max_cost_usd:.2f}, episode <= ${args.max_episode_cost_usd:.2f}")
    if args.dry_run:
        for sp in selected_specs:
            print(f"  - [{sp['family']:20s}] {sp['task_id']:<28} (N={sp['initial_scene'].n_splats:,})")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "phase5a_summary.json"
    ledger_path = args.out_dir / "spend_ledger.jsonl"

    tasks: list[SweepEpisodeTask] = []
    loggers_by_task: dict[str, RunAuditLogger] = {}
    sandboxes_by_task: dict[str, SplatSandbox] = {}
    context_by_task: dict[str, dict[str, Any]] = {}
    resumed_rows: list[dict[str, Any]] = []

    for sp in selected_specs:
        for model_spec in args.models:
            safe_m = model_spec.replace(":", "_").replace("/", "_")
            run_id = f"{safe_m}__{sp['task_id']}__s{args.seed_base}__r{args.max_renders}"
            run_dir = args.out_dir / run_id
            init_sc: SplatScene2D = sp["initial_scene"]
            n_sp = init_sc.n_splats
            cfg = SandboxConfig(
                max_renders=args.max_renders,
                max_exec_steps=args.max_turns,
                timeout_seconds=12.0 if n_sp >= 15000 else 6.0,
                max_output_chars=args.max_output_chars,
                max_memory_mb=2048 if n_sp >= 15000 else 1024,
                max_splats=max(10_000, int(n_sp * 1.25)),
                render_height=args.render_size,
                render_width=args.render_size,
                render_display_scale=1,
                block_self_render=True,
            )
            prompt = build_phase5a_prompt(sp)
            acfg = adapter_cfgs[model_spec]
            chash = _cfg_hash(
                cfg,
                acfg,
                prompt,
                run_id,
                seed_base=args.seed_base,
                scene_sha=_scene_sha256(init_sc),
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
                            "n_splats": n_sp,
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

            if run_dir.exists():
                arch_root = args.out_dir / "_archived_attempts"
                arch_root.mkdir(parents=True, exist_ok=True)
                ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
                run_dir.rename(arch_root / f"{run_dir.name}__{ts_tag}")

            context_by_task[run_id] = {"spec": sp}

            def _make_logger(
                rd: Path = run_dir,
                sn: str = sp["task_id"],
                ms: str = model_spec,
                c: SandboxConfig = cfg,
                isc: SplatScene2D = init_sc,
                rid: str = run_id,
                a_cfg: dict[str, Any] = acfg,
                ch: str = chash,
                fam: str = sp["family"],
            ) -> RunAuditLogger:
                lg = RunAuditLogger(
                    rd,
                    experiment=f"p5a_{fam}",
                    scene_name=sn,
                    model_name=ms,
                    seed=args.seed_base,
                    sandbox_config=c,
                    initial_scene=isc,
                    adapter_config=a_cfg,
                    extra_metadata={"dataset_version": "gs2d_phase5a_v1", "harness_config_hash": ch},
                )
                loggers_by_task[rid] = lg
                return lg

            def _make_sandbox(
                rd: Path = run_dir,
                c: SandboxConfig = cfg,
                isc: SplatScene2D = init_sc,
                rid: str = run_id,
            ) -> SplatSandbox:
                sb = SplatSandbox(isc.copy(), config=c, render_dir=rd / "renders")
                sandboxes_by_task[rid] = sb
                return sb

            def _make_adapter(
                budget: CostBudget | None,
                ms: str = model_spec,
                eff: str | None = effort,
            ) -> Any:
                return create_adapter(ms, reasoning_effort=eff, cost_budget=budget)

            tasks.append(
                SweepEpisodeTask(
                    task_id=run_id,
                    adapter_factory=_make_adapter,
                    sandbox_factory=_make_sandbox,
                    task_prompt=prompt,
                    logger_factory=_make_logger,
                    max_turns=args.max_turns,
                    metadata={
                        "model": model_spec,
                        "family": sp["family"],
                        "task_name": sp["task_id"],
                        "n_splats": n_sp,
                        "max_renders": args.max_renders,
                        "harness_config_hash": chash,
                    },
                )
            )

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
                "dataset_version": "gs2d_phase5a_v1",
                "scorer_version": PHASE5A_SCORER_VERSION,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in merged_rows), 6),
                "ledger_cumulative_cost_usd": round(_read_spend_ledger(ledger_path), 6),
                "rows": merged_rows,
            },
        )

    print(f"{'Model':<28} {'Fam':<20} {'Task':<28} {'N':>6} {'R':>2} {'T':>3} {'Score':>7} {'OK':>4} {'Cost':>7} {'Status'}")
    print("-" * 124)

    def _on_complete(outcome: SweepEpisodeOutcome) -> None:
        meta = outcome.metadata
        rid = outcome.task_id
        ctx = context_by_task[rid]
        lg = loggers_by_task[rid]
        sp = ctx["spec"]
        ep = outcome.episode
        unscored = (ep.stopped_reason == "api_error") or (
            ep.stopped_reason == "cost_budget_exceeded"
            and (ep.n_turns == 0 or ep.stopped_budget_scope == "sweep")
        )

        # Record real API spend BEFORE scoring so even a scorer error never drops spend
        if ep.cost_usd > 0.0:
            _append_spend_ledger(
                ledger_path,
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "run_id": rid,
                    "model": meta["model"],
                    "task_id": sp["task_id"],
                    "n_splats": meta["n_splats"],
                    "cost_usd": round(float(ep.cost_usd), 6),
                    "stopped_reason": ep.stopped_reason,
                    "scored": not unscored,
                },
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
            try:
                evaluation = score_phase5a_task(
                    sp,
                    ep.final_scene,
                    final_answer=ep.final_answer or "",
                    render_size=args.render_size,
                )
                p_score = float(evaluation["primary_score"])
                ok_flag = bool(evaluation["success"])
                evaluation["scored"] = True
                evaluation["n_turns"] = ep.n_turns
                evaluation["capped"] = ep.stopped_reason == "cost_budget_exceeded"
                evaluation["stopped_budget_scope"] = ep.stopped_budget_scope
                evaluation["model_usage"] = outcome.usage
                evaluation["stopped_reason"] = ep.stopped_reason
                score_str = f"{p_score:>7.3f}"

                if sp["family"] != "splat_probe":
                    _save_contact_sheet(
                        sp=sp,
                        after_scene=ep.final_scene,
                        out_path=lg.run_dir / "contact_sheet.png",
                        title=(
                            f"{sp['task_id']} | {meta['model']} | ok={ok_flag} score={p_score:.2f} | "
                            f"r={ep.renders_used}/{meta['max_renders']} | ${ep.cost_usd:.3f}"
                        ),
                        render_size=args.render_size,
                    )
            except Exception as exc:
                unscored = True
                evaluation = {
                    "scored": False,
                    "family": sp["family"],
                    "task_id": sp["task_id"],
                    "n_turns": ep.n_turns,
                    "stopped_reason": "scorer_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "model_usage": outcome.usage,
                }
                p_score = None
                ok_flag = False
                score_str = "  SERR"

        sb = sandboxes_by_task[rid]
        lg.finalize(
            final_scene=ep.final_scene,
            final_answer=ep.final_answer,
            budget=sb.budget,
            evaluation=evaluation,
        )

        row = {
            "run_id": rid,
            "model": meta["model"],
            "family": sp["family"],
            "task_id": sp["task_id"],
            "n_splats": meta["n_splats"],
            "seed": args.seed_base,
            "max_renders": meta["max_renders"],
            "harness_config_hash": meta["harness_config_hash"],
            "scored": not unscored,
            "resumed": False,
            "turns": ep.n_turns,
            "renders_used": ep.renders_used,
            "primary_score": p_score,
            "success": ok_flag,
            "cost_usd": round(ep.cost_usd, 6),
            "stopped_reason": ep.stopped_reason,
        }
        rows.append(row)
        _write_summary()
        ok_txt = "YES" if ok_flag else ("ERR" if unscored else "NO")
        print(
            f"{meta['model']:<28} {sp['family']:<20} {sp['task_id']:<28} {meta['n_splats']:>6} "
            f"{ep.renders_used:>2} {ep.n_turns:>3} {score_str} {ok_txt:>4} "
            f"${ep.cost_usd:>6.3f} {ep.stopped_reason}",
            flush=True,
        )

    prior_ledger_spend = _read_spend_ledger(ledger_path)
    resumed_cost = sum(float(r.get("cost_usd") or 0.0) for r in resumed_rows)
    already_spent = max(prior_ledger_spend, resumed_cost)
    remaining_cap = max(0.0, args.max_cost_usd - already_spent)
    if already_spent > 0:
        print(
            f"Prior ledger spend in {args.out_dir}: ${already_spent:.4f} -> "
            f"remaining sweep cap ${remaining_cap:.4f}"
        )

    if tasks:
        sweep = run_benchmark_sweep(
            tasks,
            max_cost_usd=remaining_cap,
            max_episode_cost_usd=args.max_episode_cost_usd,
            on_episode_complete=_on_complete,
        )
        total_cumulative = already_spent + sweep.total_cost_usd
        print("-" * 124)
        print(
            f"Port zero-hint/scaling sweep finished ({sweep.stopped_reason}): {len(sweep.outcomes)} executed, "
            f"{len(resumed_rows)} resumed, {len(sweep.skipped_task_ids)} skipped, "
            f"session=${sweep.total_cost_usd:.4f}, cumulative=${total_cumulative:.4f} / ${args.max_cost_usd:.2f}"
        )
    else:
        print("All requested episodes already completed and verified via config hash.")
    _write_summary()
    print(f"Saved port-scaling summary -> {summary_path}")


if __name__ == "__main__":
    main()

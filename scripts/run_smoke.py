"""~$0.15 four-provider live plumbing smoke test before launching flagship experiments.

Validates live API keys, tool calling (`exec_python`, `render_scene`, `finish`),
multimodal PNG ingestion, prompt caching headers, and exact real-API token/cost
accounting on the cheapest fast model from each provider under a hard `$0.35` cap.

Examples:
    uv run python scripts/run_smoke.py --dry-run
    uv run python scripts/run_smoke.py --mock
    uv run python scripts/run_smoke.py --max-cost-usd 0.35
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from splat_space.benchmarks import build_target_scene, inject_in_distribution_floaters
from splat_space.benchmarks.tasks import build_exp2_prompt
from splat_space.gs2d import SplatScene2D
from splat_space.models import (
    CostBudget,
    create_adapter,
    estimate_episode_cost,
    load_dotenv_if_present,
)
from splat_space.runner import SweepEpisodeTask, run_benchmark_sweep
from splat_space.sandbox import RunAuditLogger, SandboxConfig, SplatSandbox

SMOKE_MODELS: tuple[str, ...] = (
    "openai:gpt-6-luna",
    "anthropic:claude-haiku-5-5",
    "gemini:gemini-4-hydrogen",
    "fireworks:glm-5p3-flash",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny 4-provider live API smoke test.")
    parser.add_argument("--models", nargs="+", default=list(SMOKE_MODELS))
    parser.add_argument("--mock", action="store_true", help="Run $0 mock adapter instead.")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=0.35)
    parser.add_argument("--max-episode-cost-usd", type=float, default=0.10)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/gs2d_v2"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: outputs/smoke/<timestamp>).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv_if_present()

    models = ["mock:heuristic"] if args.mock else args.models
    est_total = 0.0
    print("\n4-Provider Smoke Test Preview (1 scene x 1 defect x 1 render, max 4 turns):")
    for m in models:
        est = estimate_episode_cost(m, turns=args.max_turns, renders=1, render_size=256)
        est_total += est.uncached_cost_usd
        print(f"  {m:<32} est=${est.uncached_cost_usd:.4f} (cap <= ${args.max_episode_cost_usd:.2f})")
    print(f"  TOTAL est=${est_total:.4f} (hard sweep cap <= ${args.max_cost_usd:.2f})\n")
    if args.dry_run:
        return

    clean_path = args.dataset_dir / "park_river_map" / "clean.npz"
    if clean_path.exists():
        clean = SplatScene2D.load_npz(clean_path)
    else:
        spec = build_target_scene("park_river_map", height=64, width=64)
        from splat_space.gs2d import fit_2dgs

        clean = fit_2dgs(spec.image, n_splats=40, steps=60, seed=42, background=spec.background).scene

    bm = inject_in_distribution_floaters(clean, seed=999, severity="mild")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out_dir if args.out_dir is not None else Path("outputs/smoke") / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[SweepEpisodeTask] = []
    for m in models:
        safe = m.replace(":", "_").replace("/", "_")
        rdir = out_dir / safe
        cfg = SandboxConfig(
            max_renders=1,
            max_exec_steps=args.max_turns,
            render_height=64,
            render_width=64,
            render_display_scale=4,
            block_self_render=True,
        )

        def _mk_adapter(budget: CostBudget | None, ms: str = m):
            return create_adapter(ms, max_tokens=2048, cost_budget=budget)

        def _mk_sandbox(rd: Path = rdir, c: SandboxConfig = cfg):
            return SplatSandbox(bm.corrupted_scene, config=c, render_dir=rd / "renders")

        def _mk_logger(rd: Path = rdir, c: SandboxConfig = cfg, ms: str = m):
            return RunAuditLogger(
                rd,
                experiment="live_smoke_test",
                scene_name="park_river_map",
                model_name=ms,
                seed=999,
                sandbox_config=c,
                initial_scene=bm.corrupted_scene,
            )

        tasks.append(
            SweepEpisodeTask(
                task_id=safe,
                adapter_factory=_mk_adapter,
                sandbox_factory=_mk_sandbox,
                task_prompt=(
                    build_exp2_prompt()
                    + "\nSmoke test: spend 1 render to inspect the scene, run 1 quick Python check, then call `finish`."
                ),
                logger_factory=_mk_logger,
                max_turns=args.max_turns,
                metadata={"model": m},
            )
        )

    sweep = run_benchmark_sweep(
        tasks,
        max_cost_usd=0.0 if args.mock else args.max_cost_usd,
        max_episode_cost_usd=0.0 if args.mock else args.max_episode_cost_usd,
    )
    print(f"{'Model':<32} {'Turns':>5} {'R':>3} {'InTok':>7} {'OutTok':>7} {'Cost':>8} {'Status'}")
    print("-" * 86)
    for o in sweep.outcomes:
        u = o.usage
        err = f" ({o.episode.error})" if o.episode.error else ""
        print(
            f"{o.model_name:<32} {o.episode.n_turns:>5} {o.episode.renders_used:>3} "
            f"{u.get('input_tokens', 0):>7} {u.get('output_tokens', 0):>7} "
            f"${o.episode.cost_usd:>7.4f} {o.episode.stopped_reason}{err}"
        )
    (out_dir / "smoke_summary.json").write_text(
        json.dumps(sweep.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSmoke test total spend: ${sweep.total_cost_usd:.4f} | Log: {out_dir / 'smoke_summary.json'}")


if __name__ == "__main__":
    main()

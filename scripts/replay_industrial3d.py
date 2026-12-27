"""$0 Offline Trace-Replay Verifier for the industrial Tanks & Temples 3DGS suite.

Re-executes every logged agent Python step (`steps/event_*_exec.json`) sequentially inside
a fresh `SplatSandbox3D` against the frozen initial `.npz` scene — with ZERO API keys and
$0 cost — verifying that every reported PASS/FAIL grade and metric reproduces deterministically.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from splat_space.gs3d.industrial import DEFAULT_PHASE6_DIR, load_phase6_tasks, score_industrial_task
from splat_space.gs3d.sandbox import SandboxConfig3D, SplatSandbox3D
from splat_space.gs3d.scene import scene3d_sha256


def replay_episode_dir(
    run_dir: Path,
    tasks: dict[str, Any],
    *,
    scorer: Callable[..., dict[str, Any]] = score_industrial_task,
) -> dict[str, Any]:
    mf = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    ev_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    ev = ev_doc.get("evaluation", {})
    task_id = str(mf["scene_name"])
    task = tasks[task_id]
    init_sc = task.load_initial_scene()

    logged_init_sha = str(mf.get("initial_scene_sha256", ""))
    actual_init_sha = scene3d_sha256(init_sc)
    init_sha_match = bool(logged_init_sha) and (actual_init_sha == logged_init_sha)

    scfg = mf.get("sandbox_config", {})
    cfg = SandboxConfig3D(
        max_renders=int(scfg.get("max_renders", 4)),
        max_exec_steps=max(40, int(scfg.get("max_exec_steps", 26))),
        timeout_seconds=float(scfg.get("timeout_seconds", 15.0)),
        max_output_chars=int(scfg.get("max_output_chars", 6000)),
        max_memory_mb=int(scfg.get("max_memory_mb", 2048)),
        max_splats=int(scfg.get("max_splats", 40_000)),
        render_size=int(scfg.get("render_size", 256)),
        allow_python=True,
        block_self_render=True,
        default_camera=str(scfg.get("default_camera", "iso_se")),
    )
    sb = SplatSandbox3D(init_sc, config=cfg, cameras=task.agent_cameras)

    steps_dir = run_dir / "steps"
    exec_files = sorted(steps_dir.glob("event_*_exec.json"))
    n_exec = 0
    for ef in exec_files:
        step = json.loads(ef.read_text(encoding="utf-8"))
        code = step.get("code", "")
        if code:
            sb.execute(code)
            n_exec += 1

    replayed_sha = scene3d_sha256(sb.scene)
    logged_sha = str(ev_doc.get("final_scene_sha256", ""))
    final_ans = ev_doc.get("final_answer") or ev.get("final_summary") or ""
    replayed_metrics = scorer(init_sc, sb.scene, task, final_ans)
    logged_pass = bool(ev.get("success", False))
    replayed_pass = bool(replayed_metrics.get("passed", False))
    logged_score = float(ev.get("primary_score", 0.0))
    replayed_score = float(replayed_metrics.get("score", 0.0))

    return {
        "run_id": run_dir.name,
        "model": mf.get("model_name"),
        "task_id": task_id,
        "n_exec_replayed": n_exec,
        "init_sha256_exact_match": init_sha_match,
        "sha256_exact_match": replayed_sha == logged_sha,
        "pass_exact_match": replayed_pass == logged_pass,
        "score_diff": round(abs(replayed_score - logged_score), 6),
        "logged_pass": logged_pass,
        "replayed_pass": replayed_pass,
        "logged_score": logged_score,
        "replayed_score": replayed_score,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Offline $0 trace-replay verifier for industrial 3DGS episodes."
    )
    ap.add_argument("--root", type=Path, default=Path("outputs/phase6_industrial/official"))
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_PHASE6_DIR)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of episodes to replay (0 = all).")
    args = ap.parse_args()

    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        sys.exit(
            f"Missing industrial 3DGS dataset manifest at {manifest_path}.\n"
            "First download and build the Tanks & Temples scenes:\n"
            "  uv run splat-space download industrial\n"
            "  uv run splat-space build industrial"
        )
    if not args.root.exists():
        sys.exit(
            f"Trace root directory not found: {args.root}\n"
            "Unpack the release trace bundle into outputs/ or pass --root <dir>."
        )

    tasks = load_phase6_tasks(args.data_dir)
    run_dirs = sorted(p.parent for p in args.root.rglob("evaluation.json") if "_archived_attempts" not in p.parts)
    if args.limit > 0:
        run_dirs = run_dirs[: args.limit]

    print(f"Scanning {len(run_dirs)} industrial 3DGS episode directories offline ($0, zero API keys)...")
    print(f"{'Run ID':<64} {'Steps':>5} {'Init':>4} {'SHA':>4} {'Pass':>5} {'dScore':>8}")
    print("-" * 97)
    n_scored = 0
    n_init_match = 0
    n_pass_match = 0
    n_sha_match = 0
    n_score_match = 0
    for rd in run_dirs:
        ev = json.loads((rd / "evaluation.json").read_text(encoding="utf-8")).get("evaluation", {})
        if not ev.get("scored"):
            continue
        n_scored += 1
        r = replay_episode_dir(rd, tasks)
        score_ok = r["score_diff"] <= 1e-4
        n_init_match += int(r["init_sha256_exact_match"])
        n_pass_match += int(r["pass_exact_match"])
        n_sha_match += int(r["sha256_exact_match"])
        n_score_match += int(score_ok)
        print(
            f"{r['run_id'][:64]:<64} {r['n_exec_replayed']:>5} "
            f"{'OK' if r['init_sha256_exact_match'] else 'DIFF':>4} "
            f"{'OK' if r['sha256_exact_match'] else 'DIFF':>4} "
            f"{'OK' if r['pass_exact_match'] else 'FAIL':>5} {r['score_diff']:>8.5f}"
        )

    print(
        f"\nVerified {n_scored} scored runs: "
        f"{n_init_match}/{n_scored} initial-scene match, "
        f"{n_pass_match}/{n_scored} pass-exact, "
        f"{n_score_match}/{n_scored} score-exact, "
        f"{n_sha_match}/{n_scored} bit-exact SHA256."
    )
    if n_scored == 0:
        sys.exit("No scored episodes found to replay.")
    if (
        n_init_match != n_scored
        or n_pass_match != n_scored
        or n_score_match != n_scored
        or n_sha_match != n_scored
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()

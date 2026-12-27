"""Immutable per-run audit logger writing manifests, step traces, and renders."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from splat_space.gs2d.metrics import compute_splat_diff
from splat_space.gs2d.renderer import save_render
from splat_space.gs2d.scene import SplatScene2D
from splat_space.sandbox.budget import RenderBudget, RenderRecord
from splat_space.sandbox.executor import ExecResult, SandboxConfig, scene_sha256


def _detect_git_state() -> tuple[str | None, bool | None]:
    commit: str | None = None
    dirty: bool | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return commit, dirty


class RunAuditLogger:
    """Writes a complete, reproducible audit bundle for a single experiment run."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        experiment: str,
        scene_name: str,
        model_name: str,
        seed: int,
        sandbox_config: SandboxConfig,
        initial_scene: SplatScene2D,
        adapter_config: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.steps_dir = self.run_dir / "steps"
        self.renders_dir = self.run_dir / "renders"
        self.steps_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)

        self._initial_scene = initial_scene.copy()
        self._sandbox_config = sandbox_config
        self._event_counter = 0

        # Persist initial state & reference render (never placed in sandbox cwd)
        initial_scene.save_npz(self.run_dir / "initial_splats.npz")
        save_render(
            initial_scene,
            self.run_dir / "initial_render.png",
            height=sandbox_config.render_height,
            width=sandbox_config.render_width,
        )

        git_commit, git_dirty = _detect_git_state()
        self._manifest: dict[str, Any] = {
            "experiment": experiment,
            "scene_name": scene_name,
            "model_name": model_name,
            "seed": seed,
            "started_utc": datetime.now(UTC).isoformat(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "sandbox_config": sandbox_config.to_dict(),
            "adapter_config": adapter_config or {},
            "initial_scene_sha256": scene_sha256(initial_scene),
            "initial_scene_summary": initial_scene.summary(),
            "extra_metadata": extra_metadata or {},
        }
        self._write_json(self.run_dir / "manifest.json", self._manifest)

    @property
    def event_count(self) -> int:
        return self._event_counter

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def log_exec_step(
        self,
        *,
        code: str,
        result: ExecResult,
        reasoning: str | None = None,
    ) -> Path:
        self._event_counter += 1
        payload = {
            "event_index": self._event_counter,
            "event_type": "exec",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "reasoning": reasoning,
            "code": code,
            "result": result.to_dict(),
        }
        out = self.steps_dir / f"event_{self._event_counter:03d}_exec.json"
        self._write_json(out, payload)
        return out

    def log_render_step(
        self,
        *,
        record: RenderRecord,
        reasoning: str | None = None,
    ) -> Path:
        self._event_counter += 1
        payload = {
            "event_index": self._event_counter,
            "event_type": "render",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "reasoning": reasoning,
            "record": record.to_dict(),
        }
        out = self.steps_dir / f"event_{self._event_counter:03d}_render.json"
        self._write_json(out, payload)
        return out

    def log_final_answer(self, *, answer: str, reasoning: str | None = None) -> Path:
        self._event_counter += 1
        payload = {
            "event_index": self._event_counter,
            "event_type": "final_answer",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "reasoning": reasoning,
            "answer": answer,
        }
        out = self.steps_dir / f"event_{self._event_counter:03d}_final.json"
        self._write_json(out, payload)
        return out

    def log_budget_stop(
        self,
        *,
        reason: str,
        spent_usd: float,
        max_cost_usd: float,
        scope: str = "episode",
    ) -> Path:
        self._event_counter += 1
        payload = {
            "event_index": self._event_counter,
            "event_type": "cost_budget_stop",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "scope": scope,
            "spent_usd": round(float(spent_usd), 6),
            "max_cost_usd": round(float(max_cost_usd), 6),
            "reason": reason,
        }
        out = self.steps_dir / f"event_{self._event_counter:03d}_budget_stop.json"
        self._write_json(out, payload)
        return out

    def log_invalid_step(self, *, reason: str) -> Path:
        self._event_counter += 1
        payload = {
            "event_index": self._event_counter,
            "event_type": "invalid_action",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "reason": reason,
        }
        out = self.steps_dir / f"event_{self._event_counter:03d}_invalid.json"
        self._write_json(out, payload)
        return out

    def finalize(
        self,
        *,
        final_scene: SplatScene2D,
        budget: RenderBudget,
        evaluation: dict[str, Any],
        final_answer: str | None = None,
    ) -> Path:
        """Save final splats, final render, evaluation JSON, and human-readable summary.md."""
        final_scene.save_npz(self.run_dir / "final_splats.npz")
        save_render(
            final_scene,
            self.run_dir / "final_render.png",
            height=self._sandbox_config.render_height,
            width=self._sandbox_config.render_width,
        )
        total_diff = compute_splat_diff(self._initial_scene, final_scene)

        eval_payload = {
            "finished_utc": datetime.now(UTC).isoformat(),
            "final_scene_sha256": scene_sha256(final_scene),
            "final_scene_summary": final_scene.summary(),
            "total_splat_diff": total_diff.to_dict(),
            "render_budget": budget.to_dict(),
            "total_events": self._event_counter,
            "final_answer": final_answer,
            "evaluation": evaluation,
        }
        eval_path = self.run_dir / "evaluation.json"
        self._write_json(eval_path, eval_payload)

        summary_lines = [
            f"# Run Summary: {self._manifest['experiment']} / {self._manifest['scene_name']}",
            "",
            f"- **Model:** `{self._manifest['model_name']}`",
            f"- **Seed:** `{self._manifest['seed']}`",
            f"- **Renders used:** `{budget.used} / {budget.max_renders}`",
            f"- **Splats:** `{total_diff.n_before} -> {total_diff.n_after}` "
            f"(added `{total_diff.n_added}`, removed `{total_diff.n_removed}`, "
            f"`{total_diff.pct_params_changed:.2f}%` params changed)",
            "",
            "## Evaluation",
            "```json",
            json.dumps(evaluation, indent=2, sort_keys=True),
            "```",
        ]
        if final_answer:
            summary_lines.extend(["", "## Final Answer", "", final_answer])
        (self.run_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        return eval_path

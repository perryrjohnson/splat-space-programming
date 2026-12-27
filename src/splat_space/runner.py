"""End-to-end episode & sweep runners connecting ModelAdapter, SplatSandbox, and CostBudget."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from splat_space.gs2d.scene import SplatScene2D
from splat_space.models.base import AgentAction, ModelAdapter, TurnObservation, UsageTracker
from splat_space.models.pricing import (
    CostBudget,
    CostBudgetExceeded,
    get_model_pricing,
)
from splat_space.sandbox.budget import RenderBudgetExceeded
from splat_space.sandbox.executor import SplatSandbox
from splat_space.sandbox.logger import RunAuditLogger


@dataclass(frozen=True)
class EpisodeResult:
    """Summary of one complete agent episode inside the sandbox."""

    final_scene: SplatScene2D
    final_answer: str | None
    n_turns: int
    renders_used: int
    exec_steps_used: int
    stopped_reason: str  # "finished" | "max_turns" | "cost_budget_exceeded" | "api_error"
    cost_usd: float = 0.0
    stopped_budget_scope: str | None = None
    error: str | None = None


def _adapter_is_free(adapter: ModelAdapter) -> bool:
    tracker = getattr(adapter, "usage", None)
    if isinstance(tracker, UsageTracker):
        pricing = tracker.resolve_pricing(strict=False)
        if pricing is not None:
            return pricing.is_free
    pricing = get_model_pricing(adapter.name, strict=False)
    return bool(pricing is not None and pricing.is_free)


def _current_adapter_cost(adapter: ModelAdapter) -> float:
    summary = adapter.usage_summary()
    return float(summary.get("cost_usd", 0.0) or 0.0)


def _format_assistant_action(action: AgentAction) -> str:
    """Serialize an assistant tool call concisely so the model sees its own past edits."""
    parts: list[str] = []
    if action.assistant_text:
        parts.append(action.assistant_text)
    if action.reasoning and action.reasoning != action.assistant_text:
        parts.append(f"Reasoning: {action.reasoning}")
    if action.action == "exec":
        parts.append(f"Tool call `exec_python`:\n```python\n{action.code or ''}\n```")
    elif action.action == "render":
        if action.camera:
            parts.append(f"Tool call `render_scene(tag={action.tag or 'view'!r}, camera={action.camera!r})`")
        else:
            parts.append(f"Tool call `render_scene(tag={action.tag or 'view'!r})`")
    elif action.action == "finish":
        parts.append(f"Tool call `finish`: {action.answer or ''}")
    else:
        parts.append(f"Invalid tool call ({action.action}): {action.answer or ''}")
    return "\n".join(parts)


def run_agent_episode(
    *,
    adapter: ModelAdapter,
    sandbox: SplatSandbox,
    task_prompt: str,
    logger: RunAuditLogger | None = None,
    max_turns: int = 25,
    max_cost_usd: float | None = None,
    cost_budget: CostBudget | None = None,
    raise_on_cost_limit: bool = False,
) -> EpisodeResult:
    """Execute a multi-turn Splat-Space Programming episode inside the strict sandbox.

    Preserves alternating assistant actions and tool observations in `history` so
    multi-turn models can inspect their own prior Python edits and `scratch` keys.
    Enforces hard USD caps via `max_cost_usd` (per episode) and/or `cost_budget`
    (shared across a sweep).
    """
    if max_cost_usd is not None and max_cost_usd < 0.0:
        raise ValueError(f"max_cost_usd must be >= 0.0, got {max_cost_usd}")

    tracker = getattr(adapter, "usage", None)
    has_tracker = isinstance(tracker, UsageTracker)
    if has_tracker and (max_cost_usd is not None or cost_budget is not None):
        tracker.configure_budget(max_cost_usd=max_cost_usd, shared_budget=cost_budget)
        # Fail closed early if a paid cap is configured for an unpriced model
        tracker.resolve_pricing(strict=True)

    is_free = _adapter_is_free(adapter)
    last_recorded_cost = _current_adapter_cost(adapter)

    initial_summary = json.dumps(sandbox.scene.summary(), indent=2, sort_keys=True)
    py_steps_avail = (
        0
        if not sandbox.config.allow_python
        else max(0, sandbox.config.max_exec_steps - sandbox.step_count)
    )
    py_budget_str = (
        "0 python steps (Python execution disabled)"
        if not sandbox.config.allow_python
        else f"up to {min(max_turns, py_steps_avail)} python steps"
    )
    blind_note = (
        "\nSelf-rendering in Python (writing a forward pixel grid renderer) is blocked."
        if sandbox.config.block_self_render
        else ""
    )
    history: list[TurnObservation] = [
        TurnObservation(
            turn_index=0,
            role="system",
            text=(
                f"{task_prompt}\n\n"
                f"Initial splat summary:\n{initial_summary}\n"
                f"Budget: {sandbox.budget.remaining} renders, {max_turns} turns max "
                f"({py_budget_str}).{blind_note}"
            ),
            renders_remaining=sandbox.budget.remaining,
            steps_remaining=py_steps_avail,
        )
    ]

    final_answer: str | None = None
    stopped_reason = "max_turns"
    stopped_budget_scope: str | None = None
    turns_completed = 0

    def _handle_budget_exceeded(exc: CostBudgetExceeded) -> None:
        nonlocal stopped_reason, stopped_budget_scope
        stopped_reason = "cost_budget_exceeded"
        stopped_budget_scope = exc.scope
        if logger is not None:
            logger.log_budget_stop(
                reason=str(exc),
                spent_usd=exc.spent_usd,
                max_cost_usd=exc.max_cost_usd,
                scope=exc.scope,
            )
        if raise_on_cost_limit:
            raise exc

    for turn in range(1, max_turns + 1):
        # Pre-turn hard kill-switch check (covers custom adapters without UsageTracker too)
        try:
            current_cost = _current_adapter_cost(adapter)
            if max_cost_usd is not None and not is_free and current_cost >= max_cost_usd:
                raise CostBudgetExceeded(
                    f"Episode cost budget reached before turn {turn}: "
                    f"spent=${current_cost:.4f}, cap=${max_cost_usd:.4f}.",
                    spent_usd=current_cost,
                    max_cost_usd=max_cost_usd,
                    scope="episode",
                )
            if cost_budget is not None:
                cost_budget.check_before_call(is_free_model=is_free)
            action = adapter.next_action(task_prompt, history)
        except CostBudgetExceeded as exc:
            _handle_budget_exceeded(exc)
            break

        # Post-call accounting for custom adapters that do not attach a UsageTracker
        post_cost = _current_adapter_cost(adapter)
        if not has_tracker:
            delta = max(0.0, post_cost - last_recorded_cost)
            last_recorded_cost = post_cost
            try:
                if cost_budget is not None and delta > 0.0:
                    cost_budget.record_spend(delta, calls=1)
                if max_cost_usd is not None and delta > 0.0 and post_cost > max_cost_usd + 1e-12:
                    raise CostBudgetExceeded(
                        f"Episode cost budget exceeded on turn {turn}: "
                        f"spent=${post_cost:.4f} > cap=${max_cost_usd:.4f}.",
                        spent_usd=post_cost,
                        max_cost_usd=max_cost_usd,
                        scope="episode",
                    )
            except CostBudgetExceeded as exc:
                _handle_budget_exceeded(exc)
                break

        if action.action == "finish":
            turns_completed += 1
            final_answer = action.answer or ""
            stopped_reason = "finished"
            if logger is not None:
                logger.log_final_answer(answer=final_answer, reasoning=action.reasoning)
            break

        # Record the assistant's own action so future turns retain code/edit/tool-call memory
        call_id = action.tool_call_id if action.action in ("exec", "render") else None
        history.append(
            TurnObservation(
                turn_index=turn,
                role="assistant",
                text=_format_assistant_action(action),
                renders_remaining=sandbox.budget.remaining,
                steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                tool_call_id=call_id,
                tool_name=action.tool_name if call_id else None,
                tool_args=dict(action.tool_args) if (call_id and action.tool_args is not None) else None,
                assistant_text=action.assistant_text,
            )
        )
        turns_completed += 1

        if action.action == "exec":
            code = action.code or ""
            result = sandbox.execute(code)
            if logger is not None:
                logger.log_exec_step(code=code, result=result, reasoning=action.reasoning)

            obs_parts = [f"status={result.status} committed={result.committed}"]
            if result.stdout:
                obs_parts.append(f"stdout:\n{result.stdout}")
            if result.stderr:
                obs_parts.append(f"stderr:\n{result.stderr}")
            if result.error:
                obs_parts.append(f"error:\n{result.error}")
            if result.diff is not None:
                obs_parts.append(
                    f"splats: {result.diff.n_before} -> {result.diff.n_after} "
                    f"({result.diff.pct_params_changed:.2f}% params changed)"
                )

            history.append(
                TurnObservation(
                    turn_index=turn,
                    role="tool",
                    text="\n".join(obs_parts),
                    renders_remaining=sandbox.budget.remaining,
                    steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                    tool_call_id=call_id,
                    tool_name=action.tool_name if call_id else None,
                )
            )

        elif action.action == "render":
            tag = action.tag or f"turn_{turn}"
            try:
                if getattr(sandbox, "supports_camera_selection", False):
                    _, record = sandbox.render(tag=tag, camera=action.camera)
                else:
                    _, record = sandbox.render(tag=tag)
                if logger is not None:
                    logger.log_render_step(record=record, reasoning=action.reasoning)
                cam_note = f", camera={record.tag}" if getattr(sandbox, "supports_camera_selection", False) else ""
                history.append(
                    TurnObservation(
                        turn_index=turn,
                        role="tool",
                        text=(
                            f"Rendered view #{record.render_index} ({record.width}x{record.height}, "
                            f"n_splats={record.n_splats}{cam_note}). Remaining renders: {sandbox.budget.remaining}."
                        ),
                        image_path=record.image_path,
                        renders_remaining=sandbox.budget.remaining,
                        steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                        tool_call_id=call_id,
                        tool_name=action.tool_name if call_id else None,
                    )
                )
            except (RenderBudgetExceeded, ValueError) as exc:
                history.append(
                    TurnObservation(
                        turn_index=turn,
                        role="tool",
                        text=f"Render denied: {exc}",
                        renders_remaining=sandbox.budget.remaining,
                        steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                        tool_call_id=call_id,
                        tool_name=action.tool_name if call_id else None,
                    )
                )
        elif action.action == "invalid":
            reason = action.answer or "invalid tool call"
            if logger is not None:
                logger.log_invalid_step(reason=reason)
            history.append(
                TurnObservation(
                    turn_index=turn,
                    role="tool",
                    text=(
                        f"Tool call error: {reason}. "
                        "Please emit a valid call to `exec_python`, `render_scene`, or `finish`."
                    ),
                    renders_remaining=sandbox.budget.remaining,
                    steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                )
            )
        else:
            history.append(
                TurnObservation(
                    turn_index=turn,
                    role="tool",
                    text=f"Unknown action '{action.action}'. Use 'exec', 'render', or 'finish'.",
                    renders_remaining=sandbox.budget.remaining,
                    steps_remaining=max(0, sandbox.config.max_exec_steps - sandbox.step_count),
                )
            )

        # If the paid-for turn pushed cumulative spend past a hard cap, stop cleanly
        # AFTER executing and committing the paid-for action so paid work isn't discarded.
        post_turn_cost = _current_adapter_cost(adapter)
        if max_cost_usd is not None and not is_free and post_turn_cost > max_cost_usd + 1e-12:
            _handle_budget_exceeded(
                CostBudgetExceeded(
                    f"Episode cost budget exceeded after turn {turn}: "
                    f"spent=${post_turn_cost:.4f} > cap=${max_cost_usd:.4f}.",
                    spent_usd=post_turn_cost,
                    max_cost_usd=max_cost_usd,
                    scope="episode",
                )
            )
            break
        if cost_budget is not None and not is_free and cost_budget.spent_usd > cost_budget.max_cost_usd + 1e-12:
            _handle_budget_exceeded(
                CostBudgetExceeded(
                    f"Sweep cost budget exceeded after turn {turn}: "
                    f"spent=${cost_budget.spent_usd:.4f} > cap=${cost_budget.max_cost_usd:.4f}.",
                    spent_usd=cost_budget.spent_usd,
                    max_cost_usd=cost_budget.max_cost_usd,
                    scope="sweep",
                )
            )
            break

    return EpisodeResult(
        final_scene=sandbox.scene,
        final_answer=final_answer,
        n_turns=turns_completed,
        renders_used=sandbox.budget.used,
        exec_steps_used=sandbox.step_count,
        stopped_reason=stopped_reason,
        cost_usd=round(_current_adapter_cost(adapter), 6),
        stopped_budget_scope=stopped_budget_scope,
    )


@dataclass(frozen=True)
class SweepEpisodeTask:
    """One scheduled episode inside a cost-capped benchmark sweep."""

    task_id: str
    adapter_factory: Callable[[CostBudget | None], ModelAdapter]
    sandbox_factory: Callable[[], SplatSandbox]
    task_prompt: str
    logger_factory: Callable[[], RunAuditLogger] | None = None
    max_turns: int = 25
    max_cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepEpisodeOutcome:
    """Result & usage metadata for one executed episode in a sweep."""

    task_id: str
    model_name: str
    episode: EpisodeResult
    usage: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepResult:
    """Aggregate summary of a multi-episode benchmark sweep."""

    outcomes: tuple[SweepEpisodeOutcome, ...]
    skipped_task_ids: tuple[str, ...]
    total_cost_usd: float
    max_cost_usd: float | None
    stopped_reason: str  # "completed" | "cost_budget_exceeded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_executed": len(self.outcomes),
            "n_skipped": len(self.skipped_task_ids),
            "skipped_task_ids": list(self.skipped_task_ids),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "max_cost_usd": round(self.max_cost_usd, 6) if self.max_cost_usd is not None else None,
            "stopped_reason": self.stopped_reason,
            "episodes": [
                {
                    "task_id": o.task_id,
                    "model_name": o.model_name,
                    "stopped_reason": o.episode.stopped_reason,
                    "n_turns": o.episode.n_turns,
                    "renders_used": o.episode.renders_used,
                    "exec_steps_used": o.episode.exec_steps_used,
                    "cost_usd": o.episode.cost_usd,
                    "error": o.episode.error,
                    "usage": o.usage,
                    "metadata": o.metadata,
                }
                for o in self.outcomes
            ],
        }


def run_benchmark_sweep(
    tasks: Sequence[SweepEpisodeTask],
    *,
    max_cost_usd: float | None = None,
    max_episode_cost_usd: float | None = None,
    raise_on_cost_limit: bool = False,
    raise_on_error: bool = False,
    on_episode_complete: Callable[[SweepEpisodeOutcome], None] | None = None,
) -> SweepResult:
    """Run a sequence of benchmark episodes under a hard sweep-wide USD cap.

    Shares one `CostBudget` across all episodes. Once the sweep cap is exhausted,
    any remaining episodes are skipped without making further API calls. Transient
    or provider errors inside one episode are isolated (`stopped_reason="api_error"`)
    unless `raise_on_error=True` so already-paid-for results are preserved.
    """
    sweep_budget = CostBudget(max_cost_usd, scope="sweep") if max_cost_usd is not None else None
    outcomes: list[SweepEpisodeOutcome] = []
    skipped: list[str] = []
    stopped_reason = "completed"
    total_cost = 0.0

    for idx, task in enumerate(tasks):
        adapter = task.adapter_factory(sweep_budget)
        is_free = _adapter_is_free(adapter)

        if sweep_budget is not None and not is_free and sweep_budget.exhausted:
            stopped_reason = "cost_budget_exceeded"
            skipped.extend(t.task_id for t in tasks[idx:])
            if raise_on_cost_limit:
                raise CostBudgetExceeded(
                    f"Sweep cost budget exhausted before task '{task.task_id}': "
                    f"spent=${sweep_budget.spent_usd:.4f}, cap=${sweep_budget.max_cost_usd:.4f}.",
                    spent_usd=sweep_budget.spent_usd,
                    max_cost_usd=sweep_budget.max_cost_usd,
                    scope="sweep",
                )
            break

        ep_caps = [c for c in (max_episode_cost_usd, task.max_cost_usd) if c is not None]
        ep_cap = min(ep_caps) if ep_caps else None

        sandbox = task.sandbox_factory()
        logger = task.logger_factory() if task.logger_factory is not None else None
        try:
            episode = run_agent_episode(
                adapter=adapter,
                sandbox=sandbox,
                task_prompt=task.task_prompt,
                logger=logger,
                max_turns=task.max_turns,
                max_cost_usd=ep_cap,
                cost_budget=sweep_budget,
                raise_on_cost_limit=raise_on_cost_limit,
            )
        except CostBudgetExceeded:
            raise
        except Exception as exc:
            if raise_on_error:
                raise
            observed_turns = (
                getattr(logger, "event_count", 0)
                if logger is not None
                else (sandbox.step_count + sandbox.budget.used)
            )
            episode = EpisodeResult(
                final_scene=sandbox.scene,
                final_answer=None,
                n_turns=max(observed_turns, sandbox.step_count + sandbox.budget.used),
                renders_used=sandbox.budget.used,
                exec_steps_used=sandbox.step_count,
                stopped_reason="api_error",
                cost_usd=round(_current_adapter_cost(adapter), 6),
                error=f"{type(exc).__name__}: {exc}",
            )

        total_cost += episode.cost_usd
        outcome = SweepEpisodeOutcome(
            task_id=task.task_id,
            model_name=adapter.name,
            episode=episode,
            usage=adapter.usage_summary(),
            metadata=dict(task.metadata),
        )
        outcomes.append(outcome)
        if on_episode_complete is not None:
            on_episode_complete(outcome)

        if (
            episode.stopped_reason == "cost_budget_exceeded"
            and sweep_budget is not None
            and (sweep_budget.exhausted or episode.stopped_budget_scope == "sweep")
        ):
            stopped_reason = "cost_budget_exceeded"
            skipped.extend(t.task_id for t in tasks[idx + 1 :])
            break

    final_cost = sweep_budget.spent_usd if sweep_budget is not None else total_cost
    return SweepResult(
        outcomes=tuple(outcomes),
        skipped_task_ids=tuple(skipped),
        total_cost_usd=round(final_cost, 6),
        max_cost_usd=max_cost_usd,
        stopped_reason=stopped_reason,
    )

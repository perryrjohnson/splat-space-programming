"""Unit tests for model pricing table, UsageTracker kill-switch, and sweep CostBudget ($0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from splat_space.gs2d import SplatScene2D
from splat_space.models import (
    PRICING_TABLE,
    AgentAction,
    CostBudget,
    CostBudgetExceeded,
    HeuristicRepairAgent,
    ModelPricing,
    TurnObservation,
    UnknownModelPricingError,
    UsageTracker,
    create_adapter,
    estimate_episode_cost,
    estimate_image_tokens,
    get_model_pricing,
)
from splat_space.runner import SweepEpisodeTask, run_agent_episode, run_benchmark_sweep
from splat_space.sandbox import RunAuditLogger, SandboxConfig, SplatSandbox


def _tiny_scene(n: int = 8, seed: int = 0) -> SplatScene2D:
    rng = np.random.default_rng(seed)
    return SplatScene2D(
        means=rng.uniform(-0.6, 0.6, size=(n, 2)).astype(np.float32),
        scales=rng.uniform(0.06, 0.12, size=(n, 2)).astype(np.float32),
        rotations=rng.uniform(-np.pi, np.pi, size=(n,)).astype(np.float32),
        opacities=rng.uniform(0.5, 0.9, size=(n,)).astype(np.float32),
        colors=rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32),
        background=(1.0, 1.0, 1.0),
    )


class _MeteredFakeAdapter:
    """Deterministic fake paid adapter using a real UsageTracker (zero network calls)."""

    def __init__(
        self,
        model_name: str,
        actions: list[AgentAction],
        *,
        in_per_call: int = 2_000,
        out_per_call: int = 500,
        max_cost_usd: float | None = None,
        cost_budget: CostBudget | None = None,
    ) -> None:
        self._name = model_name
        self._actions = list(actions)
        self._cursor = 0
        self._in_per_call = in_per_call
        self._out_per_call = out_per_call
        self.usage = UsageTracker(
            model_name=model_name,
            max_cost_usd=max_cost_usd,
            shared_budget=cost_budget,
        )

    @property
    def name(self) -> str:
        return self._name

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        effective_max = self.usage.check_before_call(
            estimated_input_tokens=self._in_per_call,
            requested_max_tokens=4096,
        )
        billed_out = min(self._out_per_call, effective_max)
        self.usage.add(input_tokens=self._in_per_call, output_tokens=billed_out)
        if self._cursor >= len(self._actions):
            return AgentAction(action="finish", answer="done")
        act = self._actions[self._cursor]
        self._cursor += 1
        return act

    def usage_summary(self) -> dict[str, Any]:
        return self.usage.to_dict()


def test_pricing_table_lookup_snapshots_and_unknown_fail_closed() -> None:
    # Small / mid / flagship exist for all three providers
    for prov in ("openai", "anthropic", "gemini"):
        tiers = {p.tier for k, p in PRICING_TABLE.items() if k.startswith(f"{prov}:")}
        assert {"small", "mid", "flagship"}.issubset(tiers)

    # Exact, bare, and dated-snapshot prefix lookups (including Dec 2026 frontier models)
    astra = get_model_pricing("openai:gpt-6.3-astra", strict=True)
    assert astra is not None and astra.input_per_mtok == 8.0 and astra.output_per_mtok == 40.0
    sol = get_model_pricing("openai:gpt-6.2-sol", strict=True)
    assert sol is not None and sol.input_per_mtok == 2.0 and sol.output_per_mtok == 10.0
    opus55 = get_model_pricing("anthropic:claude-opus-5-5", strict=True)
    assert opus55 is not None and opus55.input_per_mtok == 4.0 and opus55.output_per_mtok == 20.0
    neon = get_model_pricing("gemini:gemini-4-neon", strict=True)
    assert neon is not None and neon.input_per_mtok == 3.0 and neon.output_per_mtok == 15.0
    carbon = get_model_pricing("gemini:gemini-4-carbon", strict=True)
    assert carbon is not None and carbon.input_per_mtok == 4.0 and carbon.output_per_mtok == 20.0

    sonnet = get_model_pricing("anthropic:claude-sonnet-4-6", strict=True)
    assert sonnet is not None and sonnet.input_per_mtok == 3.0 and sonnet.output_per_mtok == 15.0
    assert get_model_pricing("claude-sonnet-4-6") == sonnet
    assert get_model_pricing("anthropic:claude-sonnet-4-6-20260217") == sonnet

    # Longest-prefix avoids matching gpt-5-mini to gpt-5
    mini = get_model_pricing("openai:gpt-5-mini-2026-03-01", strict=True)
    base = get_model_pricing("openai:gpt-5", strict=True)
    assert mini is not None and base is not None
    assert mini.input_per_mtok < base.input_per_mtok

    # Unknown model returns None when non-strict, raises when strict
    # Expensive unlisted variant (`gpt-6-pro`) must NOT fail open onto `gpt-6`!
    assert get_model_pricing("openai:nonexistent-model-999") is None
    assert get_model_pricing("openai:gpt-6-pro") is None
    with pytest.raises(UnknownModelPricingError):
        get_model_pricing("openai:gpt-6-pro", strict=True)

    # Mock / free models resolve to $0
    mock_p = get_model_pricing("mock:heuristic", strict=True)
    assert mock_p is not None and mock_p.is_free


def test_usage_tracker_preflight_clamping_and_hard_cap() -> None:
    # Opus 4.6: $5/MTok in, $25/MTok out
    tracker = UsageTracker(model_name="anthropic:claude-opus-4-6", max_cost_usd=0.05)

    # With $0.05 budget and 2,000 input tokens ($0.01), $0.04 remains -> 1,600 output tokens max
    clamped = tracker.check_before_call(estimated_input_tokens=2_000, requested_max_tokens=4096)
    assert clamped == 1600

    # Spend $0.035 (1,000 in = $0.005, 1,200 out = $0.030) -> still within $0.05 cap
    call1 = tracker.add(input_tokens=1_000, output_tokens=1_200)
    assert call1 == pytest.approx(0.035, abs=1e-9)
    assert tracker.cost_usd == pytest.approx(0.035, abs=1e-9)

    # Remaining $0.015 cannot cover 4,000 input tokens ($0.020) -> preflight blocks call!
    with pytest.raises(CostBudgetExceeded) as exc_info:
        tracker.check_before_call(estimated_input_tokens=4_000, requested_max_tokens=4096)
    assert exc_info.value.scope == "episode"
    assert tracker.api_calls == 1  # blocked before making a second call

    # If a call overshoots post-hoc, realized spend is STILL recorded before raising
    with pytest.raises(CostBudgetExceeded):
        tracker.add(input_tokens=2_000, output_tokens=1_000)  # +$0.035 -> $0.070 > $0.05
    assert tracker.cost_usd == pytest.approx(0.070, abs=1e-9)
    assert tracker.api_calls == 2


def test_unknown_model_with_cap_fails_closed_unless_override_provided() -> None:
    unknown = create_adapter("openai:future-unlisted-model", max_cost_usd=1.0)
    with pytest.raises(UnknownModelPricingError):
        unknown.next_action("task", [TurnObservation(turn_index=0, role="system", text="hi")])

    custom = ModelPricing(input_per_mtok=1.0, output_per_mtok=4.0, provider="openai")
    tracker = UsageTracker(
        model_name="openai:future-unlisted-model",
        max_cost_usd=1.0,
        pricing=custom,
    )
    assert tracker.add(input_tokens=10_000, output_tokens=5_000) == pytest.approx(0.03, abs=1e-9)


def test_episode_runner_enforces_max_cost_usd_and_logs_audit_stop(tmp_path: Path) -> None:
    scene = _tiny_scene(n=8, seed=1)
    run_dir = tmp_path / "capped_run"
    cfg = SandboxConfig(max_renders=2, render_height=24, render_width=24)
    logger = RunAuditLogger(
        run_dir,
        experiment="test_cost_cap",
        scene_name="synthetic",
        model_name="anthropic:claude-opus-4-6",
        seed=1,
        sandbox_config=cfg,
        initial_scene=scene,
    )
    sb = SplatSandbox(scene, config=cfg, render_dir=logger.renders_dir)

    # Opus 4.6 ($5 in / $25 out): each call = 2,000 in ($0.01) + 1,000 out ($0.025) = $0.035
    adapter = _MeteredFakeAdapter(
        "anthropic:claude-opus-4-6",
        actions=[
            AgentAction(
                action="exec",
                code="splats['opacities'] = np.clip(splats['opacities'] * 0.9, 0.0, 1.0)",
            ),
            AgentAction(action="exec", code="print('turn 2')"),
            AgentAction(action="finish", answer="done"),
        ],
        in_per_call=2_000,
        out_per_call=1_000,
    )

    # Cap at $0.045: turn 1 spends $0.035 (leaves $0.010), which cannot cover turn 2's
    # 2,000 input tokens ($0.010) + 64 min output tokens ($0.0016), so turn 2 is blocked preflight!
    res = run_agent_episode(
        adapter=adapter,
        sandbox=sb,
        task_prompt="Edit scene.",
        logger=logger,
        max_cost_usd=0.045,
    )
    assert res.stopped_reason == "cost_budget_exceeded"
    assert res.stopped_budget_scope == "episode"
    assert res.exec_steps_used == 1
    assert res.cost_usd == pytest.approx(0.035, abs=1e-6)
    assert adapter.usage.api_calls == 1

    # Audit bundle records the explicit cost_budget_stop event
    stop_events = list((run_dir / "steps").glob("*_budget_stop.json"))
    assert len(stop_events) == 1
    stop_data = json.loads(stop_events[0].read_text(encoding="utf-8"))
    assert stop_data["event_type"] == "cost_budget_stop"
    assert stop_data["max_cost_usd"] == pytest.approx(0.045, abs=1e-6)


def test_zero_dollar_cap_allows_mock_but_blocks_paid_models() -> None:
    scene = _tiny_scene(n=8, seed=2)
    sb_mock = SplatSandbox(scene, config=SandboxConfig(max_renders=1, render_height=16, render_width=16))
    ep_mock = run_agent_episode(
        adapter=HeuristicRepairAgent(),
        sandbox=sb_mock,
        task_prompt="Repair.",
        max_cost_usd=0.0,
    )
    assert ep_mock.stopped_reason == "finished"
    assert ep_mock.cost_usd == 0.0

    sb_paid = SplatSandbox(scene, config=SandboxConfig(max_renders=0))
    paid = _MeteredFakeAdapter("openai:gpt-5.2", actions=[AgentAction(action="finish", answer="x")])
    ep_paid = run_agent_episode(
        adapter=paid,
        sandbox=sb_paid,
        task_prompt="Repair.",
        max_cost_usd=0.0,
    )
    assert ep_paid.stopped_reason == "cost_budget_exceeded"
    assert paid.usage.api_calls == 0


def test_benchmark_sweep_hard_kill_switch_skips_remaining_tasks() -> None:
    scene = _tiny_scene(n=8, seed=3)
    # Sonnet 4.6 ($3 in / $15 out): 2,000 in ($0.006) + 2,000 out ($0.030) = $0.036 per call.
    # Each episode takes 2 calls ($0.072). Sweep cap = $0.114 -> ep1 completes ($0.072),
    # ep2 runs 1 call ($0.108, leaving $0.006 which cannot cover 2,000 in + 64 min out),
    # so ep2 halts on preflight before call 2 and ep3 is skipped completely!
    call_counter = {"ep3_called": False}

    def make_task(task_id: str) -> SweepEpisodeTask:
        def _adapter_factory(budget: CostBudget | None) -> _MeteredFakeAdapter:
            if task_id == "ep3":
                call_counter["ep3_called"] = True
            return _MeteredFakeAdapter(
                "anthropic:claude-sonnet-4-6",
                actions=[
                    AgentAction(action="exec", code="print('ok')"),
                    AgentAction(action="finish", answer=f"finished {task_id}"),
                ],
                in_per_call=2_000,
                out_per_call=2_000,
                cost_budget=budget,
            )

        return SweepEpisodeTask(
            task_id=task_id,
            adapter_factory=_adapter_factory,
            sandbox_factory=lambda: SplatSandbox(scene, config=SandboxConfig(max_renders=0)),
            task_prompt="Test task.",
        )

    sweep = run_benchmark_sweep(
        [make_task("ep1"), make_task("ep2"), make_task("ep3")],
        max_cost_usd=0.114,
    )
    assert sweep.stopped_reason == "cost_budget_exceeded"
    assert sweep.total_cost_usd <= 0.114
    assert sweep.total_cost_usd == pytest.approx(0.108, abs=1e-6)
    assert len(sweep.outcomes) == 2
    assert sweep.outcomes[0].episode.stopped_reason == "finished"
    assert sweep.outcomes[1].episode.stopped_reason == "cost_budget_exceeded"
    assert sweep.skipped_task_ids == ("ep3",)
    assert not call_counter["ep3_called"]


def test_sweep_per_episode_cap_does_not_abort_remaining_tasks() -> None:
    scene = _tiny_scene(n=8, seed=4)

    def make_task(task_id: str) -> SweepEpisodeTask:
        return SweepEpisodeTask(
            task_id=task_id,
            adapter_factory=lambda b: _MeteredFakeAdapter(
                "anthropic:claude-sonnet-4-6",
                actions=[
                    AgentAction(action="exec", code="print('step 1')"),
                    AgentAction(action="exec", code="print('step 2')"),
                    AgentAction(action="finish", answer="done"),
                ],
                in_per_call=2_000,
                out_per_call=2_000,  # $0.036 per call
                cost_budget=b,
            ),
            sandbox_factory=lambda: SplatSandbox(scene, config=SandboxConfig(max_renders=0)),
            task_prompt="Test task.",
        )

    # Episode cap $0.042 stops each episode after 1 call ($0.036, leaving $0.006 < min call),
    # while sweep cap $0.20 allows both episodes to run.
    sweep = run_benchmark_sweep(
        [make_task("ep1"), make_task("ep2")],
        max_cost_usd=0.20,
        max_episode_cost_usd=0.042,
    )
    assert sweep.stopped_reason == "completed"
    assert sweep.skipped_task_ids == ()
    assert len(sweep.outcomes) == 2
    assert all(o.episode.stopped_reason == "cost_budget_exceeded" for o in sweep.outcomes)
    assert sweep.total_cost_usd == pytest.approx(0.072, abs=1e-6)


def test_episode_cost_estimator_and_image_token_scaling() -> None:
    assert estimate_image_tokens("gemini", width=64, height=64) == 258
    assert estimate_image_tokens("anthropic", width=64, height=64) == 64
    assert estimate_image_tokens("openai", width=64, height=64, pricing=get_model_pricing("openai:gpt-5.2")) == 70

    est_0 = estimate_episode_cost("anthropic:claude-sonnet-4-6", turns=10, renders=0)
    est_10 = estimate_episode_cost("anthropic:claude-sonnet-4-6", turns=10, renders=5)
    assert est_0.total_image_tokens == 0
    assert est_10.total_image_tokens > 0
    assert est_10.uncached_cost_usd > est_0.uncached_cost_usd
    assert est_10.cached_cost_usd < est_10.uncached_cost_usd


def test_dynamic_max_tokens_clamping_keeps_real_spend_within_cap() -> None:
    scene = _tiny_scene(n=8, seed=5)
    # Opus 4.6 ($5 in / $25 out): turn 1 spends $0.035; turn 2 gets clamped to 200 out tokens
    # ($0.010 in + $0.005 out = $0.015 -> exact $0.050 total), turn 3 is blocked preflight.
    adapter = _MeteredFakeAdapter(
        "anthropic:claude-opus-4-6",
        actions=[
            AgentAction(action="exec", code="print('turn 1')"),
            AgentAction(action="exec", code="print('turn 2')"),
            AgentAction(action="finish", answer="turn 3"),
        ],
        in_per_call=2_000,
        out_per_call=1_000,
    )
    sb = SplatSandbox(scene, config=SandboxConfig(max_renders=0))
    res = run_agent_episode(
        adapter=adapter,
        sandbox=sb,
        task_prompt="Test clamping.",
        max_cost_usd=0.05,
    )
    assert res.stopped_reason == "cost_budget_exceeded"
    assert 0.049 <= res.cost_usd <= 0.05
    assert adapter.usage.api_calls == 2
    assert adapter.usage.output_tokens <= 1_200


def test_fireworks_pricing_and_sweep_error_isolation() -> None:
    kimi = get_model_pricing("fireworks:kimi-k3p1-pro", strict=True)
    assert kimi is not None and kimi.input_per_mtok == 2.0 and kimi.output_per_mtok == 10.0
    ds = get_model_pricing("fireworks:accounts/fireworks/models/deepseek-v4p1-flash", strict=True)
    assert ds is not None and ds.input_per_mtok == 0.30 and ds.output_per_mtok == 1.20

    scene = _tiny_scene(n=8, seed=6)

    class _FlakyAdapter:
        name = "openai:gpt-6.2-sol"

        def next_action(self, task_prompt: str, history: list[TurnObservation]) -> AgentAction:
            raise RuntimeError("Simulated 503 upstream timeout")

        def usage_summary(self) -> dict[str, Any]:
            return {"input_tokens": 0, "output_tokens": 0, "api_calls": 0, "cost_usd": 0.0}

    t1 = SweepEpisodeTask(
        task_id="flaky_ep",
        adapter_factory=lambda b: _FlakyAdapter(),
        sandbox_factory=lambda: SplatSandbox(scene, config=SandboxConfig(max_renders=0)),
        task_prompt="Test.",
    )
    t2 = SweepEpisodeTask(
        task_id="healthy_ep",
        adapter_factory=lambda b: HeuristicRepairAgent(),
        sandbox_factory=lambda: SplatSandbox(scene, config=SandboxConfig(max_renders=0)),
        task_prompt="Test.",
    )
    sweep = run_benchmark_sweep([t1, t2], max_cost_usd=1.0)
    assert sweep.stopped_reason == "completed"
    assert len(sweep.outcomes) == 2
    assert sweep.outcomes[0].episode.stopped_reason == "api_error"
    assert sweep.outcomes[0].episode.error is not None and "503" in sweep.outcomes[0].episode.error
    assert sweep.outcomes[1].episode.stopped_reason == "finished"


def test_runner_records_assistant_history_and_recovers_from_invalid_action(tmp_path: Path) -> None:
    scene = _tiny_scene(n=8, seed=7)
    seen_histories: list[list[TurnObservation]] = []

    class _SpyAdapter:
        name = "scripted-mock"

        def __init__(self) -> None:
            self._calls = 0

        def next_action(self, task_prompt: str, history: list[TurnObservation]) -> AgentAction:
            seen_histories.append(list(history))
            self._calls += 1
            if self._calls == 1:
                return AgentAction(action="invalid", answer="Malformed JSON")
            if self._calls == 2:
                return AgentAction(action="exec", code="scratch['seen'] = 1", reasoning="record")
            return AgentAction(action="finish", answer="recovered")

        def usage_summary(self) -> dict[str, Any]:
            return {"input_tokens": 0, "output_tokens": 0, "api_calls": self._calls, "cost_usd": 0.0}

    sb = SplatSandbox(
        scene,
        config=SandboxConfig(max_renders=1, render_height=32, render_width=32, render_display_scale=4),
        render_dir=tmp_path / "renders",
    )
    _, rec = sb.render(tag="scaled")
    assert rec.width == 32 and rec.height == 32
    from PIL import Image

    with Image.open(rec.image_path) as im:
        assert im.size == (128, 128)  # 4x nearest-neighbor upscale for crisp VLM inspection

    ep = run_agent_episode(adapter=_SpyAdapter(), sandbox=sb, task_prompt="Test recovery.")
    assert ep.stopped_reason == "finished"
    assert ep.final_answer == "recovered"
    assert ep.n_turns == 3
    # Turn 3 must see both prior assistant actions and tool feedback
    roles_t3 = [obs.role for obs in seen_histories[2]]
    assert roles_t3 == ["system", "assistant", "tool", "assistant", "tool"]
    assert "scratch['seen'] = 1" in seen_histories[2][3].text



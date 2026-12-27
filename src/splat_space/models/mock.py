"""Deterministic $0 model adapters for testing and end-to-end harness dry runs."""

from __future__ import annotations

from collections.abc import Sequence

from splat_space.models.base import AgentAction, TurnObservation


class ScriptedModel:
    """Replays a fixed sequence of AgentActions for deterministic testing."""

    def __init__(self, actions: Sequence[AgentAction], name: str = "scripted-mock") -> None:
        self._actions = list(actions)
        self._name = name
        self._cursor = 0

    @property
    def name(self) -> str:
        return self._name

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        if self._cursor >= len(self._actions):
            return AgentAction(action="finish", answer="Scripted sequence complete.")
        act = self._actions[self._cursor]
        self._cursor += 1
        return act

    def usage_summary(self) -> dict[str, int | float]:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
            "api_calls": self._cursor,
            "cost_usd": 0.0,
        }


class HeuristicRepairAgent:
    """$0 deterministic agent that exercises inspect -> render -> edit -> render -> finish."""

    def __init__(self, name: str = "heuristic-dryrun-agent") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        step = sum(1 for obs in history if obs.role != "assistant")
        renders_left = history[-1].renders_remaining if history else 0

        if step == 1:
            return AgentAction(
                action="exec",
                reasoning="Inspect splat count, scale distribution, aspect ratios, and opacities.",
                code=(
                    "scales = splats['scales']\n"
                    "aspect = np.maximum(scales[:, 0], scales[:, 1]) / np.minimum(scales[:, 0], scales[:, 1])\n"
                    "eff = np.sqrt(scales[:, 0] * scales[:, 1])\n"
                    "scratch['n_initial'] = int(len(eff))\n"
                    "print(f'n={len(eff)}, max_aspect={aspect.max():.2f}, med_scale={np.median(eff):.4f}, max_scale={eff.max():.4f}')\n"
                ),
            )

        if step == 2 and renders_left > 0:
            return AgentAction(
                action="render",
                tag="before_edit",
                reasoning="Spend one render to inspect the initial corrupted scene.",
            )

        if (step == 3 and renders_left >= 0) or (step == 2 and renders_left == 0):
            return AgentAction(
                action="exec",
                reasoning="Prune extreme aspect-ratio needle splats and oversized foreground floater outliers.",
                code=(
                    "scales = splats['scales']\n"
                    "aspect = np.maximum(scales[:, 0], scales[:, 1]) / np.minimum(scales[:, 0], scales[:, 1])\n"
                    "eff = np.sqrt(scales[:, 0] * scales[:, 1])\n"
                    "med = float(np.median(eff))\n"
                    "mad = float(np.median(np.abs(eff - med))) + 1e-6\n"
                    "robust_z = 0.6745 * (eff - med) / mad\n"
                    "keep = (aspect <= 6.0) & (robust_z <= 2.5)\n"
                    "for k in ('means', 'scales', 'rotations', 'opacities', 'colors'):\n"
                    "    splats[k] = splats[k][keep]\n"
                    "scratch['n_removed'] = int((~keep).sum())\n"
                    "print(f'Removed {(~keep).sum()} outlier splats; {keep.sum()} remain.')\n"
                ),
            )

        if step == 4 and renders_left > 0:
            return AgentAction(
                action="render",
                tag="after_edit",
                reasoning="Verify visual improvement after pruning outlier splats.",
            )

        return AgentAction(
            action="finish",
            reasoning="Completed outlier inspection and surgical pruning.",
            answer="Inspected splat parameter distributions and pruned high-aspect-ratio and oversized outlier splats.",
        )

    def usage_summary(self) -> dict[str, int | float]:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
            "api_calls": 0,
            "cost_usd": 0.0,
        }

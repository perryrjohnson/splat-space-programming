"""Core protocol and data types for pluggable LLM adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from splat_space.models.pricing import (
    CostBudget,
    CostBudgetExceeded,
    ModelPricing,
    get_model_pricing,
)

ActionKind = Literal["exec", "render", "finish", "invalid"]

MIN_TOOL_CALL_OUTPUT_TOKENS = 64
MIN_REASONING_OUTPUT_TOKENS = 1024


@dataclass
class UsageTracker:
    """Cumulative token, API call, and USD cost accounting with hard kill-switch."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    reasoning_tokens: int = 0
    api_calls: int = 0
    cost_usd: float = 0.0
    model_name: str | None = None
    max_cost_usd: float | None = None
    pricing: ModelPricing | None = None
    shared_budget: CostBudget | None = None

    def __post_init__(self) -> None:
        if self.max_cost_usd is not None and self.max_cost_usd < 0.0:
            raise ValueError(f"max_cost_usd must be >= 0.0, got {self.max_cost_usd}")
        if self.pricing is None and self.model_name:
            self.pricing = get_model_pricing(self.model_name, strict=False)

    @property
    def has_cost_cap(self) -> bool:
        return self.max_cost_usd is not None or self.shared_budget is not None

    def resolve_pricing(self, *, strict: bool = False) -> ModelPricing | None:
        """Resolve pricing for this tracker, failing closed when `strict=True`."""
        if self.pricing is not None:
            return self.pricing
        if self.model_name:
            resolved = get_model_pricing(self.model_name, strict=strict)
            self.pricing = resolved
            return resolved
        if strict:
            return get_model_pricing("", strict=True)
        return None

    def configure_budget(
        self,
        *,
        max_cost_usd: float | None = None,
        shared_budget: CostBudget | None = None,
        pricing: ModelPricing | None = None,
    ) -> None:
        """Attach or tighten per-run and/or sweep-level hard USD cost caps."""
        if pricing is not None:
            self.pricing = pricing
        if max_cost_usd is not None:
            if max_cost_usd < 0.0:
                raise ValueError(f"max_cost_usd must be >= 0.0, got {max_cost_usd}")
            if self.max_cost_usd is None or max_cost_usd < self.max_cost_usd:
                self.max_cost_usd = float(max_cost_usd)
        if shared_budget is not None:
            self.shared_budget = shared_budget

    def remaining_budget_usd(self) -> float | None:
        """Return tightest remaining USD across episode and sweep caps, or None if uncapped."""
        caps: list[float] = []
        if self.max_cost_usd is not None:
            caps.append(max(0.0, self.max_cost_usd - self.cost_usd))
        if self.shared_budget is not None:
            caps.append(self.shared_budget.remaining_usd)
        return min(caps) if caps else None

    def check_before_call(
        self,
        *,
        estimated_input_tokens: int = 0,
        requested_max_tokens: int = 8192,
        min_output_tokens: int | None = None,
    ) -> int:
        """Enforce hard USD caps before an API call and return clamped max_tokens.

        Raises `UnknownModelPricingError` if a cap is set for an unpriced model.
        Raises `CostBudgetExceeded` if already at cap or if remaining budget cannot
        afford the estimated prompt input plus a usable output floor.
        """
        if not self.has_cost_cap:
            return int(requested_max_tokens)

        pricing = self.resolve_pricing(strict=True)
        assert pricing is not None
        if pricing.is_free:
            return int(requested_max_tokens)

        min_out = (
            int(min_output_tokens)
            if min_output_tokens is not None
            else (
                MIN_REASONING_OUTPUT_TOKENS
                if pricing.is_reasoning
                else MIN_TOOL_CALL_OUTPUT_TOKENS
            )
        )

        est_in_cost = pricing.compute_cost(input_tokens=estimated_input_tokens, output_tokens=0)
        min_out_cost = pricing.compute_cost(input_tokens=0, output_tokens=min_out)
        min_call_cost = est_in_cost + min_out_cost

        if self.max_cost_usd is not None:
            projected = self.cost_usd + min_call_cost
            if self.cost_usd >= self.max_cost_usd or projected > self.max_cost_usd + 1e-12:
                raise CostBudgetExceeded(
                    f"Episode cost budget exceeded before API call: "
                    f"spent=${self.cost_usd:.4f}, projected_min=${projected:.4f}, "
                    f"cap=${self.max_cost_usd:.4f}.",
                    spent_usd=self.cost_usd,
                    max_cost_usd=self.max_cost_usd,
                    projected_usd=projected,
                    scope="episode",
                )

        if self.shared_budget is not None:
            self.shared_budget.check_before_call(
                projected_cost_usd=min_call_cost,
                is_free_model=False,
            )

        # Dynamically clamp output tokens so even a worst-case completion stays inside cap
        remaining = self.remaining_budget_usd()
        if remaining is not None and pricing.output_per_mtok > 0.0:
            budget_for_output = max(0.0, remaining - est_in_cost)
            affordable_out = int((budget_for_output * 1_000_000.0) / pricing.output_per_mtok)
            if affordable_out < min_out:
                ep_rem = (
                    max(0.0, self.max_cost_usd - self.cost_usd)
                    if self.max_cost_usd is not None
                    else float("inf")
                )
                sweep_rem = (
                    self.shared_budget.remaining_usd
                    if self.shared_budget is not None
                    else float("inf")
                )
                if sweep_rem <= ep_rem and self.shared_budget is not None:
                    scope = "sweep"
                    spent = self.shared_budget.spent_usd
                    cap = self.shared_budget.max_cost_usd
                else:
                    scope = "episode"
                    spent = self.cost_usd
                    cap = self.max_cost_usd if self.max_cost_usd is not None else 0.0
                raise CostBudgetExceeded(
                    f"Insufficient remaining {scope} budget (${remaining:.4f}) for prompt + "
                    f"minimum usable output ({min_out} tokens).",
                    spent_usd=spent,
                    max_cost_usd=cap,
                    projected_usd=spent + min_call_cost,
                    scope=scope,
                )
            return max(min_out, min(int(requested_max_tokens), affordable_out))

        return int(requested_max_tokens)

    def add(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
        reasoning_tokens: int = 0,
        calls: int = 1,
        cost_usd: float | None = None,
        raise_on_exceeded: bool = True,
    ) -> float:
        """Record realized token usage and USD spend.

        When `raise_on_exceeded=True` (default), raises `CostBudgetExceeded` if the
        realized spend pushed past a hard cap. Provider adapters pass
        `raise_on_exceeded=False` so a paid-for final action is still executed and
        logged before the runner stops prior to the next turn.
        """
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        cached_tok = min(in_tok, max(0, int(cached_input_tokens)))
        write_tok = min(in_tok - cached_tok, max(0, int(cache_write_input_tokens)))
        reason_tok = max(0, int(reasoning_tokens))

        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cached_input_tokens += cached_tok
        self.cache_write_input_tokens += write_tok
        self.reasoning_tokens += reason_tok
        self.api_calls += int(calls)

        if cost_usd is not None:
            call_cost = max(0.0, float(cost_usd))
        else:
            pricing = self.resolve_pricing(strict=self.has_cost_cap)
            call_cost = (
                pricing.compute_cost(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=cached_tok,
                    cache_write_input_tokens=write_tok,
                )
                if pricing is not None
                else 0.0
            )

        self.cost_usd += call_cost

        # Record into shared sweep budget first so sweep accounting is never dropped
        if self.shared_budget is not None:
            self.shared_budget.record_spend(
                call_cost,
                calls=calls,
                raise_on_exceeded=raise_on_exceeded,
            )

        if (
            raise_on_exceeded
            and self.max_cost_usd is not None
            and call_cost > 0.0
            and self.cost_usd > self.max_cost_usd + 1e-12
        ):
            raise CostBudgetExceeded(
                f"Episode cost budget exceeded: spent=${self.cost_usd:.4f} > "
                f"cap=${self.max_cost_usd:.4f}.",
                spent_usd=self.cost_usd,
                max_cost_usd=self.max_cost_usd,
                scope="episode",
            )
        return call_cost

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_input_tokens": self.cache_write_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "api_calls": self.api_calls,
            "cost_usd": round(self.cost_usd, 6),
        }
        if self.model_name is not None:
            out["model_name"] = self.model_name
        if self.max_cost_usd is not None:
            out["max_cost_usd"] = round(self.max_cost_usd, 6)
        if self.shared_budget is not None:
            out["sweep_cost_usd"] = round(self.shared_budget.spent_usd, 6)
            out["sweep_max_cost_usd"] = round(self.shared_budget.max_cost_usd, 6)
        return out


@dataclass(frozen=True)
class AgentAction:
    """Single structured tool call or final answer emitted by a model adapter."""

    action: ActionKind
    code: str | None = None
    tag: str | None = None
    camera: str | None = None
    answer: str | None = None
    reasoning: str | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    assistant_text: str | None = None


@dataclass(frozen=True)
class TurnObservation:
    """Structured message or tool feedback in the multi-turn agent history."""

    turn_index: int
    role: Literal["system", "assistant", "tool"]
    text: str
    image_path: str | None = None
    renders_remaining: int = 0
    steps_remaining: int = 0
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    assistant_text: str | None = None


class ModelAdapter(Protocol):
    """Protocol implemented by all live and mock model adapters."""

    @property
    def name(self) -> str: ...

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction: ...

    def usage_summary(self) -> dict[str, Any]: ...

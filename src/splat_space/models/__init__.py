"""Pluggable LLM adapter interface, $0 deterministic agents, pricing, and provider registry."""

from splat_space.models.base import AgentAction, ModelAdapter, TurnObservation, UsageTracker
from splat_space.models.mock import HeuristicRepairAgent, ScriptedModel
from splat_space.models.pricing import (
    PRICING_TABLE,
    ZERO_PRICING,
    CostBudget,
    CostBudgetExceeded,
    EpisodeCostEstimate,
    ModelPricing,
    UnknownModelPricingError,
    estimate_episode_cost,
    estimate_image_tokens,
    get_model_pricing,
)
from splat_space.models.providers import (
    AnthropicAdapter,
    FireworksAdapter,
    GeminiAdapter,
    OpenAIAdapter,
    create_adapter,
    load_dotenv_if_present,
)

__all__ = [
    "PRICING_TABLE",
    "ZERO_PRICING",
    "AgentAction",
    "AnthropicAdapter",
    "CostBudget",
    "CostBudgetExceeded",
    "EpisodeCostEstimate",
    "FireworksAdapter",
    "GeminiAdapter",
    "HeuristicRepairAgent",
    "ModelAdapter",
    "ModelPricing",
    "OpenAIAdapter",
    "ScriptedModel",
    "TurnObservation",
    "UnknownModelPricingError",
    "UsageTracker",
    "create_adapter",
    "estimate_episode_cost",
    "estimate_image_tokens",
    "get_model_pricing",
    "load_dotenv_if_present",
]

"""Model pricing table, token-to-USD calculation, sweep cost budgets, and cost estimators.

Prices are standard pay-as-you-go API rates in USD per 1,000,000 tokens (MTok).
Image inputs are billed by all three providers as input tokens based on resolution;
for the 64x64 2DGS renders in `gs2d_v1`, image token overhead per rendered view is
small (~10-258 tokens/image depending on provider), but because multi-turn histories
re-send prior renders on every subsequent turn, total image tokens scale with
`renders * remaining_turns`.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

ModelTier = Literal["small", "mid", "flagship", "mock"]


class CostBudgetExceeded(RuntimeError):
    """Raised when an episode or sweep reaches or would exceed its hard USD cap."""

    def __init__(
        self,
        message: str,
        *,
        spent_usd: float,
        max_cost_usd: float,
        projected_usd: float | None = None,
        scope: str = "episode",
    ) -> None:
        super().__init__(message)
        self.spent_usd = float(spent_usd)
        self.max_cost_usd = float(max_cost_usd)
        self.projected_usd = float(projected_usd) if projected_usd is not None else None
        self.scope = scope


class UnknownModelPricingError(KeyError):
    """Raised when a hard cost cap is active for a model absent from PRICING_TABLE."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for one model."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    cache_write_multiplier: float = 1.25
    provider: str = ""
    tier: ModelTier = "mid"
    image_tokens_64px: int = 258
    is_reasoning: bool = False
    notes: str = ""

    @property
    def is_free(self) -> bool:
        return self.input_per_mtok == 0.0 and self.output_per_mtok == 0.0

    def effective_cached_input_per_mtok(self) -> float:
        if self.cached_input_per_mtok is not None:
            return self.cached_input_per_mtok
        return self.input_per_mtok

    def compute_cost(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
    ) -> float:
        """Compute USD cost for a single call or cumulative usage.

        `input_tokens` is total prompt tokens (including `cached_input_tokens` and
        `cache_write_input_tokens`).
        `output_tokens` is total billable completion tokens (including reasoning/thinking).
        """
        total_in = max(0, int(input_tokens))
        cached_in = min(total_in, max(0, int(cached_input_tokens)))
        remaining_in = total_in - cached_in
        write_in = min(remaining_in, max(0, int(cache_write_input_tokens)))
        uncached_in = remaining_in - write_in
        out = max(0, int(output_tokens))

        in_cost = (uncached_in * self.input_per_mtok) / 1_000_000.0
        cached_cost = (cached_in * self.effective_cached_input_per_mtok()) / 1_000_000.0
        write_cost = (write_in * self.input_per_mtok * self.cache_write_multiplier) / 1_000_000.0
        out_cost = (out * self.output_per_mtok) / 1_000_000.0
        return in_cost + cached_cost + write_cost + out_cost

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ZERO_PRICING = ModelPricing(
    input_per_mtok=0.0,
    output_per_mtok=0.0,
    cached_input_per_mtok=0.0,
    provider="mock",
    tier="mock",
    image_tokens_64px=0,
    notes="Deterministic local mock / heuristic adapter ($0).",
)

# Canonical USD per 1M tokens (standard pay-as-you-go, <200K context).
# Keys use `provider:model_id`. Lookup also supports bare model IDs and dated snapshot suffixes.
PRICING_AS_OF = "2026-12-27"
PRICING_TABLE: dict[str, ModelPricing] = {
    # --- OpenAI (GPT-6 frontier generation) ---
    "openai:gpt-6-luna": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        cached_input_per_mtok=0.01,
        provider="openai",
        tier="small",
        image_tokens_64px=70,
        notes="OpenAI GPT-6 small/fast tier (Responses API).",
    ),
    "openai:gpt-6.1-terra": ModelPricing(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        cached_input_per_mtok=0.05,
        provider="openai",
        tier="small",
        image_tokens_64px=70,
        notes="OpenAI GPT-6.1 efficient tier.",
    ),
    "openai:gpt-6": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.10,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
        notes="OpenAI GPT-6 base mid/workhorse tier.",
    ),
    "openai:gpt-6.1-sol": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.10,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
        is_reasoning=True,
        notes="OpenAI GPT-6.1 Sol mid/workhorse tier; Responses API.",
    ),
    "openai:gpt-6.2-sol": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.10,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
        is_reasoning=True,
        notes="OpenAI GPT-6.2 Sol mid/workhorse tier; Responses API.",
    ),
    "openai:gpt-6.2-astra": ModelPricing(
        input_per_mtok=8.00,
        output_per_mtok=40.00,
        cached_input_per_mtok=0.40,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
        is_reasoning=True,
        notes="OpenAI GPT-6.2 Astra flagship (<=272K context); Responses API.",
    ),
    "openai:gpt-6.3-astra": ModelPricing(
        input_per_mtok=8.00,
        output_per_mtok=40.00,
        cached_input_per_mtok=0.40,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
        is_reasoning=True,
        notes="OpenAI GPT-6.3 Astra frontier flagship (<=272K context); Responses API.",
    ),
    # --- OpenAI (GPT-5 / GPT-4 prior-gen baselines) ---
    "openai:gpt-5-nano": ModelPricing(
        input_per_mtok=0.05,
        output_per_mtok=0.40,
        cached_input_per_mtok=0.005,
        provider="openai",
        tier="small",
        image_tokens_64px=70,
        notes="OpenAI small tier (patch vision).",
    ),
    "openai:gpt-5-mini": ModelPricing(
        input_per_mtok=0.25,
        output_per_mtok=2.00,
        cached_input_per_mtok=0.025,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
        notes="OpenAI mid tier (patch vision).",
    ),
    "openai:gpt-5": ModelPricing(
        input_per_mtok=1.25,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.125,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
        notes="OpenAI GPT-5 base flagship.",
    ),
    "openai:gpt-5.1": ModelPricing(
        input_per_mtok=1.25,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.125,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
        notes="OpenAI GPT-5.1 flagship.",
    ),
    "openai:gpt-5.2": ModelPricing(
        input_per_mtok=1.75,
        output_per_mtok=14.00,
        cached_input_per_mtok=0.175,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
        notes="OpenAI default flagship adapter model.",
    ),
    "openai:gpt-5.4-nano": ModelPricing(
        input_per_mtok=0.20,
        output_per_mtok=1.25,
        cached_input_per_mtok=0.02,
        provider="openai",
        tier="small",
        image_tokens_64px=70,
    ),
    "openai:gpt-5.4-mini": ModelPricing(
        input_per_mtok=0.75,
        output_per_mtok=4.50,
        cached_input_per_mtok=0.08,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
    ),
    "openai:gpt-5.4": ModelPricing(
        input_per_mtok=2.50,
        output_per_mtok=15.00,
        cached_input_per_mtok=0.25,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
    ),
    "openai:gpt-4o-mini": ModelPricing(
        input_per_mtok=0.15,
        output_per_mtok=0.60,
        cached_input_per_mtok=0.075,
        provider="openai",
        tier="small",
        image_tokens_64px=255,
        notes="Tile-based vision (85 base + 170 single tile).",
    ),
    "openai:gpt-4o": ModelPricing(
        input_per_mtok=2.50,
        output_per_mtok=10.00,
        cached_input_per_mtok=1.25,
        provider="openai",
        tier="flagship",
        image_tokens_64px=255,
        notes="Tile-based vision (85 base + 170 single tile).",
    ),
    "openai:gpt-4.1-nano": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.40,
        cached_input_per_mtok=0.025,
        provider="openai",
        tier="small",
        image_tokens_64px=70,
    ),
    "openai:gpt-4.1-mini": ModelPricing(
        input_per_mtok=0.40,
        output_per_mtok=1.60,
        cached_input_per_mtok=0.10,
        provider="openai",
        tier="mid",
        image_tokens_64px=70,
    ),
    "openai:gpt-4.1": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=8.00,
        cached_input_per_mtok=0.50,
        provider="openai",
        tier="flagship",
        image_tokens_64px=70,
    ),
    # --- Anthropic (Claude 5.5 frontier generation) ---
    "anthropic:claude-haiku-5-5": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        cached_input_per_mtok=0.01,
        provider="anthropic",
        tier="small",
        image_tokens_64px=64,
        notes="Anthropic Claude 5.5 small tier (<=100K context).",
    ),
    "anthropic:claude-sonnet-5-5": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.10,
        provider="anthropic",
        tier="mid",
        image_tokens_64px=64,
        notes="Anthropic Claude 5.5 mid tier.",
    ),
    "anthropic:claude-opus-5-5": ModelPricing(
        input_per_mtok=4.00,
        output_per_mtok=20.00,
        cached_input_per_mtok=0.20,
        provider="anthropic",
        tier="flagship",
        image_tokens_64px=64,
        notes="Anthropic Claude 5.5 flagship tier.",
    ),
    # --- Anthropic (Claude 4.x prior-gen baselines) ---
    "anthropic:claude-haiku-4-5": ModelPricing(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        cached_input_per_mtok=0.10,
        provider="anthropic",
        tier="small",
        image_tokens_64px=64,
        notes="Anthropic prior-gen small tier (~w*h/750 with small-image floor).",
    ),
    "anthropic:claude-sonnet-4-6": ModelPricing(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        cached_input_per_mtok=0.30,
        provider="anthropic",
        tier="mid",
        image_tokens_64px=64,
        notes="Anthropic prior-gen mid tier.",
    ),
    "anthropic:claude-opus-4-6": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        cached_input_per_mtok=0.50,
        provider="anthropic",
        tier="flagship",
        image_tokens_64px=64,
        notes="Anthropic prior-gen flagship tier.",
    ),
    # --- Google Gemini (Gemini 4 frontier generation) ---
    "gemini:gemini-4-hydrogen": ModelPricing(
        input_per_mtok=1.50,
        output_per_mtok=7.50,
        cached_input_per_mtok=0.15,
        provider="gemini",
        tier="small",
        image_tokens_64px=258,
        is_reasoning=True,
        notes="Gemini 4 fast/agentic tier (output includes thinking tokens).",
    ),
    "gemini:gemini-4-neon": ModelPricing(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        cached_input_per_mtok=0.30,
        provider="gemini",
        tier="mid",
        image_tokens_64px=258,
        is_reasoning=True,
        notes="Gemini 4 near-frontier balanced tier (default high thinking).",
    ),
    "gemini:gemini-4-carbon": ModelPricing(
        input_per_mtok=4.00,
        output_per_mtok=20.00,
        cached_input_per_mtok=0.40,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
        is_reasoning=True,
        notes="Gemini 4 heavy-duty flagship reasoning tier (default medium thinking).",
    ),
    "gemini:gemini-4-argon": ModelPricing(
        input_per_mtok=4.00,
        output_per_mtok=20.00,
        cached_input_per_mtok=0.40,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
        is_reasoning=True,
        notes="Routes to Gemini 4 Carbon at Carbon rates.",
    ),
    "gemini:gemini-3.8-flash": ModelPricing(
        input_per_mtok=1.50,
        output_per_mtok=7.50,
        cached_input_per_mtok=0.15,
        provider="gemini",
        tier="small",
        image_tokens_64px=258,
        notes="Standard post-introductory rate (effective Jan 2027; Dec 2026 intro was $0.75/$3.75).",
    ),
    # --- Google Gemini (Gemini 2.5 / 3 prior-gen baselines) ---
    "gemini:gemini-2.5-flash-lite": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.40,
        cached_input_per_mtok=0.01,
        provider="gemini",
        tier="small",
        image_tokens_64px=258,
        notes="Gemini small tier (<=384px image = 258 tokens).",
    ),
    "gemini:gemini-3.1-flash-lite": ModelPricing(
        input_per_mtok=0.25,
        output_per_mtok=1.50,
        cached_input_per_mtok=0.025,
        provider="gemini",
        tier="small",
        image_tokens_64px=258,
    ),
    "gemini:gemini-2.5-flash": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=2.50,
        cached_input_per_mtok=0.03,
        provider="gemini",
        tier="mid",
        image_tokens_64px=258,
        notes="Output rate includes thinking tokens.",
    ),
    "gemini:gemini-3-flash": ModelPricing(
        input_per_mtok=0.50,
        output_per_mtok=3.00,
        cached_input_per_mtok=0.05,
        provider="gemini",
        tier="mid",
        image_tokens_64px=258,
        notes="Output rate includes thinking tokens.",
    ),
    "gemini:gemini-3-flash-preview": ModelPricing(
        input_per_mtok=0.50,
        output_per_mtok=3.00,
        cached_input_per_mtok=0.05,
        provider="gemini",
        tier="mid",
        image_tokens_64px=258,
    ),
    "gemini:gemini-2.5-pro": ModelPricing(
        input_per_mtok=1.25,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.125,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
        notes="<=200K context; output includes thinking tokens.",
    ),
    "gemini:gemini-3-pro": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=12.00,
        cached_input_per_mtok=0.20,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
        notes="Gemini default flagship adapter model; <=200K context.",
    ),
    "gemini:gemini-3-pro-preview": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=12.00,
        cached_input_per_mtok=0.20,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
    ),
    "gemini:gemini-3.1-pro-preview": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=12.00,
        cached_input_per_mtok=0.20,
        provider="gemini",
        tier="flagship",
        image_tokens_64px=258,
    ),
    # --- Fireworks.ai Serverless Open-Weights Models ---
    "fireworks:accounts/fireworks/models/glm-5p3-flash": ModelPricing(
        input_per_mtok=0.15,
        output_per_mtok=0.50,
        cached_input_per_mtok=0.03,
        provider="fireworks",
        tier="small",
        image_tokens_64px=256,
        notes="Fireworks serverless open-weights multimodal budget tier.",
    ),
    "fireworks:accounts/fireworks/models/deepseek-v4p1-flash": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=1.20,
        cached_input_per_mtok=0.006,
        provider="fireworks",
        tier="small",
        image_tokens_64px=256,
        notes="Fireworks serverless open-weights vision + 1M context.",
    ),
    "fireworks:accounts/fireworks/models/deepseek-v4p1-flash-1017": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=1.20,
        cached_input_per_mtok=0.006,
        provider="fireworks",
        tier="small",
        image_tokens_64px=256,
    ),
    "fireworks:accounts/fireworks/models/deepseek-v4-pro-0813": ModelPricing(
        input_per_mtok=1.74,
        output_per_mtok=3.48,
        cached_input_per_mtok=0.145,
        provider="fireworks",
        tier="mid",
        image_tokens_64px=256,
        notes="Fireworks serverless DeepSeek V4 Pro.",
    ),
    "fireworks:accounts/fireworks/models/glm-5p3": ModelPricing(
        input_per_mtok=1.40,
        output_per_mtok=4.40,
        cached_input_per_mtok=0.26,
        provider="fireworks",
        tier="mid",
        image_tokens_64px=256,
        notes="Fireworks serverless open-weights GLM-5.3.",
    ),
    "fireworks:accounts/fireworks/models/qwen3p8-max": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=6.00,
        cached_input_per_mtok=0.25,
        provider="fireworks",
        tier="mid",
        image_tokens_64px=256,
        notes="Fireworks serverless Qwen 3.8 Max.",
    ),
    "fireworks:accounts/fireworks/models/kimi-k3p1-pro": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cached_input_per_mtok=0.20,
        provider="fireworks",
        tier="flagship",
        image_tokens_64px=256,
        notes="Fireworks serverless open-weights multimodal flagship (1M context).",
    ),
    "fireworks:accounts/fireworks/models/kimi-k3": ModelPricing(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        cached_input_per_mtok=0.30,
        provider="fireworks",
        tier="flagship",
        image_tokens_64px=256,
        notes="Fireworks serverless Kimi K3 flagship.",
    ),
    "fireworks:accounts/fireworks/models/llama-v3p3-70b-instruct": ModelPricing(
        input_per_mtok=0.90,
        output_per_mtok=0.90,
        cached_input_per_mtok=0.90,
        provider="fireworks",
        tier="small",
        image_tokens_64px=256,
        notes="Fireworks serverless Llama 3.3 70B text baseline.",
    ),
    # --- Local / Mock ---
    "mock:heuristic": ZERO_PRICING,
    "heuristic-dryrun-agent": ZERO_PRICING,
    "scripted-mock": ZERO_PRICING,
}


def get_model_pricing(
    model_name: str,
    *,
    strict: bool = False,
) -> ModelPricing | None:
    """Resolve `ModelPricing` for a `provider:model_id` or bare `model_id` string.

    Supports exact lookup, bare model-id lookup, and longest-prefix matching for dated
    snapshots (e.g. `anthropic:claude-sonnet-4-6-20260217` -> `anthropic:claude-sonnet-4-6`).
    """
    key = model_name.strip().lower()
    if not key:
        if strict:
            raise UnknownModelPricingError("Empty model name has no pricing entry.")
        return None

    if key in PRICING_TABLE:
        return PRICING_TABLE[key]

    # Allow Fireworks shorthand like `fireworks:kimi-k3p1-pro` -> full serverless path
    if key.startswith("fireworks:") and not key.startswith("fireworks:accounts/"):
        short_id = key.split(":", 1)[1]
        expanded = f"fireworks:accounts/fireworks/models/{short_id}"
        if expanded in PRICING_TABLE:
            return PRICING_TABLE[expanded]
        key = expanded

    if key.startswith(("mock:", "mock", "scripted", "heuristic")):
        return ZERO_PRICING

    # Exact match on bare model_id (when caller omits `provider:` prefix)
    if ":" not in key:
        for table_key, pricing in PRICING_TABLE.items():
            if ":" in table_key and table_key.split(":", 1)[1] == key:
                return pricing

    # Strictly allow only date/snapshot/version suffixes (e.g. -20260217, -2026-03-01, -latest, -preview, @...)
    # Never match arbitrary expensive variants like `gpt-6-pro` onto `gpt-6`.
    snapshot_suffix_re = re.compile(r"^(?:-\d{4}(?:-?\d{2}){0,2}|-latest|-preview|@.+)$")
    best_match: tuple[int, ModelPricing] | None = None
    for table_key, pricing in PRICING_TABLE.items():
        candidates = [table_key]
        if ":" in table_key and ":" not in key:
            candidates.append(table_key.split(":", 1)[1])
        for cand in candidates:
            if key.startswith(cand) and len(key) > len(cand):
                suffix = key[len(cand) :]
                if snapshot_suffix_re.match(suffix) and (
                    best_match is None or len(cand) > best_match[0]
                ):
                    best_match = (len(cand), pricing)

    if best_match is not None:
        return best_match[1]

    if strict:
        raise UnknownModelPricingError(
            f"No pricing entry found for model '{model_name}'. "
            "Add it to PRICING_TABLE or pass an explicit ModelPricing override "
            "before enabling max_cost_usd."
        )
    return None


def estimate_image_tokens(
    provider: str,
    *,
    width: int = 64,
    height: int = 64,
    pricing: ModelPricing | None = None,
) -> int:
    """Estimate input tokens charged for one rendered PNG image."""
    w = max(1, int(width))
    h = max(1, int(height))
    prov = provider.lower()

    if prov == "mock":
        return 0
    if prov == "gemini":
        if w <= 384 and h <= 384:
            return 258
        tiles_x = math.ceil(w / 768)
        tiles_y = math.ceil(h / 768)
        return 258 * tiles_x * tiles_y
    if prov == "anthropic":
        # Anthropic standard area formula (w*h)/750 with a conservative small-image floor
        return max(64, math.ceil((w * h) / 750.0))
    if prov == "openai":
        if pricing is not None and w <= 64 and h <= 64:
            return pricing.image_tokens_64px
        # Conservative tile-based upper bound for unknown OpenAI vision dimensions
        tiles_x = math.ceil(w / 512)
        tiles_y = math.ceil(h / 512)
        return 85 + 170 * tiles_x * tiles_y
    return 258


def estimate_text_tokens(text: str) -> int:
    """Conservative heuristic text token estimate (~3.5 chars/token, biased slightly high)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.5))


def estimate_request_input_tokens(
    *,
    provider: str,
    system_text: str,
    tool_schema_text: str,
    history_texts: list[str],
    image_paths: list[str | None],
    pricing: ModelPricing | None = None,
    default_image_size: int = 64,
) -> int:
    """Estimate total prompt input tokens for an upcoming API call (text + attached PNGs)."""
    tokens = estimate_text_tokens(system_text) + estimate_text_tokens(tool_schema_text)
    for txt in history_texts:
        tokens += estimate_text_tokens(txt) + 8  # message framing overhead

    for img_path in image_paths:
        if not img_path:
            continue
        w, h = default_image_size, default_image_size
        path = Path(img_path)
        if path.exists():
            try:
                from PIL import Image

                with Image.open(path) as im:
                    w, h = im.size
            except Exception:
                pass
        tokens += estimate_image_tokens(provider, width=w, height=h, pricing=pricing)
    return tokens


class CostBudget:
    """Thread-safe shared USD budget cap for a single run or multi-episode sweep.

    Guarantees that cumulative recorded spend across all attached `UsageTracker`s
    and episodes cannot silently exceed `max_cost_usd`.
    """

    def __init__(self, max_cost_usd: float, *, scope: str = "sweep") -> None:
        if max_cost_usd < 0.0:
            raise ValueError(f"max_cost_usd must be >= 0.0, got {max_cost_usd}")
        self._max_cost_usd = float(max_cost_usd)
        self._spent_usd = 0.0
        self._scope = scope
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def max_cost_usd(self) -> float:
        return self._max_cost_usd

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self._max_cost_usd - self._spent_usd)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._spent_usd >= self._max_cost_usd

    def check_before_call(
        self,
        *,
        projected_cost_usd: float = 0.0,
        is_free_model: bool = False,
    ) -> None:
        """Raise CostBudgetExceeded if budget is exhausted or projected call exceeds cap."""
        if is_free_model:
            return
        with self._lock:
            spent = self._spent_usd
            cap = self._max_cost_usd
        projected = spent + max(0.0, float(projected_cost_usd))
        if spent >= cap or projected > cap + 1e-12:
            raise CostBudgetExceeded(
                f"{self._scope.capitalize()} cost budget exceeded before API call: "
                f"spent=${spent:.4f}, projected=${projected:.4f}, cap=${cap:.4f}.",
                spent_usd=spent,
                max_cost_usd=cap,
                projected_usd=projected,
                scope=self._scope,
            )

    def record_spend(
        self,
        amount_usd: float,
        *,
        calls: int = 1,
        raise_on_exceeded: bool = True,
    ) -> float:
        """Record realized API spend and optionally raise CostBudgetExceeded if cap breached."""
        delta = max(0.0, float(amount_usd))
        with self._lock:
            self._spent_usd += delta
            self._calls += int(calls)
            spent = self._spent_usd
            cap = self._max_cost_usd
        if raise_on_exceeded and delta > 0.0 and spent > cap + 1e-12:
            raise CostBudgetExceeded(
                f"{self._scope.capitalize()} cost budget exceeded: "
                f"spent=${spent:.4f} > cap=${cap:.4f}.",
                spent_usd=spent,
                max_cost_usd=cap,
                scope=self._scope,
            )
        return spent

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scope": self._scope,
                "max_cost_usd": round(self._max_cost_usd, 6),
                "spent_usd": round(self._spent_usd, 6),
                "remaining_usd": round(max(0.0, self._max_cost_usd - self._spent_usd), 6),
                "exhausted": self._spent_usd >= self._max_cost_usd,
                "api_calls": self._calls,
            }


@dataclass(frozen=True)
class EpisodeCostEstimate:
    """Analytical multi-turn token and USD cost estimate for one benchmark episode."""

    model: str
    turns: int
    renders: int
    total_input_tokens: int
    total_image_tokens: int
    total_output_tokens: int
    uncached_cost_usd: float
    cached_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_episode_cost(
    model_name: str,
    *,
    turns: int = 10,
    renders: int = 3,
    base_prompt_tokens: int = 750,
    tokens_per_turn_obs: int = 350,
    output_tokens_per_turn: int = 450,
    render_size: int = 64,
    cache_hit_ratio: float = 0.65,
    pricing: ModelPricing | None = None,
) -> EpisodeCostEstimate:
    """Estimate cumulative multi-turn tokens & USD for one episode.

    Models quadratic history growth: turn `t` (1..T) re-sends `base_prompt_tokens`
    plus `(t-1) * tokens_per_turn_obs` plus all previously attached rendered PNGs.
    Assumes renders are spaced evenly across the first ~70% of turns.
    """
    resolved = pricing or get_model_pricing(model_name, strict=True)
    assert resolved is not None

    t_count = max(1, int(turns))
    r_count = max(0, min(int(renders), t_count - 1))
    img_tok = estimate_image_tokens(
        resolved.provider, width=render_size, height=render_size, pricing=resolved
    )

    # Place renders evenly in turns 2 .. max(2, int(0.75 * T))
    render_turns: set[int] = set()
    if r_count > 0:
        span_end = max(2, round(0.75 * t_count))
        for idx in range(r_count):
            pos = 2 + round(idx * max(0, span_end - 2) / max(1, r_count - 1)) if r_count > 1 else 2
            while pos in render_turns and pos < t_count:
                pos += 1
            render_turns.add(min(pos, t_count - 1))

    total_text_in = 0
    total_img_in = 0
    active_images = 0
    for turn in range(1, t_count + 1):
        # Turn `turn` observes turn 0 + (turn - 1) prior tool outputs & images
        total_text_in += base_prompt_tokens + (turn - 1) * tokens_per_turn_obs
        total_img_in += active_images * img_tok
        if turn in render_turns:
            active_images += 1

    total_in = total_text_in + total_img_in
    total_out = t_count * max(0, int(output_tokens_per_turn))

    uncached_usd = resolved.compute_cost(
        input_tokens=total_in,
        output_tokens=total_out,
        cached_input_tokens=0,
    )
    # Only turns 2..T can hit prefix cache on the prefix shared with turn t-1
    turn1_in = base_prompt_tokens
    cacheable_in = max(0, total_in - turn1_in)
    cached_in = round(cacheable_in * max(0.0, min(1.0, cache_hit_ratio)))
    cached_usd = resolved.compute_cost(
        input_tokens=total_in,
        output_tokens=total_out,
        cached_input_tokens=cached_in,
    )

    return EpisodeCostEstimate(
        model=model_name,
        turns=t_count,
        renders=r_count,
        total_input_tokens=total_in,
        total_image_tokens=total_img_in,
        total_output_tokens=total_out,
        uncached_cost_usd=round(uncached_usd, 6),
        cached_cost_usd=round(cached_usd, 6),
    )

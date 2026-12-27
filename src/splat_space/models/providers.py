"""Multimodal tool-calling adapters for OpenAI, Anthropic, Google Gemini, and Fireworks.ai.

Install live SDKs when ready with: `uv sync --extra models`
All providers share the exact same three-tool contract (`exec_python`, `render_scene`,
`finish`), preserve alternating user/assistant history so models see their own prior code
and edits, disable parallel tool calls, and attach rendered PNGs natively.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from splat_space.models.base import AgentAction, ModelAdapter, TurnObservation, UsageTracker
from splat_space.models.mock import HeuristicRepairAgent
from splat_space.models.pricing import (
    CostBudget,
    ModelPricing,
    estimate_request_input_tokens,
)

SYSTEM_INSTRUCTIONS = (
    "You are a Splat-Space Programming research agent operating inside a strict, gradient-free "
    "Python sandbox holding a 2D Gaussian Splatting scene in `splats` (dict with NumPy float32 "
    "arrays: means (N,2), scales (N,2), rotations (N,), opacities (N,), colors (N,3), and "
    "background (3,)) plus a JSON-serializable `scratch` dict that persists across steps. "
    "Index 0 is frontmost and index N-1 is backmost. Coordinates x, y are in [-1, 1]. "
    "Gradient descent, optimization libraries, file IO, and network access are prohibited. "
    "Use `exec_python` to inspect or edit `splats`, `render_scene` only when you have remaining "
    "render budget and need visual confirmation, and `finish` when done."
)

SYSTEM_INSTRUCTIONS_3D = (
    "You are a 3D Splat-Space Programming research agent operating inside a strict, gradient-free "
    "Python sandbox holding a true 3D Gaussian Splatting (3DGS) scene in `splats` (dict with NumPy "
    "float32 arrays: means (N,3), scales (N,3), quats (N,4) unit Hamilton quaternions (w,x,y,z) "
    "giving local-to-world R(q), opacities (N,), colors (N,3), and background (3,)), plus read-only "
    "`cameras` metadata and a JSON-serializable `scratch` dict that persists across steps. "
    "World coordinates are right-handed Z-up (X right, Y north, Z up). Rendering uses exact EWA "
    "3D-to-2D pinhole splatting with camera-space Z-sorting. Gradient descent, optimization "
    "libraries, file IO, and network access are prohibited. The sandbox executes as a Python script "
    "(not a notebook REPL), so always call `print(...)` to inspect values — bare trailing expressions "
    "produce empty stdout. Use `exec_python` to inspect/edit `splats`, `render_scene(tag=..., camera=...)` "
    "to inspect chosen 3D viewpoints within your render budget, and `finish` when done."
)

TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "exec_python",
        "description": (
            "Run Python/NumPy/SciPy code against `splats` and `scratch` in the gradient-free "
            "sandbox. Mutate `splats` in place to edit the scene."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute."},
                "reasoning": {"type": "string", "description": "Brief rationale for this step."},
            },
            "required": ["code"],
        },
    },
    {
        "name": "render_scene",
        "description": (
            "Spend 1 render credit to render the current `splats` into a PNG image for visual "
            "inspection. Only call if renders_remaining > 0."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "Short label for this render."},
                "camera": {
                    "type": "string",
                    "description": "Optional named 3D camera viewpoint (for 3DGS tasks; omit for 2DGS).",
                },
                "reasoning": {"type": "string", "description": "Why you are spending a render."},
            },
            "required": ["tag"],
        },
    },
    {
        "name": "finish",
        "description": "End the episode and return your final answer / summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "Final answer or summary of edits."},
                "reasoning": {"type": "string", "description": "Final reasoning summary."},
            },
            "required": ["answer"],
        },
    },
)

TOOL_SPECS_3D: tuple[dict[str, Any], ...] = (
    TOOL_SPECS[0],
    {
        "name": "render_scene",
        "description": (
            "Spend 1 render credit to render the current 3DGS `splats` from a chosen named camera "
            "into a PNG image for visual inspection. Only call if renders_remaining > 0."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "Short label for this render."},
                "camera": {
                    "type": "string",
                    "enum": ["iso_se", "iso_nw", "front", "side_e", "top_down"],
                    "description": "Required named 3D camera viewpoint to render from.",
                },
                "reasoning": {"type": "string", "description": "Why you are spending a render."},
            },
            "required": ["tag", "camera"],
        },
    },
    TOOL_SPECS[2],
)

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"


def load_dotenv_if_present(path: str | Path = ".env") -> dict[str, str]:
    """Load KEY=VALUE pairs from a local `.env` file without overwriting existing env vars."""
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and val and key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def _encode_png_b64(image_path: str | Path) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def _safe_parse_tool_args(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if raw_args is None or raw_args == "":
        return {}, None
    try:
        parsed = json.loads(str(raw_args))
    except (json.JSONDecodeError, TypeError) as exc:
        return None, f"Malformed JSON tool arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}"
    return parsed, None


def _tool_call_to_action(
    tool_name: str,
    args: dict[str, Any],
    *,
    stop_reason: str | None = None,
    tool_call_id: str | None = None,
    assistant_text: str | None = None,
) -> AgentAction:
    reasoning = args.get("reasoning")
    if reasoning is not None:
        reasoning = str(reasoning)
    elif assistant_text:
        reasoning = assistant_text
    if tool_name == "exec_python":
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            hint = f" (stop_reason={stop_reason})" if stop_reason else ""
            return AgentAction(
                action="invalid",
                answer=f"`exec_python` called with missing or empty `code`{hint}.",
                assistant_text=assistant_text,
            )
        return AgentAction(
            action="exec",
            code=code,
            reasoning=reasoning,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=dict(args),
            assistant_text=assistant_text,
        )
    if tool_name == "render_scene":
        tag = args.get("tag")
        tag_str = str(tag).strip() if isinstance(tag, str) and tag.strip() else "view"
        cam = args.get("camera")
        cam_str = str(cam).strip() if isinstance(cam, str) and cam.strip() else None
        return AgentAction(
            action="render",
            tag=tag_str,
            camera=cam_str,
            reasoning=reasoning,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=dict(args),
            assistant_text=assistant_text,
        )
    if tool_name == "finish":
        ans = args.get("answer")
        if ans is None:
            hint = f" (stop_reason={stop_reason})" if stop_reason else ""
            return AgentAction(
                action="invalid",
                answer=f"`finish` called with missing `answer`{hint}.",
                assistant_text=assistant_text,
            )
        return AgentAction(
            action="finish",
            answer=str(ans),
            reasoning=reasoning,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=dict(args),
            assistant_text=assistant_text,
        )
    return AgentAction(
        action="invalid",
        answer=f"Unrecognized tool '{tool_name}'. Use exec_python, render_scene, or finish.",
        assistant_text=assistant_text,
    )


def _fallback_text_action(
    text: str,
    *,
    tools_enabled: bool,
    stop_reason: str | None = None,
) -> AgentAction:
    cleaned = text.strip()
    if not cleaned:
        hint = f" (stop_reason={stop_reason})" if stop_reason else ""
        return AgentAction(
            action="invalid",
            answer=(
                f"Empty model response{hint} (no tool call or text returned; output may have "
                "hit max_tokens during reasoning). Please emit a concise tool call."
            ),
        )
    if tools_enabled:
        return AgentAction(
            action="invalid",
            answer=(
                "Plain text response received instead of a tool call. "
                "You must invoke `exec_python`, `render_scene`, or `finish`."
            ),
            assistant_text=cleaned,
        )
    return AgentAction(action="finish", answer=cleaned, assistant_text=cleaned)


def _require_image_path(image_path: str | None) -> Path | None:
    if not image_path:
        return None
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Rendered image missing on disk: {p}")
    return p


def _build_openai_messages(
    history: list[TurnObservation],
    *,
    system_instructions: str = SYSTEM_INSTRUCTIONS,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_instructions}]
    for obs in history:
        if obs.role == "assistant":
            messages.append({"role": "assistant", "content": obs.text})
            continue
        img_p = _require_image_path(obs.image_path)
        if img_p is not None:
            b64 = _encode_png_b64(img_p)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"[Turn {obs.turn_index}] {obs.text}"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": f"[Turn {obs.turn_index}] {obs.text}"})
    return messages


def _build_openai_responses_input(history: list[TurnObservation]) -> list[dict[str, Any]]:
    """Build `/v1/responses` EasyInputMessage items (schema-valid for GPT-6 Astra/Sol)."""
    items: list[dict[str, Any]] = []
    for obs in history:
        if obs.role == "assistant":
            items.append({"role": "assistant", "content": obs.text})
            continue
        content: list[dict[str, Any]] = [
            {"type": "input_text", "text": f"[Turn {obs.turn_index}] {obs.text}"}
        ]
        img_p = _require_image_path(obs.image_path)
        if img_p is not None:
            b64 = _encode_png_b64(img_p)
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{b64}",
                }
            )
        items.append({"role": "user", "content": content})
    return items


def _build_anthropic_messages(
    history: list[TurnObservation],
    *,
    native_tool_history: bool = True,
) -> list[dict[str, Any]]:
    """Build strictly alternating `user`/`assistant` messages for the Anthropic Messages API.

    When `native_tool_history=True` (default), structured tool calls are emitted as native
    `tool_use` / `tool_result` blocks (with inline `image` blocks inside `tool_result`),
    preserving any assistant text emitted alongside the tool call.
    """
    messages: list[dict[str, Any]] = []
    # Track tool_use IDs emitted on the immediately preceding assistant turn so every
    # tool_result strictly pairs with a real tool_use block.
    open_tool_ids: set[str] = set()

    for obs in history:
        role = "assistant" if obs.role == "assistant" else "user"
        blocks: list[dict[str, Any]] = []
        if role == "assistant":
            if native_tool_history and obs.tool_call_id and obs.tool_name:
                if obs.assistant_text:
                    blocks.append({"type": "text", "text": obs.assistant_text})
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": obs.tool_call_id,
                        "name": obs.tool_name,
                        "input": obs.tool_args if obs.tool_args is not None else {},
                    }
                )
                open_tool_ids.add(obs.tool_call_id)
            else:
                text_body = obs.assistant_text or obs.text
                blocks.append({"type": "text", "text": text_body})
        else:
            img_p = _require_image_path(obs.image_path)
            if native_tool_history and obs.tool_call_id and obs.tool_call_id in open_tool_ids:
                res_content: list[dict[str, Any]] = [
                    {"type": "text", "text": f"[Turn {obs.turn_index}] {obs.text}"}
                ]
                if img_p is not None:
                    res_content.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _encode_png_b64(img_p),
                            },
                        }
                    )
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": obs.tool_call_id,
                        "content": res_content,
                    }
                )
                open_tool_ids.discard(obs.tool_call_id)
            else:
                blocks.append({"type": "text", "text": f"[Turn {obs.turn_index}] {obs.text}"})
                if img_p is not None:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _encode_png_b64(img_p),
                            },
                        }
                    )
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})

    if not messages:
        return [{"role": "user", "content": [{"type": "text", "text": "Begin."}]}]
    if messages[0]["role"] == "assistant":
        messages.insert(0, {"role": "user", "content": [{"type": "text", "text": "Begin."}]})
    if messages[-1]["role"] == "assistant":
        messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": "Continue with your next tool call."}],
            }
        )
    return messages


def _build_gemini_contents(history: list[TurnObservation]) -> list[dict[str, Any]]:
    """Build alternating `user`/`model` content turns for the Google GenAI SDK."""
    contents: list[dict[str, Any]] = []
    for obs in history:
        role = "model" if obs.role == "assistant" else "user"
        turn_parts: list[dict[str, Any]] = []
        if role == "model":
            turn_parts.append({"text": obs.text})
        else:
            turn_parts.append({"text": f"[Turn {obs.turn_index}] {obs.text}"})
            img_p = _require_image_path(obs.image_path)
            if img_p is not None:
                turn_parts.append(
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": img_p.read_bytes(),
                        }
                    }
                )
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(turn_parts)
        else:
            contents.append({"role": role, "parts": turn_parts})

    if not contents:
        return [{"role": "user", "parts": [{"text": "Begin."}]}]
    if contents[-1]["role"] == "model":
        contents.append({"role": "user", "parts": [{"text": "Continue with your next tool call."}]})
    return contents


@dataclass
class _BaseProviderAdapter:
    model_id: str
    env_var: str
    provider: str
    tools_enabled: bool = True
    temperature: float | None = 0.0
    max_tokens: int = 16384
    timeout_seconds: float = 120.0
    max_retries: int = 3
    reasoning_effort: str | None = None
    max_cost_usd: float | None = None
    pricing: ModelPricing | None = None
    cost_budget: CostBudget | None = None
    system_instructions: str = SYSTEM_INSTRUCTIONS
    tool_specs: tuple[dict[str, Any], ...] = TOOL_SPECS
    usage: UsageTracker = field(init=False)
    _client: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.usage = UsageTracker(
            model_name=self.name,
            max_cost_usd=self.max_cost_usd,
            pricing=self.pricing,
            shared_budget=self.cost_budget,
        )

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model_id}"

    def _require_api_key(self) -> str:
        key = os.environ.get(self.env_var, "").strip()
        if not key:
            raise RuntimeError(
                f"Missing {self.env_var}. Set it in .env or environment before running {self.name}."
            )
        return key

    def _handle_missing_usage(self) -> None:
        if self.usage.has_cost_cap:
            raise RuntimeError(
                f"Provider {self.name} response omitted token usage metadata while a hard "
                "max_cost_usd budget cap is active."
            )
        self.usage.add(raise_on_exceeded=False)

    def _preflight_cost_check(self, history: list[TurnObservation]) -> int:
        """Verify remaining USD budget before an API call and clamp max_tokens."""
        if not self.usage.has_cost_cap:
            return self.max_tokens
        pricing = self.usage.resolve_pricing(strict=True)
        est_input = estimate_request_input_tokens(
            provider=self.provider,
            system_text=self.system_instructions,
            tool_schema_text=json.dumps(self.tool_specs) if self.tools_enabled else "",
            history_texts=[f"[Turn {obs.turn_index}] {obs.text}" for obs in history],
            image_paths=[obs.image_path for obs in history if obs.role != "assistant"],
            pricing=pricing,
        )
        return self.usage.check_before_call(
            estimated_input_tokens=est_input,
            requested_max_tokens=self.max_tokens,
        )

    def config_summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "tools_enabled": self.tools_enabled,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
        }

    def usage_summary(self) -> dict[str, Any]:
        return self.usage.to_dict()


class OpenAIAdapter(_BaseProviderAdapter):
    """OpenAI multimodal tool-calling adapter (`uv sync --extra models`).

    Routes GPT-6 models (`gpt-6.3-astra`, `gpt-6.2-sol`, etc.) through the Responses API
    (`/v1/responses`), omits `temperature` on GPT-5/GPT-6 reasoning models, and disables
    parallel tool calls so one tool executes per turn.
    """

    def __init__(
        self,
        model_id: str = "gpt-6.3-astra",
        *,
        tools_enabled: bool = True,
        temperature: float | None = 0.0,
        max_tokens: int = 16384,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        reasoning_effort: str | None = None,
        max_cost_usd: float | None = None,
        pricing: ModelPricing | None = None,
        cost_budget: CostBudget | None = None,
        use_responses_api: bool | None = None,
        base_url: str | None = None,
        provider: str = "openai",
        env_var: str = "OPENAI_API_KEY",
        tool_choice: str = "required",
        use_max_completion_tokens: bool = True,
        stream: bool = False,
    ) -> None:
        is_gpt5_or_6 = provider == "openai" and model_id.lower().startswith(("gpt-5", "gpt-6"))
        eff_temp = None if is_gpt5_or_6 else temperature
        super().__init__(
            model_id=model_id,
            env_var=env_var,
            provider=provider,
            tools_enabled=tools_enabled,
            temperature=eff_temp,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        self.base_url = base_url
        self.tool_choice = tool_choice
        self.use_max_completion_tokens = use_max_completion_tokens
        self.stream = bool(stream)
        self.use_responses_api = (
            (provider == "openai" and model_id.lower().startswith("gpt-6"))
            if use_responses_api is None
            else bool(use_responses_api)
        )

    def config_summary(self) -> dict[str, Any]:
        cfg = super().config_summary()
        cfg["use_responses_api"] = self.use_responses_api
        cfg["tool_choice"] = self.tool_choice
        cfg["stream"] = self.stream
        if self.base_url:
            cfg["base_url"] = self.base_url
        return cfg

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._require_api_key()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install OpenAI SDK via `uv sync --extra models`.") from exc
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.timeout_seconds,
            "max_retries": self.max_retries,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._client = OpenAI(**client_kwargs)
        return self._client

    def _parse_response(self, response: Any) -> AgentAction:
        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            comp_details = getattr(usage, "completion_tokens_details", None)
            cached = getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0
            reasoning = getattr(comp_details, "reasoning_tokens", 0) if comp_details else 0
            self.usage.add(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_input_tokens=cached or 0,
                reasoning_tokens=reasoning or 0,
                raise_on_exceeded=False,
            )
        else:
            self._handle_missing_usage()

        choice = response.choices[0]
        stop_reason = getattr(choice, "finish_reason", None)
        msg = choice.message
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            tc = tool_calls[0]
            args, err = _safe_parse_tool_args(tc.function.arguments)
            if err is not None or args is None:
                return AgentAction(action="invalid", answer=err or "Invalid tool arguments")
            return _tool_call_to_action(tc.function.name, args, stop_reason=stop_reason)
        return _fallback_text_action(
            str(getattr(msg, "content", "") or ""),
            tools_enabled=self.tools_enabled,
            stop_reason=stop_reason,
        )

    def _parse_responses_api(self, response: Any) -> AgentAction:
        usage = getattr(response, "usage", None)
        if usage is not None:
            in_details = getattr(usage, "input_tokens_details", None)
            out_details = getattr(usage, "output_tokens_details", None)
            cached = getattr(in_details, "cached_tokens", 0) if in_details else 0
            reasoning = getattr(out_details, "reasoning_tokens", 0) if out_details else 0
            self.usage.add(
                input_tokens=getattr(usage, "input_tokens", 0) or 0,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
                cached_input_tokens=cached or 0,
                reasoning_tokens=reasoning or 0,
                raise_on_exceeded=False,
            )
        else:
            self._handle_missing_usage()

        stop_reason = getattr(response, "status", None)
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) == "function_call":
                args, err = _safe_parse_tool_args(getattr(item, "arguments", None))
                if err is not None or args is None:
                    return AgentAction(action="invalid", answer=err or "Invalid tool arguments")
                return _tool_call_to_action(item.name, args, stop_reason=stop_reason)
        return _fallback_text_action(
            str(getattr(response, "output_text", "") or ""),
            tools_enabled=self.tools_enabled,
            stop_reason=stop_reason,
        )

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        effective_max_tokens = self._preflight_cost_check(history)
        client = self._get_client()

        if self.use_responses_api:
            kwargs: dict[str, Any] = {
                "model": self.model_id,
                "instructions": self.system_instructions,
                "input": _build_openai_responses_input(history),
                "max_output_tokens": effective_max_tokens,
            }
            if self.reasoning_effort is not None:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            if self.tools_enabled:
                kwargs["tools"] = [{"type": "function", "strict": False, **spec} for spec in self.tool_specs]
                kwargs["tool_choice"] = self.tool_choice
                kwargs["parallel_tool_calls"] = False
            response = client.responses.create(**kwargs)
            return self._parse_responses_api(response)

        kwargs = {
            "model": self.model_id,
            "messages": _build_openai_messages(history, system_instructions=self.system_instructions),
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort is not None and self.provider == "openai":
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.use_max_completion_tokens:
            kwargs["max_completion_tokens"] = effective_max_tokens
        else:
            kwargs["max_tokens"] = effective_max_tokens
        if self.tools_enabled:
            kwargs["tools"] = [{"type": "function", "function": spec} for spec in self.tool_specs]
            kwargs["tool_choice"] = self.tool_choice
            kwargs["parallel_tool_calls"] = False
        if self.stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
            stream_iter = client.chat.completions.create(**kwargs)
            return self._parse_stream(stream_iter)
        response = client.chat.completions.create(**kwargs)
        return self._parse_response(response)

    def _parse_stream(self, stream_iter: Any) -> AgentAction:
        """Consume an OpenAI-compatible SSE stream to avoid idle-socket disconnects."""
        content_parts: list[str] = []
        tc_by_idx: dict[int, dict[str, str]] = {}
        stop_reason: str | None = None
        usage: Any = None

        for chunk in stream_iter:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = chunk_usage
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            ch = choices[0]
            if getattr(ch, "finish_reason", None):
                stop_reason = ch.finish_reason
            delta = getattr(ch, "delta", None)
            if delta is None:
                continue
            d_content = getattr(delta, "content", None)
            if d_content:
                content_parts.append(str(d_content))
            for tc in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(tc, "index", 0) or 0)
                slot = tc_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["name"] += str(fn.name)
                    if getattr(fn, "arguments", None):
                        slot["arguments"] += str(fn.arguments)

        if usage is not None:
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            comp_details = getattr(usage, "completion_tokens_details", None)
            cached = getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0
            reasoning = getattr(comp_details, "reasoning_tokens", 0) if comp_details else 0
            self.usage.add(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_input_tokens=cached or 0,
                reasoning_tokens=reasoning or 0,
                raise_on_exceeded=False,
            )
        else:
            self._handle_missing_usage()

        if tc_by_idx:
            first_tc = tc_by_idx[min(tc_by_idx)]
            args, err = _safe_parse_tool_args(first_tc["arguments"])
            if err is not None or args is None:
                return AgentAction(action="invalid", answer=err or "Invalid tool arguments")
            return _tool_call_to_action(first_tc["name"], args, stop_reason=stop_reason)
        return _fallback_text_action(
            "".join(content_parts),
            tools_enabled=self.tools_enabled,
            stop_reason=stop_reason,
        )


class FireworksAdapter(OpenAIAdapter):
    """Fireworks.ai serverless open-weights adapter via OpenAI-compatible SSE streaming API."""

    def __init__(
        self,
        model_id: str = "accounts/fireworks/models/kimi-k3p1-pro",
        *,
        tools_enabled: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 16384,
        timeout_seconds: float = 180.0,
        max_retries: int = 2,
        reasoning_effort: str | None = None,
        max_cost_usd: float | None = None,
        pricing: ModelPricing | None = None,
        cost_budget: CostBudget | None = None,
        tool_choice: str = "required",
        stream: bool = True,
    ) -> None:
        normalized_id = (
            model_id
            if model_id.startswith("accounts/")
            else f"accounts/fireworks/models/{model_id}"
        )
        # Fireworks chat/completions does not accept OpenAI's reasoning_effort param;
        # record None honestly in adapter_config rather than logging an unsent value.
        _ = reasoning_effort
        super().__init__(
            model_id=normalized_id,
            tools_enabled=tools_enabled,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            reasoning_effort=None,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
            use_responses_api=False,
            base_url=FIREWORKS_BASE_URL,
            provider="fireworks",
            env_var="FIREWORKS_API_KEY",
            tool_choice=tool_choice,
            use_max_completion_tokens=False,
            stream=stream,
        )


class AnthropicAdapter(_BaseProviderAdapter):
    """Anthropic multimodal tool-calling adapter (`anthropic>=0.49` / `2.20+`).

    Uses top-level ephemeral prompt caching (`cache_control={"type": "ephemeral"}`),
    disables parallel tool use, and omits `temperature` (removed from `Messages.create`
    in `anthropic` 2.x).
    """

    def __init__(
        self,
        model_id: str = "claude-opus-5-5",
        *,
        tools_enabled: bool = True,
        max_tokens: int = 16384,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        reasoning_effort: str | None = None,
        prompt_caching: bool = True,
        native_tool_history: bool = True,
        max_cost_usd: float | None = None,
        pricing: ModelPricing | None = None,
        cost_budget: CostBudget | None = None,
    ) -> None:
        eff_max_tokens = (
            max(max_tokens, 24576) if (reasoning_effort == "high" and max_tokens == 16384) else max_tokens
        )
        super().__init__(
            model_id=model_id,
            env_var="ANTHROPIC_API_KEY",
            provider="anthropic",
            tools_enabled=tools_enabled,
            temperature=None,
            max_tokens=eff_max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        self.prompt_caching = prompt_caching
        self.native_tool_history = native_tool_history

    def config_summary(self) -> dict[str, Any]:
        cfg = super().config_summary()
        cfg["prompt_caching"] = self.prompt_caching
        cfg["native_tool_history"] = self.native_tool_history
        return cfg

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._require_api_key()
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Install Anthropic SDK via `uv sync --extra models`.") from exc
        self._client = Anthropic(
            api_key=api_key,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )
        return self._client

    def _parse_response(self, response: Any) -> AgentAction:
        usage = getattr(response, "usage", None)
        if usage is not None:
            base_in = getattr(usage, "input_tokens", 0) or 0
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
            # Anthropic reports input_tokens exclusive of cache read/write tokens.
            total_in = base_in + cache_read + cache_create
            self.usage.add(
                input_tokens=total_in,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
                cached_input_tokens=cache_read,
                cache_write_input_tokens=cache_create,
                raise_on_exceeded=False,
            )
        else:
            self._handle_missing_usage()

        stop_reason = getattr(response, "stop_reason", None)
        text_parts: list[str] = []
        first_tool_block: Any | None = None
        for block in getattr(response, "content", []):
            btype = getattr(block, "type", None)
            if btype == "tool_use" and first_tool_block is None:
                first_tool_block = block
            elif btype == "text":
                txt = str(getattr(block, "text", "")).strip()
                if txt:
                    text_parts.append(txt)

        joined_text = "\n".join(text_parts) if text_parts else None
        if first_tool_block is not None:
            args, err = _safe_parse_tool_args(getattr(first_tool_block, "input", {}))
            if err is not None or args is None:
                return AgentAction(
                    action="invalid",
                    answer=err or "Invalid tool arguments",
                    assistant_text=joined_text,
                )
            return _tool_call_to_action(
                first_tool_block.name,
                args,
                stop_reason=stop_reason,
                tool_call_id=getattr(first_tool_block, "id", None),
                assistant_text=joined_text,
            )
        return _fallback_text_action(
            joined_text or "",
            tools_enabled=self.tools_enabled,
            stop_reason=stop_reason,
        )

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        effective_max_tokens = self._preflight_cost_check(history)
        client = self._get_client()

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "system": self.system_instructions,
            "messages": _build_anthropic_messages(
                history,
                native_tool_history=self.native_tool_history,
            ),
            "max_tokens": effective_max_tokens,
        }
        if self.prompt_caching:
            kwargs["cache_control"] = {"type": "ephemeral"}
        if self.reasoning_effort is not None:
            kwargs["output_config"] = {"effort": self.reasoning_effort}
        if self.tools_enabled:
            kwargs["tools"] = [
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "input_schema": spec["parameters"],
                }
                for spec in self.tool_specs
            ]
            kwargs["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        response = client.messages.create(**kwargs)
        return self._parse_response(response)


class GeminiAdapter(_BaseProviderAdapter):
    """Google Gemini multimodal tool-calling adapter (`google-genai`)."""

    def __init__(
        self,
        model_id: str = "gemini-4-neon",
        *,
        tools_enabled: bool = True,
        temperature: float | None = 0.0,
        max_tokens: int = 16384,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        thinking_level: str | None = None,
        max_cost_usd: float | None = None,
        pricing: ModelPricing | None = None,
        cost_budget: CostBudget | None = None,
    ) -> None:
        eff_temp = None if model_id.lower().startswith("gemini-4") else temperature
        super().__init__(
            model_id=model_id,
            env_var="GEMINI_API_KEY",
            provider="gemini",
            tools_enabled=tools_enabled,
            temperature=eff_temp,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            reasoning_effort=thinking_level,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        self.thinking_level = thinking_level

    def _get_client(self) -> tuple[Any, Any]:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Install google-genai SDK via `uv sync --extra models`.") from exc
        if self._client is None:
            api_key = self._require_api_key()
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=self.max_retries + 1),
                ),
            )
        return self._client, types

    def _parse_response(self, response: Any) -> AgentAction:
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            candidates = getattr(usage, "candidates_token_count", 0) or 0
            thoughts = getattr(usage, "thoughts_token_count", 0) or 0
            cached = getattr(usage, "cached_content_token_count", 0) or 0
            # Gemini bills thoughts_token_count at the standard output token rate.
            self.usage.add(
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=candidates + thoughts,
                cached_input_tokens=cached,
                reasoning_tokens=thoughts,
                raise_on_exceeded=False,
            )
        else:
            self._handle_missing_usage()

        cands = getattr(response, "candidates", None) or []
        stop_reason = str(getattr(cands[0], "finish_reason", None)) if cands else None

        fcs = getattr(response, "function_calls", None)
        if fcs:
            fc = fcs[0]
            args, err = _safe_parse_tool_args(getattr(fc, "args", {}))
            if err is not None or args is None:
                return AgentAction(action="invalid", answer=err or "Invalid tool arguments")
            return _tool_call_to_action(fc.name, args, stop_reason=stop_reason)
        return _fallback_text_action(
            str(getattr(response, "text", "") or ""),
            tools_enabled=self.tools_enabled,
            stop_reason=stop_reason,
        )

    def next_action(
        self,
        task_prompt: str,
        history: list[TurnObservation],
    ) -> AgentAction:
        effective_max_tokens = self._preflight_cost_check(history)
        client, types = self._get_client()

        contents = []
        for turn in _build_gemini_contents(history):
            sdk_parts = []
            for item in turn["parts"]:
                if "text" in item:
                    sdk_parts.append(types.Part.from_text(text=item["text"]))
                else:
                    inline = item["inline_data"]
                    sdk_parts.append(
                        types.Part.from_bytes(data=inline["data"], mime_type=inline["mime_type"])
                    )
            contents.append(types.Content(role=turn["role"], parts=sdk_parts))

        config_kwargs: dict[str, Any] = {
            "system_instruction": self.system_instructions,
            "max_output_tokens": effective_max_tokens,
        }
        if self.temperature is not None:
            config_kwargs["temperature"] = self.temperature
        if self.thinking_level is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )
        if self.tools_enabled:
            decls = [
                types.FunctionDeclaration(
                    name=spec["name"],
                    description=spec["description"],
                    parameters_json_schema=spec["parameters"],
                )
                for spec in self.tool_specs
            ]
            config_kwargs["tools"] = [types.Tool(function_declarations=decls)]
            config_kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            )

        response = client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return self._parse_response(response)


def create_adapter(
    spec: str,
    *,
    tools_enabled: bool = True,
    max_tokens: int = 16384,
    reasoning_effort: str | None = None,
    thinking_level: str | None = None,
    native_tool_history: bool = True,
    max_cost_usd: float | None = None,
    pricing: ModelPricing | None = None,
    cost_budget: CostBudget | None = None,
    system_instructions: str = SYSTEM_INSTRUCTIONS,
    tool_specs: tuple[dict[str, Any], ...] = TOOL_SPECS,
) -> ModelAdapter:
    """Create a model adapter from a spec like 'openai:gpt-6.3-astra' or 'fireworks:kimi-k3p1-pro'."""
    if spec in ("mock", "mock:heuristic", "heuristic"):
        return HeuristicRepairAgent()
    if ":" not in spec:
        raise ValueError(
            f"Invalid adapter spec '{spec}'. Use 'mock:heuristic', 'openai:<model>', "
            "'anthropic:<model>', 'gemini:<model>', or 'fireworks:<model>'."
        )
    provider, model_id = spec.split(":", 1)
    if provider == "openai":
        a = OpenAIAdapter(
            model_id=model_id,
            tools_enabled=tools_enabled,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        a.system_instructions = system_instructions
        a.tool_specs = tool_specs
        return a
    if provider == "anthropic":
        a = AnthropicAdapter(
            model_id=model_id,
            tools_enabled=tools_enabled,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            native_tool_history=native_tool_history,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        a.system_instructions = system_instructions
        a.tool_specs = tool_specs
        return a
    if provider == "gemini":
        a = GeminiAdapter(
            model_id=model_id,
            tools_enabled=tools_enabled,
            max_tokens=max_tokens,
            thinking_level=thinking_level or reasoning_effort,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        a.system_instructions = system_instructions
        a.tool_specs = tool_specs
        return a
    if provider == "fireworks":
        a = FireworksAdapter(
            model_id=model_id,
            tools_enabled=tools_enabled,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            max_cost_usd=max_cost_usd,
            pricing=pricing,
            cost_budget=cost_budget,
        )
        a.system_instructions = system_instructions
        a.tool_specs = tool_specs
        return a
    raise ValueError(f"Unknown model provider '{provider}'")

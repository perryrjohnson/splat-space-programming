"""Unit & real-SDK signature-bound contract tests for OpenAI, Anthropic, Gemini, and Fireworks ($0)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from splat_space.models import (
    AnthropicAdapter,
    CostBudgetExceeded,
    FireworksAdapter,
    GeminiAdapter,
    OpenAIAdapter,
    TurnObservation,
    create_adapter,
    load_dotenv_if_present,
)
from splat_space.models.providers import (
    FIREWORKS_BASE_URL,
    _build_anthropic_messages,
    _build_gemini_contents,
    _build_openai_messages,
    _build_openai_responses_input,
)


def _write_dummy_png(path: Path, size: int = 16) -> str:
    Image.new("RGB", (size, size), color=(120, 40, 200)).save(path)
    return str(path)


def test_multimodal_payload_builders_attach_png_and_preserve_assistant_turns(tmp_path: Path) -> None:
    png = _write_dummy_png(tmp_path / "view.png")
    history = [
        TurnObservation(turn_index=0, role="system", text="Inspect scene."),
        TurnObservation(turn_index=1, role="assistant", text="Tool call `exec_python`: print(1)"),
        TurnObservation(turn_index=1, role="tool", text="status=ok\nstdout:\n1"),
        TurnObservation(turn_index=2, role="assistant", text="Tool call `render_scene`"),
        TurnObservation(turn_index=2, role="tool", text="Rendered view #1", image_path=png),
    ]

    oa = _build_openai_messages(history)
    assert [m["role"] for m in oa] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert isinstance(oa[-1]["content"], list)
    assert oa[-1]["content"][1]["type"] == "image_url"
    assert oa[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    # OpenAI Responses API uses EasyInputMessage plain-string assistant content
    oa_resp = _build_openai_responses_input(history)
    assert [m["role"] for m in oa_resp] == ["user", "assistant", "user", "assistant", "user"]
    assert isinstance(oa_resp[1]["content"], str)
    assert oa_resp[-1]["content"][1]["type"] == "input_image"
    assert oa_resp[-1]["content"][1]["image_url"].startswith("data:image/png;base64,")

    ant = _build_anthropic_messages(history)
    assert [m["role"] for m in ant] == ["user", "assistant", "user", "assistant", "user"]
    assert any(
        b.get("type") == "image" and b["source"]["media_type"] == "image/png"
        for b in ant[-1]["content"]
    )

    gem_contents = _build_gemini_contents(history)
    assert [c["role"] for c in gem_contents] == ["user", "model", "user", "model", "user"]
    assert any(
        "inline_data" in p and p["inline_data"]["mime_type"] == "image/png"
        for p in gem_contents[-1]["parts"]
    )


def test_openai_response_parsing_and_usage_tracking() -> None:
    adapter = OpenAIAdapter(model_id="gpt-5.2")
    assert adapter.temperature is None  # omitted for GPT-5 reasoning models
    fake_resp = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=150,
            completion_tokens=45,
            prompt_tokens_details=SimpleNamespace(cached_tokens=50),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        ),
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="exec_python",
                                arguments=json.dumps({"code": "print(1)", "reasoning": "check"}),
                            )
                        )
                    ],
                ),
            )
        ],
    )
    act = adapter._parse_response(fake_resp)
    assert act.action == "exec"
    assert act.code == "print(1)"
    summary = adapter.usage_summary()
    assert summary["input_tokens"] == 150
    assert summary["output_tokens"] == 45
    assert summary["cached_input_tokens"] == 50
    assert summary["reasoning_tokens"] == 20
    assert summary["api_calls"] == 1
    assert summary["cost_usd"] == pytest.approx(0.000814, abs=1e-6)


def test_malformed_json_null_args_and_plain_text_in_tool_mode_return_invalid() -> None:
    oa = OpenAIAdapter(model_id="gpt-6.3-astra", tools_enabled=True)

    bad_json_resp = SimpleNamespace(
        status="incomplete",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        output=[
            SimpleNamespace(
                type="function_call",
                name="exec_python",
                arguments='{"code": "print(1)"',
            )
        ],
        output_text="",
    )
    act = oa._parse_responses_api(bad_json_resp)
    assert act.action == "invalid"
    assert act.answer is not None and "Malformed JSON" in act.answer

    null_code_resp = SimpleNamespace(
        status="completed",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        output=[
            SimpleNamespace(
                type="function_call",
                name="exec_python",
                arguments=json.dumps({"code": None}),
            )
        ],
        output_text="",
    )
    act_null = oa._parse_responses_api(null_code_resp)
    assert act_null.action == "invalid"

    # Plain text when tools_enabled=True must NOT silently finish the episode!
    text_only_resp = SimpleNamespace(
        status="completed",
        usage=SimpleNamespace(input_tokens=100, output_tokens=40),
        output=[],
        output_text="Let me think about this scene first...",
    )
    act_text = oa._parse_responses_api(text_only_resp)
    assert act_text.action == "invalid"

    # Plain text when tools_enabled=False (raw blind mode) DOES finish cleanly
    oa_notools = OpenAIAdapter(model_id="gpt-6.3-astra", tools_enabled=False)
    act_raw = oa_notools._parse_responses_api(text_only_resp)
    assert act_raw.action == "finish"


def test_missing_usage_fails_closed_when_cost_cap_active() -> None:
    oa = OpenAIAdapter(model_id="gpt-6.3-astra", max_cost_usd=1.0)
    resp_no_usage = SimpleNamespace(
        status="completed",
        usage=None,
        output=[],
        output_text="ok",
    )
    with pytest.raises(RuntimeError, match="omitted token usage"):
        oa._parse_responses_api(resp_no_usage)


def test_anthropic_response_parsing_and_cache_write_billing() -> None:
    adapter = AnthropicAdapter(model_id="claude-sonnet-4-6")
    fake_resp = SimpleNamespace(
        stop_reason="tool_use",
        usage=SimpleNamespace(
            input_tokens=200,
            output_tokens=60,
            cache_read_input_tokens=100,
            cache_creation_input_tokens=80,
        ),
        content=[
            SimpleNamespace(
                type="tool_use",
                name="render_scene",
                input={"tag": "check_after", "reasoning": "verify"},
            )
        ],
    )
    act = adapter._parse_response(fake_resp)
    assert act.action == "render"
    assert act.tag == "check_after"
    summary = adapter.usage_summary()
    assert summary["input_tokens"] == 380
    assert summary["cached_input_tokens"] == 100
    assert summary["cache_write_input_tokens"] == 80
    assert summary["output_tokens"] == 60
    # (200 * 3.0 + 100 * 0.30 + 80 * 3.0 * 1.25 + 60 * 15.0) / 1e6 = 0.00183
    assert summary["cost_usd"] == pytest.approx(0.00183, abs=1e-6)


def test_gemini_response_parsing_and_thoughts_token_billing() -> None:
    adapter = GeminiAdapter(model_id="gemini-3-pro")
    fake_resp = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=310,
            candidates_token_count=80,
            thoughts_token_count=120,
            cached_content_token_count=0,
        ),
        function_calls=[
            SimpleNamespace(
                name="finish",
                args={"answer": "park_river_map", "reasoning": "clear river diagonal"},
            )
        ],
        text=None,
    )
    act = adapter._parse_response(fake_resp)
    assert act.action == "finish"
    assert act.answer == "park_river_map"
    summary = adapter.usage_summary()
    assert summary["input_tokens"] == 310
    assert summary["output_tokens"] == 200
    assert summary["reasoning_tokens"] == 120
    assert summary["cost_usd"] == pytest.approx(0.00302, abs=1e-6)


def test_adapter_factory_fireworks_and_missing_key_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)

    oa = create_adapter("openai:gpt-5.2")
    assert oa.name == "openai:gpt-5.2"
    with pytest.raises(RuntimeError, match="Missing OPENAI_API_KEY"):
        oa.next_action("task", [])

    fw = create_adapter("fireworks:kimi-k3p1-pro")
    assert isinstance(fw, FireworksAdapter)
    assert fw.name == "fireworks:accounts/fireworks/models/kimi-k3p1-pro"
    assert fw.base_url == FIREWORKS_BASE_URL
    assert fw.use_responses_api is False
    assert fw.use_max_completion_tokens is False
    with pytest.raises(RuntimeError, match="Missing FIREWORKS_API_KEY"):
        fw.next_action("task", [])

    oa_zero = create_adapter("openai:gpt-5.2", max_cost_usd=0.0)
    with pytest.raises(CostBudgetExceeded):
        oa_zero.next_action("task", [TurnObservation(turn_index=0, role="system", text="hi")])

    with pytest.raises(ValueError, match="Unknown model provider"):
        create_adapter("unknown:foo")


def test_openai_gpt6_responses_api_routing_and_parsing() -> None:
    astra = OpenAIAdapter(model_id="gpt-6.3-astra")
    assert astra.use_responses_api is True

    legacy = OpenAIAdapter(model_id="gpt-5.2")
    assert legacy.use_responses_api is False

    fake_resp = SimpleNamespace(
        status="completed",
        usage=SimpleNamespace(
            input_tokens=1_000,
            output_tokens=250,
            input_tokens_details=SimpleNamespace(cached_tokens=200),
            output_tokens_details=SimpleNamespace(reasoning_tokens=150),
        ),
        output=[
            SimpleNamespace(
                type="function_call",
                name="exec_python",
                arguments=json.dumps({"code": "print(len(splats['means']))", "reasoning": "count"}),
            )
        ],
        output_text="",
    )
    act = astra._parse_responses_api(fake_resp)
    assert act.action == "exec"
    assert act.code == "print(len(splats['means']))"
    summary = astra.usage_summary()
    assert summary["input_tokens"] == 1_000
    assert summary["output_tokens"] == 250
    assert summary["cached_input_tokens"] == 200
    assert summary["reasoning_tokens"] == 150
    assert summary["cost_usd"] == pytest.approx(0.01648, abs=1e-6)


def test_load_dotenv_if_present_respects_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export TEST_SPLAT_KEY_A='from_dotenv'\n"
        'TEST_SPLAT_KEY_B="quoted_value"\n'
        "TEST_SPLAT_EMPTY=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_SPLAT_KEY_A", "already_set")
    monkeypatch.delenv("TEST_SPLAT_KEY_B", raising=False)
    monkeypatch.delenv("TEST_SPLAT_EMPTY", raising=False)

    loaded = load_dotenv_if_present(env_file)
    assert loaded == {"TEST_SPLAT_KEY_B": "quoted_value"}
    assert "TEST_SPLAT_KEY_A" not in loaded


def test_real_sdks_signature_bound_contract_all_four_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind EVERY adapter kwarg against the REAL installed SDK signatures ($0 spend)."""
    anthropic = pytest.importorskip("anthropic")
    genai = pytest.importorskip("google.genai")
    pytest.importorskip("openai")
    from openai.resources.chat.completions.completions import Completions
    from openai.resources.responses.responses import Responses

    real_oa_resp_sig = inspect.signature(Responses.create)
    real_oa_chat_sig = inspect.signature(Completions.create)
    real_ant_sig = inspect.signature(anthropic.resources.messages.Messages.create)
    real_gem_sig = inspect.signature(genai.models.Models.generate_content)

    png = _write_dummy_png(tmp_path / "render.png", size=64)
    history = [
        TurnObservation(turn_index=0, role="system", text="Repair the scene."),
        TurnObservation(turn_index=1, role="assistant", text="Tool call `render_scene`"),
        TurnObservation(turn_index=1, role="tool", text="Rendered view #1", image_path=png),
    ]
    captured: dict[str, Any] = {}

    # 1. OpenAI GPT-6.3 Astra (Responses API)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")

    def fake_responses_create(self: Any, **kwargs: Any) -> Any:
        real_oa_resp_sig.bind(self, **kwargs)
        captured["openai_responses"] = kwargs
        return SimpleNamespace(
            status="completed",
            usage=SimpleNamespace(input_tokens=500, output_tokens=100),
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="finish",
                    arguments=json.dumps({"answer": "ok"}),
                )
            ],
            output_text="",
        )

    monkeypatch.setattr(Responses, "create", fake_responses_create)
    oa = create_adapter("openai:gpt-6.3-astra", reasoning_effort="medium", max_cost_usd=1.0)
    assert oa.next_action("Repair", history).action == "finish"
    assert "temperature" not in captured["openai_responses"]
    assert captured["openai_responses"]["parallel_tool_calls"] is False
    assert captured["openai_responses"]["reasoning"] == {"effort": "medium"}

    # 2. Fireworks Kimi K3.1 Pro (Chat Completions)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-test-fake")

    def fake_chat_create(self: Any, **kwargs: Any) -> Any:
        real_oa_chat_sig.bind(self, **kwargs)
        captured["fireworks_chat"] = kwargs
        if kwargs.get("stream"):
            return [
                SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=400, completion_tokens=80),
                    choices=[
                        SimpleNamespace(
                            finish_reason="tool_calls",
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        index=0,
                                        function=SimpleNamespace(
                                            name="finish",
                                            arguments=json.dumps({"answer": "fw ok"}),
                                        ),
                                    )
                                ],
                            ),
                        )
                    ],
                )
            ]
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=400, completion_tokens=80),
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="finish",
                                    arguments=json.dumps({"answer": "fw ok"}),
                                )
                            )
                        ],
                    ),
                )
            ],
        )

    monkeypatch.setattr(Completions, "create", fake_chat_create)
    fw = create_adapter("fireworks:kimi-k3p1-pro", max_cost_usd=1.0)
    assert fw.next_action("Repair", history).action == "finish"
    assert "max_tokens" in captured["fireworks_chat"]
    assert "max_completion_tokens" not in captured["fireworks_chat"]
    assert captured["fireworks_chat"]["parallel_tool_calls"] is False
    assert captured["fireworks_chat"]["stream"] is True

    # 3. Anthropic Claude Opus 5.5 (strictly validates NO `temperature` in anthropic 2.20!)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-fake")

    def fake_ant_create(self: Any, **kwargs: Any) -> Any:
        real_ant_sig.bind(self, **kwargs)
        captured["anthropic"] = kwargs
        return SimpleNamespace(
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=450, output_tokens=90),
            content=[SimpleNamespace(type="tool_use", name="finish", input={"answer": "ant ok"})],
        )

    monkeypatch.setattr(anthropic.resources.messages.Messages, "create", fake_ant_create)
    ant = create_adapter("anthropic:claude-opus-5-5", reasoning_effort="medium", max_cost_usd=1.0)
    assert ant.next_action("Repair", history).action == "finish"
    assert "temperature" not in captured["anthropic"]
    assert captured["anthropic"]["cache_control"] == {"type": "ephemeral"}
    assert captured["anthropic"]["output_config"] == {"effort": "medium"}
    assert captured["anthropic"]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }

    # 4. Google Gemini 4 Neon (GenAI SDK signature + Pydantic config validation)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-fake")

    def fake_gem_generate(self: Any, **kwargs: Any) -> Any:
        real_gem_sig.bind(self, **kwargs)
        captured["gemini"] = kwargs
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=SimpleNamespace(
                prompt_token_count=600,
                candidates_token_count=50,
                thoughts_token_count=150,
            ),
            function_calls=[SimpleNamespace(name="finish", args={"answer": "gem ok"})],
            text=None,
        )

    monkeypatch.setattr(genai.models.Models, "generate_content", fake_gem_generate)
    gem = GeminiAdapter(model_id="gemini-4-neon", max_cost_usd=1.0, thinking_level="medium")
    assert gem.next_action("Repair", history).action == "finish"
    cfg = captured["gemini"]["config"]
    assert cfg.temperature is None
    assert cfg.thinking_config is not None
    assert len(captured["gemini"]["contents"]) == 3
    assert gem.usage_summary()["output_tokens"] == 200

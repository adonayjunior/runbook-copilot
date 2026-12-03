from types import SimpleNamespace

import pytest

from runbook_copilot.llm import build_llm

anthropic = pytest.importorskip("anthropic")


def fake_client(stop_reason: str, text: str, seen: dict):
    def create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            stop_reason=stop_reason,
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=11, output_tokens=4),
        )

    messages = SimpleNamespace(create=create)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))


@pytest.mark.parametrize(("stop_reason", "refused"), [("end_turn", False), ("refusal", True)])
def test_adapter_maps_response_and_usage(stop_reason: str, refused: bool) -> None:
    from runbook_copilot.llm_anthropic import AnthropicLLM

    seen: dict = {}
    llm = AnthropicLLM(client=fake_client(stop_reason, "{}", seen))
    response = llm.complete("system", "user")
    assert response.provider_refused is refused
    assert response.text == ("" if refused else "{}")
    assert (response.input_tokens, response.output_tokens) == (11, 4)
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["fallbacks"] == "default"


def test_environment_selects_the_adapter(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    llm = build_llm({"LLM_PROVIDER": "anthropic", "LLM_MODEL": "some-model"})
    assert (llm.provider, llm.model) == ("anthropic", "some-model")

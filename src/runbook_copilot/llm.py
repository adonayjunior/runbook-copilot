"""LLM providers behind one small interface, selected by environment variables."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import httpx

# Contract shared by every provider and validated again in answering.py.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "refused": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["document_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["refused", "answer", "citations"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    """The provider could not produce a response (network, auth, quota, bad payload)."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    provider_refused: bool = False


class LLMClient(Protocol):
    provider: str
    model: str
    simulated: bool

    def complete(self, system: str, user: str) -> LLMResponse: ...


class MockLLM:
    """Deterministic stand-in for CI. It exercises the pipeline, not model quality."""

    provider = "mock"
    model = "mock"
    simulated = True

    def complete(self, system: str, user: str) -> LLMResponse:
        sources = json.loads(user)["sources"]
        first = sources[0]
        quote = first["content"].split(". ")[0].strip()
        return LLMResponse(
            text=json.dumps(
                {
                    "refused": False,
                    "answer": quote,
                    "citations": [{"document_id": first["document_id"], "quote": quote}],
                }
            )
        )


class OpenAICompatibleLLM:
    """Any `/chat/completions` endpoint: OpenAI, Azure OpenAI v1, Ollama, vLLM and others."""

    provider = "openai_compatible"
    simulated = False

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def complete(self, system: str, user: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self._client.post("chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            usage = body.get("usage") or {}
            return LLMResponse(
                text=choice["message"].get("content") or "",
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                provider_refused=choice.get("finish_reason") == "content_filter",
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError(f"{type(error).__name__}: {error}") from error


def build_llm(environment: Mapping[str, str] | None = None) -> LLMClient:
    env = os.environ if environment is None else environment
    provider = env.get("LLM_PROVIDER", "mock").strip().lower()
    if provider == "mock":
        return MockLLM()
    if provider == "openai_compatible":
        model = env.get("LLM_MODEL")
        if not model:
            raise ValueError("LLM_MODEL is required when LLM_PROVIDER=openai_compatible")
        return OpenAICompatibleLLM(
            model=model,
            base_url=env.get("LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=env.get("LLM_API_KEY"),
        )
    if provider == "anthropic":
        from runbook_copilot.llm_anthropic import DEFAULT_MODEL, AnthropicLLM

        return AnthropicLLM(model=env.get("LLM_MODEL") or DEFAULT_MODEL)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (mock, openai_compatible, anthropic)")


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens. Supplied by the operator because prices change."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


def pricing_from_env(environment: Mapping[str, str] | None = None) -> Pricing | None:
    env = os.environ if environment is None else environment
    values = (env.get("LLM_PRICE_INPUT_PER_MTOK"), env.get("LLM_PRICE_OUTPUT_PER_MTOK"))
    if not all(values):
        return None
    return Pricing(float(values[0]), float(values[1]))

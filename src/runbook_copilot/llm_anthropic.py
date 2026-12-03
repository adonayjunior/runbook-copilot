"""Claude provider through the official SDK (optional extra: `.[anthropic]`)."""

from runbook_copilot.llm import ANSWER_SCHEMA, LLMError, LLMResponse

DEFAULT_MODEL = "claude-opus-5-5"
# Models for which a server-side retry after a safety refusal is requested.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2"}


class AnthropicLLM:
    provider = "anthropic"
    simulated = False

    def __init__(self, model: str = DEFAULT_MODEL, client: object | None = None) -> None:
        try:
            import anthropic
        except ImportError as error:
            raise RuntimeError(
                "LLM_PROVIDER=anthropic needs the optional extra: pip install -e '.[anthropic]'"
            ) from error
        self.model = model
        self._sdk = anthropic
        # Credentials are resolved by the SDK; this project never reads or stores them.
        self._client = client or anthropic.Anthropic()

    def complete(self, system: str, user: str) -> LLMResponse:
        request = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
        }
        try:
            if self.model in _FALLBACK_MODELS:
                message = self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
                )
            else:
                message = self._client.messages.create(**request)
        except self._sdk.AnthropicError as error:
            raise LLMError(f"{type(error).__name__}: {error}") from error
        refused = message.stop_reason == "refusal"
        text = "" if refused else "".join(b.text for b in message.content if b.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            provider_refused=refused,
        )

"""Create a model provider from settings."""

from __future__ import annotations

from ratchet.config import ProviderName, RatchetSettings
from ratchet.errors import ConfigError
from ratchet.models.base import ModelProvider
from ratchet.models.pricing import set_price
from ratchet.models.providers import AnthropicProvider, GeminiProvider, OpenAICompatibleProvider, OpenAIProvider
from ratchet.models.retry import RetryPolicy
from ratchet.models.scripted import Script, ScriptedModel

DEFAULT_MODELS: dict[ProviderName, str] = {
    "scripted": "scripted",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.5-flash-lite",
    "openai_compatible": "",
}
"""Default cheap, current models (verified 2026-12-05, see docs/research-notes.md)."""

_KEY_HINTS: dict[str, str] = {
    "anthropic": "Set ANTHROPIC_API_KEY in .env (get one at https://platform.claude.com/).",
    "openai": "Set OPENAI_API_KEY in .env (get one at https://platform.openai.com/api-keys).",
    "gemini": "Set GEMINI_API_KEY in .env (get one at https://aistudio.google.com/apikey).",
}


def create_provider(
    settings: RatchetSettings, script: Script | None = None, provider: ProviderName | None = None, model_override: str | None = None
) -> ModelProvider:
    """Build the provider selected by ``settings`` (or ``provider``).

    Args:
        settings: Loaded settings.
        script: Script used when the provider is ``scripted``.
        provider: Override the provider from settings.
        model_override: Optional model ID, independent of provider selection.

    Raises:
        ConfigError: If the provider needs an API key or model that is not set.

    """
    for model, (pin, pout) in settings.price_overrides.items():
        set_price(model, pin, pout)
    name = provider or settings.provider
    retry = RetryPolicy(max_attempts=settings.max_retries, timeout_s=settings.timeout_s)
    model = model_override or (settings.model if provider is None else None)
    if name == "scripted":
        if script is None:
            raise ConfigError("The scripted provider needs a script.", hint="Pass a domain's scripted policy.")
        return ScriptedModel(script)
    if name == "anthropic":
        key = _key(settings.anthropic_api_key, name)
        return AnthropicProvider(model or settings.anthropic_model, api_key=key, retry=retry)
    if name == "openai":
        key = _key(settings.openai_api_key, name)
        return OpenAIProvider(model or settings.openai_model, api_key=key, retry=retry)
    if name == "gemini":
        key = _key(settings.gemini_api_key, name)
        return GeminiProvider(model or settings.gemini_model, api_key=key, retry=retry)
    compat_model = model or settings.openai_compat_model
    if not compat_model:
        raise ConfigError(
            "No model set for the OpenAI-compatible provider.",
            hint="Set RATCHET_OPENAI_COMPAT_MODEL in .env, e.g. the name of a model you pulled with `ollama pull`.",
        )
    key = settings.openai_compat_api_key.get_secret_value() if settings.openai_compat_api_key else None
    return OpenAICompatibleProvider(compat_model, base_url=settings.openai_compat_base_url, api_key=key, retry=retry)


def _key(secret: object, provider: str) -> str:
    from pydantic import SecretStr

    if not isinstance(secret, SecretStr) or not secret.get_secret_value():
        raise ConfigError(f"No API key configured for provider '{provider}'.", hint=_KEY_HINTS[provider])
    return secret.get_secret_value()

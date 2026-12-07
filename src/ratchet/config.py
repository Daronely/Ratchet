"""Settings read from environment variables and an optional ``.env`` file.

Every setting is optional. With an empty ``.env`` Ratchet runs fully offline on
the deterministic scripted model. See ``.env.example`` for documentation of
each variable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ProviderName = Literal["scripted", "anthropic", "openai", "gemini", "openai_compatible"]

PLACEHOLDER_API_KEYS = frozenset({"ollama", "not-needed"})
"""Dummy keys for local servers that ignore them; not secrets, so not redacted."""


class RatchetSettings(BaseSettings):
    """All runtime settings. Field docs are mirrored in ``.env.example``."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    home: Path = Field(default=Path(".ratchet"), validation_alias="RATCHET_HOME")
    provider: ProviderName = Field(default="scripted", validation_alias="RATCHET_PROVIDER")
    model: str | None = Field(default=None, validation_alias="RATCHET_MODEL")
    proposer_provider: ProviderName | None = Field(default=None, validation_alias="RATCHET_PROPOSER_PROVIDER")
    proposer_model: str | None = Field(default=None, validation_alias="RATCHET_PROPOSER_MODEL")

    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    openai_compat_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_COMPAT_API_KEY")

    anthropic_model: str = Field(default="claude-haiku-5-5", validation_alias="RATCHET_ANTHROPIC_MODEL")
    openai_model: str = Field(default="gpt-6-luna", validation_alias="RATCHET_OPENAI_MODEL")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", validation_alias="RATCHET_GEMINI_MODEL")
    openai_compat_base_url: str = Field(default="http://localhost:11434/v1", validation_alias="OPENAI_COMPAT_BASE_URL")
    openai_compat_model: str | None = Field(default=None, validation_alias="RATCHET_OPENAI_COMPAT_MODEL")

    timeout_s: float = Field(default=60.0, gt=0, validation_alias="RATCHET_TIMEOUT_S")
    max_retries: int = Field(default=4, ge=1, le=10, validation_alias="RATCHET_MAX_RETRIES")
    max_cost_usd: float = Field(default=2.0, ge=0, validation_alias="RATCHET_MAX_COST_USD")

    redact_fields: Annotated[list[str], NoDecode] = Field(default_factory=list, validation_alias="RATCHET_REDACT_FIELDS")
    price_overrides: Annotated[dict[str, tuple[float, float]], NoDecode] = Field(
        default_factory=dict, validation_alias="RATCHET_PRICE_OVERRIDES"
    )

    otel_enabled: bool = Field(default=False, validation_alias="RATCHET_OTEL_ENABLED")
    langfuse_public_key: SecretStr | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str | None = Field(default=None, validation_alias="LANGFUSE_HOST")

    @field_validator("redact_fields", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return value

    @field_validator("price_overrides", mode="before")
    @classmethod
    def _parse_prices(cls, value: object) -> object:
        if isinstance(value, str):
            return json.loads(value) if value.strip() else {}
        return value

    @property
    def db_path(self) -> Path:
        """Path of the SQLite database holding journal, traces and proposals."""
        return self.home / "ratchet.db"

    def secret_values(self) -> list[str]:
        """All configured secret values, used by the redactor."""
        secrets = [
            self.anthropic_api_key,
            self.openai_api_key,
            self.gemini_api_key,
            self.openai_compat_api_key,
            self.langfuse_public_key,
            self.langfuse_secret_key,
        ]
        values = [s.get_secret_value() for s in secrets if s is not None and s.get_secret_value()]
        # Ollama ignores the key, and its docs use the placeholder "ollama". Treating that word as a
        # secret would redact every mention of Ollama in traces and CLI output, so placeholders are skipped.
        values = [v for v in values if v.strip().lower() not in PLACEHOLDER_API_KEYS]
        # Values in OTEL_EXPORTER_OTLP_HEADERS ("key=value,key2=value2") are usually credentials.
        for pair in os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "").split(","):
            _, sep, value = pair.partition("=")
            if sep and value.strip():
                values.append(value.strip())
        return values

    def resolved_model(self) -> str:
        """The model ID that will be used for the selected provider."""
        if self.model:
            return self.model
        return {
            "scripted": "scripted",
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "gemini": self.gemini_model,
            "openai_compatible": self.openai_compat_model or "",
        }[self.provider]


def load_settings(env_file: Path | None = None) -> RatchetSettings:
    """Load settings from the environment and ``env_file`` (default ``./.env``)."""
    if env_file is not None:
        return RatchetSettings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
    return RatchetSettings()

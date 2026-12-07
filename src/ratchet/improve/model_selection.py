"""Resolve optional model overrides for the improvement proposer."""

from ratchet.config import ProviderName, RatchetSettings


def proposer_override(
    settings: RatchetSettings,
    agent_provider: ProviderName,
    agent_model: str,
    provider: ProviderName | None,
    model: str | None,
) -> tuple[ProviderName, str | None] | None:
    """Return proposer settings, or None when the agent model should be reused."""
    if not any((provider, model, settings.proposer_provider, settings.proposer_model)):
        return None
    resolved_provider = provider or settings.proposer_provider or agent_provider
    resolved_model = model or settings.proposer_model
    if resolved_model is None and resolved_provider == agent_provider:
        resolved_model = agent_model
    return resolved_provider, resolved_model

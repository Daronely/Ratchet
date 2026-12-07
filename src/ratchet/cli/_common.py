"""Shared CLI helpers: global state, output and error handling."""

from __future__ import annotations

import getpass
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from ratchet.config import ProviderName, load_settings
from ratchet.core.agent import RunResult
from ratchet.domain import Domain, load_domain
from ratchet.errors import ConfigError
from ratchet.evals.runner import EvalReport
from ratchet.models.base import ModelProvider
from ratchet.models.budget import BudgetedModel, CostBudget
from ratchet.models.scripted import ScriptedModel
from ratchet.report import SCRIPTED_NOTE
from ratchet.workspace import Workspace

console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

PROVIDERS: tuple[ProviderName, ...] = ("scripted", "anthropic", "openai", "gemini", "openai_compatible")


@dataclass
class State:
    """Options shared by every command."""

    home: Path | None = None
    env_file: Path | None = None
    debug: bool = False
    _ws: Workspace | None = field(default=None, repr=False)

    def workspace(self) -> Workspace:
        """The workspace for this invocation (opened lazily)."""
        if self._ws is None:
            settings = load_settings(self.env_file)
            self._ws = Workspace(self.home, settings).ensure()
        return self._ws

    def close(self) -> None:
        """Close the workspace if it was opened."""
        if self._ws is not None:
            self._ws.close()
            self._ws = None


state = State()


def domain_of(ref: str) -> Domain:
    """Load a domain by name or ``module:attribute``."""
    return load_domain(ref)


def provider_of(value: str | None) -> ProviderName | None:
    """Validate a ``--provider`` option."""
    if value is None:
        return None
    if value not in PROVIDERS:
        raise ConfigError(f"Unknown provider '{value}'.", hint=f"Use one of: {', '.join(PROVIDERS)}.")
    return value


def make_model(
    ws: Workspace,
    domain: Domain,
    provider: str | None,
    model: str | None,
    max_cost: float | None,
    *,
    budget: CostBudget | None = None,
) -> ModelProvider:
    """Build a model provider; real providers get the cost cap."""
    m = ws.model(domain, provider=provider_of(provider), model=model)
    if m.name == "scripted":
        return m
    cap = max_cost if max_cost is not None else ws.settings.max_cost_usd
    return BudgetedModel(m, cap, budget=budget)


def whoami() -> str:
    """Name recorded as the human decision maker (``--by`` overrides)."""
    try:
        return os.environ.get("RATCHET_USER") or getpass.getuser()
    except OSError:  # pragma: no cover - no login name available
        return "unknown"


def scripted_note(provider: str) -> None:
    """Print the honesty note for scripted runs."""
    if provider == "scripted":
        console.print(f"[dim]{SCRIPTED_NOTE}[/dim]")


def print_run(result: RunResult) -> None:
    """Show the outcome of one run."""
    colour = {"completed": "green", "escalated": "yellow", "awaiting_approval": "cyan"}.get(result.status.value, "red")
    console.print(
        f"Run [bold]{result.run_id}[/bold]: [{colour}]{result.status.value}[/{colour}]" + (f" ({result.reason})" if result.reason else "")
    )
    t = Table("step", "tool", "arguments", "outcome", show_edge=False)
    for c in result.tool_calls:
        outcome = c.policy if c.policy and c.policy != "allow" else ("error: " + c.error if c.error else "ok")
        if c.reconciled:
            outcome += " (reconciled from journal)"
        t.add_row(str(c.step), c.name, _short(c.args), outcome)
    if result.tool_calls:
        console.print(t)
    if result.final_text:
        console.print(f"[bold]Final reply:[/bold] {result.final_text}")
    console.print(
        f"[dim]{result.steps} steps, {result.model_calls} model calls, {result.tokens} tokens, ${result.cost_usd:.4f}"
        f"{', resumed' if result.resumed else ''}[/dim]"
    )
    if result.pending_approval:
        console.print(
            f"\nWaiting for a human: [bold]ratchet approvals approve {result.pending_approval}[/bold] "
            f"(or reject), then [bold]ratchet resume {result.run_id}[/bold]."
        )


def print_eval(report: EvalReport) -> None:
    """Metrics table for an eval report."""
    t = Table("split", "tasks", "attempts", "success [95% CI]", "pass@k", "pass^k", "mean tokens", "mean cost", "diverged")
    for split, m in report.metrics.items():
        k = max(m.pass_hat_k) if m.pass_hat_k else 1
        t.add_row(
            split,
            str(m.tasks),
            str(m.attempts),
            m.success.fmt(),
            f"{m.pass_at_k.get(k, 0) * 100:.1f}%",
            f"{m.pass_hat_k.get(k, 0) * 100:.1f}%",
            f"{m.mean_tokens:.0f}",
            f"${m.mean_cost_usd:.4f}",
            str(m.diverged),
        )
    console.print(t)


def print_markdown(text: str) -> None:
    """Render Markdown in the terminal."""
    console.print(Markdown(text))


def _short(value: Any, limit: int = 70) -> str:
    text = ", ".join(f"{k}={v}" for k, v in value.items()) if isinstance(value, dict) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "..."


def scripted_model(domain: Domain) -> ScriptedModel:
    """The domain's deterministic offline model."""
    script = domain.scripted_policy()
    if script is None:
        raise ConfigError(
            f"Domain '{domain.name}' has no scripted policy, so it cannot run offline.", hint="Pass --provider to use a real model."
        )
    return ScriptedModel(script)

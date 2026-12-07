"""A spending cap for real model calls."""

from __future__ import annotations

import threading

from ratchet.errors import CostCapExceededError
from ratchet.models.base import ModelProvider, ModelRequest, ModelResponse


class CostBudget:
    """A thread-safe spending ledger shared by related model calls."""

    def __init__(self, max_cost_usd: float) -> None:
        self.max_cost_usd = max_cost_usd
        self.spent_usd = 0.0
        self.calls = 0
        self._lock = threading.Lock()

    def check(self) -> None:
        """Raise when the shared spending limit has been reached."""
        with self._lock:
            if self.spent_usd >= self.max_cost_usd:
                raise CostCapExceededError(
                    f"Cost cap reached: ${self.spent_usd:.4f} spent of ${self.max_cost_usd:.2f}.",
                    hint="Raise RATCHET_MAX_COST_USD (or pass --max-cost) if you want to spend more.",
                )

    def record(self, cost_usd: float) -> None:
        """Record a completed model call's reported cost."""
        with self._lock:
            self.spent_usd += cost_usd
            self.calls += 1


class BudgetedModel:
    """Wrap a provider and stop calling once the budget has been spent.

    The check happens before each call, so spending can exceed the cap by at
    most the cost of one call. Wrappers can share a :class:`CostBudget` so
    multiple providers draw from one limit. Costs come from provider responses
    (token counts times the price table; see :mod:`ratchet.models.pricing`).

    Args:
        inner: The provider to wrap.
        max_cost_usd: Cap in US dollars, used when no shared budget is supplied.
        budget: Shared budget used to aggregate costs across model wrappers.

    """

    def __init__(self, inner: ModelProvider, max_cost_usd: float | None = None, *, budget: CostBudget | None = None) -> None:
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        if budget is None and max_cost_usd is None:
            raise ValueError("max_cost_usd is required when no shared budget is provided")
        self.budget = budget or CostBudget(max_cost_usd or 0.0)

    @property
    def max_cost_usd(self) -> float:
        """Maximum shared spend."""
        return self.budget.max_cost_usd

    @property
    def spent_usd(self) -> float:
        """Total spend across all models sharing this budget."""
        return self.budget.spent_usd

    @property
    def calls(self) -> int:
        """Total calls across all models sharing this budget."""
        return self.budget.calls

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Call the wrapped model unless the cap has been reached."""
        self.budget.check()
        response = self.inner.complete(request)
        self.budget.record(response.cost_usd)
        return response

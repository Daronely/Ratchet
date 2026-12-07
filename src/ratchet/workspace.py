"""A Ratchet workspace: everything under ``RATCHET_HOME`` (default ``.ratchet/``).

Layout::

    .ratchet/
      ratchet.db          journal, effects, approvals, traces, recordings, proposals (SQLite, WAL)
      specs/<name>/       versioned harness specs (v0001.yaml, HEAD, history.jsonl)
      reports/            generated reports

The same database file is opened through two connections: one with
``synchronous=FULL`` for real runs (every journal write survives power loss)
and one with ``synchronous=NORMAL`` for evals, replays and demos, whose journals
are scratch data. SQLite applies the setting per connection.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ratchet.config import ProviderName, RatchetSettings, load_settings
from ratchet.domain import Domain
from ratchet.improve.store import ProposalStore
from ratchet.journal.store import SQLiteJournal
from ratchet.models.base import ModelProvider
from ratchet.models.factory import create_provider
from ratchet.observe.redact import Redactor
from ratchet.observe.tracer import SpanExporter, Tracer, TraceStore
from ratchet.replay.sandbox import RecordingStore
from ratchet.spec.model import HarnessSpec
from ratchet.spec.store import SpecStore
from ratchet.storage import Database

if TYPE_CHECKING:
    from collections.abc import Callable

    from ratchet.evals.runner import AttemptResult, EvalRunner


class Workspace:
    """Opens (and creates on demand) the stores of one Ratchet home directory.

    Args:
        home: Directory to use. Defaults to ``settings.home``.
        settings: Loaded settings (default: environment and ``.env``).

    """

    def __init__(self, home: Path | None = None, settings: RatchetSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self.home = Path(home) if home is not None else Path(self.settings.home)
        self._exporters: list[SpanExporter] = []
        self._otel: Any = None

    # ------------------------------------------------------------------ paths
    @property
    def db_path(self) -> Path:
        """The SQLite database file."""
        return self.home / "ratchet.db"

    @property
    def reports_dir(self) -> Path:
        """Where reports are written by default."""
        return self.home / "reports"

    def ensure(self) -> Workspace:
        """Create the directory layout if missing."""
        (self.home / "specs").mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        return self

    # ------------------------------------------------------------------ stores
    @cached_property
    def db(self) -> Database:
        """Connection for real runs (``synchronous=FULL``)."""
        self.ensure()
        return Database(self.db_path, durability="full")

    @cached_property
    def scratch_db(self) -> Database:
        """Connection for evals, replays and demos (``synchronous=NORMAL``)."""
        self.ensure()
        return Database(self.db_path, durability="normal")

    @cached_property
    def redactor(self) -> Redactor:
        """Redactor with the configured API keys and extra sensitive field names."""
        return Redactor(self.settings.secret_values(), self.settings.redact_fields)

    @cached_property
    def journal(self) -> SQLiteJournal:
        """Durable journal for real runs."""
        return SQLiteJournal(self.db)

    @cached_property
    def eval_journal(self) -> SQLiteJournal:
        """Journal for eval and replay attempts."""
        return SQLiteJournal(self.scratch_db)

    @cached_property
    def tracer(self) -> Tracer:
        """Tracer for real runs; exports to OpenTelemetry when ``RATCHET_OTEL_ENABLED`` is set."""
        return Tracer(self.db, self.redactor, self._otel_exporters())

    @cached_property
    def eval_tracer(self) -> Tracer:
        """Tracer for eval attempts (local store only)."""
        return Tracer(self.scratch_db, self.redactor)

    @cached_property
    def traces(self) -> TraceStore:
        """Read access to stored spans."""
        return TraceStore(self.db)

    @cached_property
    def specs(self) -> SpecStore:
        """Versioned harness specs."""
        self.ensure()
        return SpecStore(self.home / "specs")

    @cached_property
    def proposals(self) -> ProposalStore:
        """Improvement proposals and regression sets."""
        return ProposalStore(self.db)

    @cached_property
    def recordings(self) -> RecordingStore:
        """Recorded tool traces used by the replay sandbox."""
        return RecordingStore(self.scratch_db)

    # ------------------------------------------------------------------ helpers
    def spec_for(self, domain: Domain) -> HarnessSpec:
        """Current spec version for a domain; creates v1 from the domain's default spec if needed."""
        default = domain.default_spec()
        if not self.specs.exists(default.name):
            self.specs.init(default)
        return self.specs.current(default.name)

    def model(self, domain: Domain | None = None, provider: ProviderName | None = None, model: str | None = None) -> ModelProvider:
        """Model provider from settings; the scripted provider uses the domain's script."""
        script = domain.scripted_policy() if domain is not None else None
        return create_provider(self.settings, script=script, provider=provider, model_override=model)

    def eval_runner(
        self,
        domain: Domain,
        model: ModelProvider,
        *,
        judge: ModelProvider | None = None,
        progress: Callable[[AttemptResult], None] | None = None,
    ) -> EvalRunner:
        """An eval runner wired to this workspace's scratch journal and recordings."""
        from ratchet.evals.runner import EvalRunner

        return EvalRunner(
            domain,
            model,
            journal=self.eval_journal,
            tracer=self.eval_tracer,
            recordings=self.recordings,
            redactor=self.redactor,
            judge=judge,
            progress=progress,
        )

    def close(self) -> None:
        """Flush exporters and close database connections."""
        if self._otel is not None:
            self._otel.shutdown()
        for name in ("db", "scratch_db"):
            if name in self.__dict__:
                self.__dict__[name].close()

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _otel_exporters(self) -> list[SpanExporter]:
        if not self.settings.otel_enabled:
            return []
        from ratchet.observe.otel import OTelBridge

        self._otel = OTelBridge.from_settings(self.settings)
        return [self._otel]

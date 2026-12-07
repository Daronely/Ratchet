"""Model providers against mocked SDK clients, plus retry, pricing, budget, factory and config."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace as Ns
from typing import Any

import pytest

from ratchet.config import RatchetSettings, load_settings
from ratchet.errors import ConfigError, CostCapExceededError, ModelError, RateLimitError, TransientError
from ratchet.models.base import Message, ModelRequest, ModelResponse, ToolCall, ToolResult, ToolSpec, Usage
from ratchet.models.budget import BudgetedModel, CostBudget
from ratchet.models.factory import create_provider
from ratchet.models.pricing import cost_usd, get_price, known_models, set_price
from ratchet.models.providers import (
    SUMMARY_PREFIX,
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
    _parse_args,
    _status_classifier,
)
from ratchet.models.retry import RetryPolicy, call_with_retries
from ratchet.models.scripted import ScriptedModel

CONVERSATION = [
    Message(role="user", text="refund O1"),
    Message(role="assistant", text="checking", tool_calls=[ToolCall(id="c1", name="lookup", arguments={"id": "O1"})]),
    Message(role="user", tool_results=[ToolResult(call_id="c1", name="lookup", content='{"total": 5}')]),
    Message(role="summary", text="earlier: nothing"),
]
TOOLS = [ToolSpec(name="lookup", description="Look up.", parameters={"type": "object", "properties": {"id": {"type": "string"}}})]


def request() -> ModelRequest:
    return ModelRequest(model="", system="be careful", messages=CONVERSATION, tools=TOOLS, max_output_tokens=200)


class Recorder:
    """Stands in for an SDK method: records kwargs, fails a few times, then returns a canned value."""

    def __init__(self, value: Any, failures: list[Exception] | None = None) -> None:
        self.value, self.failures, self.calls = value, list(failures or []), []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.failures:
            raise self.failures.pop(0)
        return self.value


FAST = RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0)


class HTTPError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


def test_anthropic_provider_maps_messages_tools_and_usage() -> None:
    raw = Ns(
        content=[
            Ns(type="text", text="Let me "),
            Ns(type="text", text="look."),
            Ns(type="tool_use", id="t9", name="lookup", input={"id": "O1"}),
        ],
        usage=Ns(input_tokens=1000, output_tokens=200),
        model="claude-haiku-5-5",
        stop_reason="tool_use",
    )
    create = Recorder(raw, [HTTPError(529)])
    p = AnthropicProvider("claude-haiku-5-5", retry=FAST, client=Ns(messages=Ns(create=create)))
    resp = p.complete(request())
    sent = create.calls[-1]
    assert len(create.calls) == 2
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["system"] == "be careful"
    assert sent["tools"][0]["input_schema"]["properties"]["id"]["type"] == "string"
    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["user", "assistant", "user"]  # tool results and summary merged into one user turn
    last = sent["messages"][-1]["content"]
    assert last[0]["type"] == "tool_result"
    assert last[1]["text"].startswith(SUMMARY_PREFIX)
    assert resp.text == "Let me look."
    assert resp.tool_calls == [ToolCall(id="t9", name="lookup", arguments={"id": "O1"})]
    assert resp.provider == "anthropic"
    assert resp.usage.total == 1200
    assert resp.cost_usd == pytest.approx(cost_usd("claude-haiku-5-5", 1000, 200))


def test_openai_responses_provider() -> None:
    raw = Ns(
        output=[
            Ns(type="reasoning"),
            Ns(type="message", content=[Ns(type="output_text", text="ok"), Ns(type="refusal")]),
            Ns(type="function_call", call_id="fc1", name="lookup", arguments='{"id": "O1"}'),
        ],
        usage=Ns(input_tokens=10, output_tokens=5),
        model="gpt-6-luna",
        status="completed",
    )
    create = Recorder(raw)
    resp = OpenAIProvider("gpt-6-luna", retry=FAST, client=Ns(responses=Ns(create=create))).complete(request())
    sent = create.calls[0]
    assert sent["store"] is False
    assert sent["instructions"] == "be careful"
    assert sent["tools"][0]["type"] == "function"
    kinds = [i.get("type", i.get("role")) for i in sent["input"]]
    assert kinds == ["user", "assistant", "function_call", "function_call_output", "user"]
    assert resp.text == "ok"
    assert resp.tool_calls[0].arguments == {"id": "O1"}
    assert resp.usage.total == 15
    no_usage = Ns(output=[], usage=None, model="gpt-6-luna", status="completed")
    assert OpenAIProvider("gpt-6-luna", client=Ns(responses=Ns(create=Recorder(no_usage)))).complete(request()).usage.total == 0


def test_openai_compatible_chat_completions_provider() -> None:
    tc = Ns(id="x1", function=Ns(name="lookup", arguments='{"id": "O2"}'))
    raw = Ns(
        choices=[Ns(message=Ns(content=None, tool_calls=[tc]), finish_reason="tool_calls")],
        usage=Ns(prompt_tokens=3, completion_tokens=4),
        model="llama",
    )
    create = Recorder(raw)
    resp = OpenAICompatibleProvider("llama", retry=FAST, client=Ns(chat=Ns(completions=Ns(create=create)))).complete(request())
    msgs = create.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "lookup"
    assert msgs[4]["content"].startswith(SUMMARY_PREFIX)
    assert resp.text == ""
    assert resp.tool_calls[0].arguments == {"id": "O2"}
    assert resp.cost_usd == 0.0


def test_gemini_provider_with_real_types_and_fake_client() -> None:
    pytest.importorskip("google.genai")
    raw = Ns(
        function_calls=[Ns(id=None, name="lookup", args={"id": "O3"})],
        candidates=[Ns(content=Ns(parts=[Ns(text="thinking", thought=True), Ns(text="answer", thought=False)]))],
        usage_metadata=Ns(prompt_token_count=7, candidates_token_count=2, thoughts_token_count=3),
    )
    gen = Recorder(raw)
    resp = GeminiProvider("gemini-3.5-flash-lite", retry=FAST, client=Ns(models=Ns(generate_content=gen))).complete(request())
    sent = gen.calls[0]
    assert sent["model"] == "gemini-3.5-flash-lite"
    assert [c.role for c in sent["contents"]] == ["user", "model", "user", "user"]
    assert sent["config"].automatic_function_calling.disable is True
    assert resp.text == "answer"
    assert resp.tool_calls == [ToolCall(id="call_0", name="lookup", arguments={"id": "O3"})]
    assert resp.usage.output_tokens == 5


def test_status_classifier_and_retry_policy() -> None:
    class RLError(Exception):
        response = Ns(headers={"retry-after": "1.5"})

    classify = _status_classifier((RLError,))
    rl = classify(RLError("slow down"))
    assert isinstance(rl, RateLimitError)
    assert rl.retry_after_s == 1.5
    assert isinstance(classify(HTTPError(429)), RateLimitError)
    assert isinstance(classify(HTTPError(503)), TransientError)
    assert isinstance(classify(HTTPError(408)), TransientError)
    assert classify(HTTPError(400)) is None

    class ReadTimeoutError(Exception):
        pass

    assert isinstance(classify(ReadTimeoutError()), TransientError)
    assert classify(ValueError()) is None
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=4.0)
    rng = random.Random(0)
    assert all(0 <= policy.delay(a, rng) <= min(4.0, 2 ** (a - 1)) for a in range(1, 8))
    assert policy.delay(1, rng, retry_after_s=3.0) >= 3.0
    assert policy.delay(1, rng, retry_after_s=99) <= 4.0


def test_call_with_retries_gives_up_with_model_error() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def always_503() -> None:
        calls["n"] += 1
        raise HTTPError(503)

    with pytest.raises(ModelError, match="Model call failed"):
        call_with_retries(always_503, FAST, classify=_status_classifier(()), sleep=sleeps.append)
    assert calls["n"] == 3
    assert len(sleeps) == 2

    def bad_request() -> None:
        calls["n"] += 1
        raise HTTPError(400)

    calls["n"] = 0
    with pytest.raises(ModelError, match="HTTPError"):
        call_with_retries(bad_request, FAST, classify=_status_classifier(()), sleep=sleeps.append)
    assert calls["n"] == 1


def test_parse_args() -> None:
    assert _parse_args(None) == {}
    assert _parse_args("") == {}
    assert _parse_args({"a": 1}) == {"a": 1}
    with pytest.raises(ModelError, match="malformed"):
        _parse_args("{not json")
    with pytest.raises(ModelError, match="not a JSON object"):
        _parse_args("[1, 2]")


def test_pricing() -> None:
    assert get_price("nope") is None
    assert cost_usd("nope", 10**6, 10**6) == 0.0
    set_price("local-test-model", 1.0, 2.0)
    assert cost_usd("local-test-model", 1_000_000, 500_000) == pytest.approx(2.0)
    assert "local-test-model" in known_models()
    assert cost_usd("scripted", 10**9, 10**9) == 0.0


class Paid:
    name, model = "fake", "m"

    def complete(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(text="x", usage=Usage(input_tokens=1), cost_usd=0.4)


def test_budgeted_model_stops_at_the_cap() -> None:
    b = BudgetedModel(Paid(), max_cost_usd=1.0)
    for _ in range(3):
        b.complete(request())
    assert b.calls == 3
    assert b.spent_usd == pytest.approx(1.2)
    with pytest.raises(CostCapExceededError, match="Cost cap"):
        b.complete(request())
    assert b.name == "fake"
    assert b.model == "m"


def test_agent_and_proposer_share_one_cost_cap() -> None:
    budget = CostBudget(0.7)
    agent = BudgetedModel(Paid(), budget=budget)
    proposer = BudgetedModel(Paid(), budget=budget)
    agent.complete(request())
    proposer.complete(request())
    assert agent.spent_usd == pytest.approx(0.8)
    assert proposer.calls == 2
    with pytest.raises(CostCapExceededError, match="Cost cap"):
        agent.complete(request())


def test_provider_model_override_is_used_with_explicit_provider() -> None:
    pytest.importorskip("anthropic")
    settings = RatchetSettings.model_validate({"ANTHROPIC_API_KEY": "sk-ant-test-0000000000"})
    model = create_provider(settings, provider="anthropic", model_override="proposer-model")
    assert model.model == "proposer-model"


def test_proposer_override_inherits_only_the_agent_model() -> None:
    from ratchet.improve.model_selection import proposer_override

    settings = RatchetSettings.model_validate({"RATCHET_MODEL": "environment-model"})
    assert proposer_override(settings, "anthropic", "actual-agent-model", None, None) is None
    assert proposer_override(settings, "anthropic", "actual-agent-model", "anthropic", None) == (
        "anthropic",
        "actual-agent-model",
    )
    assert proposer_override(settings, "anthropic", "actual-agent-model", "openai", None) == ("openai", None)


def test_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    def script(r: ModelRequest) -> ModelResponse:
        return ModelResponse(text="hi")

    assert isinstance(create_provider(RatchetSettings(), script=script), ScriptedModel)
    with pytest.raises(ConfigError, match="needs a script"):
        create_provider(RatchetSettings())
    for name in ("anthropic", "openai", "gemini"):
        with pytest.raises(ConfigError, match="No API key"):
            create_provider(RatchetSettings(), provider=name)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="No model set"):
        create_provider(RatchetSettings(), provider="openai_compatible")
    pytest.importorskip("anthropic")
    pytest.importorskip("openai")
    s = RatchetSettings.model_validate(
        {
            "ANTHROPIC_API_KEY": "sk-ant-test-0000000000",
            "OPENAI_API_KEY": "sk-test-000000000000000000",
            "GEMINI_API_KEY": "AIza-test",
            "RATCHET_OPENAI_COMPAT_MODEL": "llama3",
            "RATCHET_MODEL": "override-model",
            "RATCHET_PRICE_OVERRIDES": '{"llama3": [0.5, 0.5]}',
        }
    )
    a = create_provider(s, provider="anthropic")
    assert isinstance(a, AnthropicProvider)
    assert a.model == "claude-haiku-5-5"
    assert isinstance(create_provider(s, provider="openai"), OpenAIProvider)
    compat = create_provider(s, provider="openai_compatible")
    assert isinstance(compat, OpenAICompatibleProvider)
    assert compat.model == "llama3"
    assert get_price("llama3") is not None
    if pytest.importorskip("google.genai"):
        assert isinstance(create_provider(s, provider="gemini"), GeminiProvider)
    s2 = s.model_copy(update={"provider": "anthropic"})
    assert create_provider(s2).model == "override-model"


def test_settings(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "RATCHET_PROVIDER=anthropic\nANTHROPIC_API_KEY=sk-ant-abcdef123456\nRATCHET_REDACT_FIELDS=pin, iban\nGOOGLE_API_KEY=AIzaXYZ123\n",
        encoding="utf-8",
    )
    s = load_settings(env)
    assert s.provider == "anthropic"
    assert s.redact_fields == ["pin", "iban"]
    proposer = RatchetSettings.model_validate({"RATCHET_PROPOSER_PROVIDER": "openai", "RATCHET_PROPOSER_MODEL": "gpt-test"})
    assert proposer.proposer_provider == "openai"
    assert proposer.proposer_model == "gpt-test"
    assert s.resolved_model() == "claude-haiku-5-5"
    assert set(s.secret_values()) == {"sk-ant-abcdef123456", "AIzaXYZ123"}
    assert "sk-ant-abcdef123456" not in repr(s)
    assert s.db_path == Path(".ratchet") / "ratchet.db"
    assert RatchetSettings(_env_file=None).resolved_model() == "scripted"
    assert RatchetSettings.model_validate({"RATCHET_MODEL": "m"}).resolved_model() == "m"
    assert RatchetSettings.model_validate({"RATCHET_PRICE_OVERRIDES": ""}).price_overrides == {}
    with pytest.raises(ValueError):
        RatchetSettings.model_validate({"RATCHET_PROVIDER": "skynet"})


def test_generic_environment_variables_do_not_leak_into_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only RATCHET_-prefixed (and documented vendor) variables count; HOME, MODEL... must not."""
    for var, value in {"HOME": "/elsewhere", "MODEL": "evil", "PROVIDER": "openai", "TIMEOUT_S": "1"}.items():
        monkeypatch.setenv(var, value)
    s = RatchetSettings()
    assert s.home == Path(".ratchet")
    assert s.model is None
    assert s.provider == "scripted"
    assert s.timeout_s == 60.0

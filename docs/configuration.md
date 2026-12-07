# Configuration

Settings come from environment variables and an optional `.env` file (`--env-file` to choose another). Every setting is optional: with nothing set, Ratchet runs offline on the scripted model. The annotated list of every variable is `.env.example` in the repository root; the table below summarises it.

| Variable | Default | Meaning |
|---|---|---|
| `RATCHET_HOME` | `.ratchet` | Workspace directory. |
| `RATCHET_PROVIDER` | `scripted` | `scripted`, `anthropic`, `openai`, `gemini`, `openai_compatible`. |
| `RATCHET_MODEL` | (provider default) | Model ID override. |
| `RATCHET_PROPOSER_PROVIDER` | (agent provider) | Provider for the LLM proposer used by `ratchet improve`. |
| `RATCHET_PROPOSER_MODEL` | (agent model if providers match; otherwise provider default) | Model ID for the LLM proposer used by `ratchet improve`. |
| `RATCHET_TIMEOUT_S` | `60` | Per-call timeout for real models. |
| `RATCHET_MAX_RETRIES` | `4` | Attempts per model call (1-10). |
| `RATCHET_MAX_COST_USD` | `2.0` | Hard USD cap per command for real models. |
| `RATCHET_REDACT_FIELDS` | | Extra sensitive field names (comma-separated). |
| `RATCHET_PRICE_OVERRIDES` | | JSON `{"model": [in, out]}` USD per million tokens. |
| `ANTHROPIC_API_KEY`, `RATCHET_ANTHROPIC_MODEL` | `claude-haiku-5-5` | Anthropic. |
| `OPENAI_API_KEY`, `RATCHET_OPENAI_MODEL` | `gpt-6-luna` | OpenAI. |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `RATCHET_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Google Gemini. |
| `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_API_KEY`, `RATCHET_OPENAI_COMPAT_MODEL` | `http://localhost:11434/v1` | Any OpenAI-compatible endpoint; the default is a local Ollama server ([guide](guides/local-models-ollama.md)). The key may be empty; Ollama's placeholder `ollama` is not treated as a secret. |
| `RATCHET_OTEL_ENABLED` | `false` | Mirror spans to OpenTelemetry. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | | Langfuse OTLP export. |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS` | | Standard OTel exporter settings. |
| `RATCHET_DOMAIN`, `RATCHET_DEBUG`, `RATCHET_USER` | | Shell-only CLI conveniences (not read from `.env`). |
| `RATCHET_LIVE_TESTS` | `0` | Set to `1` to run `tests/live`. |

Keys are held as `SecretStr`, never printed (`ratchet doctor` shows only "set" or "not set"), and redacted from traces, reports, recordings, journal results and error messages. Generic variable names such as `HOME`, `MODEL` or `PROVIDER` are deliberately *not* read.

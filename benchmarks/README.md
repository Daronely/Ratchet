# Benchmarks

Three scripts. Each writes `results/<name>.json` (raw data plus the command, git commit, Ratchet and Python versions, platform and start time) and `results/<name>.md` (the tables). Never edit result files by hand; re-run the script.

| Script | What it measures | Needs keys? |
|---|---|---|
| `chaos_benchmark.py` | Ratchet's journaled runtime vs a naive restart-from-scratch loop under real subprocess crashes, kills and injected faults: completion, success, recovery (Wilson 95% CI), duplicate irreversible effects, unknown effects escalated, extra tokens and time. | No (scripted model) |
| `improve_benchmark.py` | Several iterations of the improvement loop; every version evaluated on train, validation and held-out with bootstrap CIs, pass^k, and a paired held-out change vs baseline. | No by default; `--proposer llm --provider ...` for real models; optionally use `--proposer-provider` and `--proposer-model` |
| `model_comparison.py` | The same spec, suite and seeds across real providers, with a total cost cap split between providers. `--dry-run` prints the plan and a cost estimate without calling anything. | Yes (except `--dry-run`) |

```bash
uv run python benchmarks/chaos_benchmark.py            # ~45-60 min on a laptop; --quick for a smoke run
uv run python benchmarks/improve_benchmark.py          # ~10-20 min
uv run python benchmarks/model_comparison.py --dry-run
```

Results produced with the scripted model are labelled **"Scripted model, demonstrates mechanics only"**: they show that the machinery works (no duplicate side effects, gating rejects bad candidates), not how any real model performs.

The results currently in `results/` and how to read them are described in [docs/benchmarks.md](../docs/benchmarks.md).

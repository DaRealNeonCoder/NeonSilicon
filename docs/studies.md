# Resumable neonExplore studies

Each trial evaluates one combination of stream count, clusters and engines
per cluster using the existing Grid schedule and package cost models. The
default 32 combinations are small enough to check exhaustively. Optuna's
[GridSampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GridSampler.html)
shuffles the legal combinations. Earlier scores do not steer the order.
The [offline report](frontier.md) compares designs only within a stream count.

## Start and resume

From the repository root on Linux or WSL, reuse the frontier environment or
create it once. Use Linux storage for large studies to reduce SQLite overhead.

```bash
/usr/bin/python3 -m venv ~/.cache/neon-frontier-venv
V=$HOME/.cache/neon-frontier-venv/bin/python
"$V" -m pip install -r tools/requirements-frontier.txt pytest
make study FRONTIER_PYTHON="$V" STUDY_ARGS="--trials 7 --seeds 5"
make study FRONTIER_PYTHON="$V" STUDY_ARGS="--trials 25 --seeds 5"
```

The first command evaluates seven designs. The second requests up to 25
additional attempts. Repeating either command after all 32 attempts rebuilds
the reports without adding trials. Open `build/study.html` locally and
expand **Trial history** for the order, parameters and outcome of each
attempt. Partial frontiers only describe the feasible results so far.

- `build/study.sqlite3` holds the Optuna history. Keep the database to resume.
  The adjacent `.lock` file may remain after exit. The operating system
  releases its lock when the process ends. Use one writer per database.
- `build/study.json` contains every feasible row, per-seed rates, source
  hashes, study settings and trial history. The runner replaces it atomically.
- `build/study.html` embeds the report and needs no server. If a new
  evaluation fails, the runner saves the JSON and exits nonzero before Make
  refreshes HTML. Inspect the JSON for errors or regenerate with
  `"$V" tools/neon_frontier.py build/study.json --html build/study.html`.

## Try a constrained workload

```bash
make study FRONTIER_PYTHON="$V" STUDY_PREFIX=build/budget \
  STUDY_ARGS="--streams 64 128 --seeds 5 --max-usd 4500 --trials 8"
```

Use a new prefix when changing inputs. Resume checks the study name's saved
configuration, sampler seed, legal space, Optuna version and hashes of the
runner, adapter and model files. An interrupted trial consumes one attempt.
On resume a stale running trial becomes failed. Filtered and failed trials
remain in history. To retry all designs after a failure, start a fresh prefix.

| Option | Meaning |
| --- | --- |
| `--seed` | Sampler order seed, default 87 |
| `--seeds` | Number of routing seeds starting at 87, default 1 |
| `--streams` | Distinct even counts from 2 to 128, default 16 through 128 by 16 |
| `--context`, `--ghz` | Context tokens and assumed clock, default 2048 and 1.5 GHz |
| `--min-tps` | Minimum mean tokens/s per stream required on every routing seed |
| `--max-usd`, `--max-area` | Package cost and total silicon area limits in USD and square millimeters |
| `--scenario` | Low, base or high cost assumptions, supplied in lowercase |

The adapter uses 16,384 full-attention pages across two or four clusters,
eight or sixteen engines per cluster and 256-wide tiles. Unbalanced stream
counts and workloads that exceed page capacity are excluded before sampling.
Power is unknown. These are analytical estimates with fixed SRAM capacity.
Neither full-chip timing nor RTL correctness is evaluated by the study.

Run `"$V" -m pytest -q model/test_neon_study.py model/test_neon_frontier.py`
to check storage, recovery, model agreement and report generation.

# Compare neonExplore designs offline

Use this report to choose which configurations to investigate at a given
concurrency. Each point represents one analytical SRAM projection. Select
a stream count, then select a letter on the chart or in the table. Open
the seed breakdown to check variation before picking a candidate.

## Run the example

Run from the repository root in Linux or WSL. A separate virtual environment
keeps the optional analysis dependencies out of the CAD toolchain.

```bash
/usr/bin/python3 -m venv ~/.cache/neon-frontier-venv
V=$HOME/.cache/neon-frontier-venv/bin/python
"$V" -m pip install -r tools/requirements-frontier.txt pytest
make frontier FRONTIER_PYTHON="$V" FRONTIER_INPUT=docs/frontier-example.json
"$V" -m pytest -q model/test_neon_frontier.py
```

Open `build/frontier.html` directly in a browser. The page contains the data
and needs no server or network. The adjacent `build/frontier.json` keeps the
source order and metadata, adds a `pareto` flag per design, and records the
SHA-256 of the exact input bytes. Use a different output stem for each run
to keep earlier reports.

## Analyze a saved sweep

```bash
make frontier FRONTIER_PYTHON="$V" FRONTIER_INPUT=build/explore.json FRONTIER_OUT=build/review
```

The input is a single neonExplore JSON file with kind
`SRAM analytical projections`. Where the explorer is installed, reproduce the
full example sweep and generate both outputs with these commands.

```bash
"$V" tools/neon_explore.py --seeds 5 --output build/frontier-sweep.json
"$V" tools/neon_frontier.py build/frontier-sweep.json --output build/frontier.json --html build/frontier.html
```

The checked-in example retains the 16- and 128-stream rows from that sweep
at 2,048 tokens of context, 1.5 GHz assumed clock and routing seeds 87 to 91.
It exercises exact ties at 16 streams and dominated designs at 128 streams.
At 128 streams the 256-tile, 16-engine configuration projects 84,945 total
tokens/s and 663.6 tokens/s per stream at an estimated package cost of
$4,641. The 128-tile, 16-engine alternative projects 47,060 total and 367.7
per stream at $4,254. Power is unknown in this sweep.

## Interpret the frontier

[Optuna multi-objective studies](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html)
evaluate the saved trials separately for each stream count. A design drops
off the frontier if another design costs no more and delivers at least as
much aggregate throughput, with at least one strict improvement. Exact ties
remain visible. The report evaluates the submitted rows only. Apply area,
SRAM, cost and power constraints in the original sweep. Keep context, clock,
memory type and cost assumptions fixed within each file.

Per-stream rates divide aggregate throughput by concurrency. The worst seed
is the minimum of these means. Neither measures an individual user's latency.
ASAP7 block delays are clock sensitivities. Full-chip timing, power and
silicon performance require separate evidence.

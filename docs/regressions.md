# Compare projected throughput across revisions

Run `make regression` from the repository root with Python 3.10+ and Git.
It uses the Python standard library. The fixed workload has 2,048 tokens
of context, a 1.5 GHz assumed clock, 16 and 128 streams, two or four
clusters, eight or sixteen engines per cluster and routing seeds 87 to 91.

The command writes `build/grid-snapshot.json` and checks it against
`docs/frontier-example.json`. Inspect `build/grid-comparison.json` for
aggregate and mean per-stream rates, percentage changes, individual seed
deltas and package cost changes. The projections CI job runs independently
of the CAD toolchain and requests a 14-day artifact named `grid-projections`.
An invalid comparison may leave a previous local output in place. Check
the exit code before reading the file.

## Compare two saved runs

Keep the first file outside the checkout when switching revisions. Run
the snapshot command once at each revision that includes these tools.

```bash
python3 tools/grid_snapshot.py --output ../before.json
# After changing the model or switching revisions
python3 tools/grid_snapshot.py --output ../after.json
python3 tools/neon_compare.py ../before.json ../after.json --output build/delta.json
```

The comparator also accepts two completed study reports or two
`sram-projection-v1` neonBench reports. It matches Grid designs by stream
count and RTL parameters, ignoring rank. Inputs and timing assumptions
must match. Completed studies must agree on attempted designs, including
filtered trials. Partial studies, failed attempts and missing designs
invalidate the comparison. Benchmark profiles use their recorded rates
and have no individual seed measurements.

| CLI exit | Meaning |
| --- | --- |
| 0 | All rates meet the threshold |
| 1 | At least one aggregate or individual seed rate fell beyond tolerance |
| 2 | Input, output or compatibility error |

Make returns a build failure for either error. Default tolerance is zero.
`make regression MAX_DROP_PCT=1` or `--max-drop-pct 1` allows a drop of
exactly 1 percent. Cost changes are informational. Keep the original
baseline for review when an intentional model change moves the estimates.

Revision, working tree status and source hashes are preserved where
available. A dirty report measures local files at the named revision.
Analytical projections cannot detect RTL-only correctness or timing
regressions. Run the hardware checks separately.

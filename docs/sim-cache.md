# Measure Verilator build reuse

Run in Linux or WSL from the repository root with the OSS CAD Suite active.

```bash
source env.sh
make bench-sim-cache
```

The benchmark runs the two-reader multicast test in an isolated temporary
checkout. It measures an empty cache, a repeat with identical inputs and
a rebuild after a comment edit to the temporary RTL. All three runs execute
the same cocotb checks. Inspect `build/sim-cache.json` for timings, executable
sizes and tool versions. Wall time includes pytest startup. Compare runs
on the same machine under similar load. This measures one small block.

## Benchmark the full regression

Run `make bench-sim-suite` after sourcing `env.sh`. The suite needs the
same Python dependencies as `make test`, including NumPy. The benchmark
runs `make test SIM=verilator` twice in the current working tree using
an empty temporary cache for the first run and the same cache for the
second. Leave the source tree unchanged until both runs finish.

Read `build/sim-suite.json` for elapsed time, hit and bypass counts, retained
bytes and tool versions. The pytest logs are `build/sim-suite-cold.log` and
`build/sim-suite-warm.log`. Both runs must pass. The benchmark also checks
that every eligible key returns as a hit on the warm run. Neither benchmark
uses the normal persistent cache. Both disable ccache and refuse to run
when CI or an explicit cache bypass is active.

The shared runner covers arithmetic, vector and sequencer blocks, DMA,
multicast, accelerator integration and SoC tests. The suite report now ranks
simulations by warm runtime and time saved. Its timings group entries by
test module, top, cache key and bypass reason. Counts must match across
both pytest runs, including skipped tests. Pure Python tests and direct Icarus simulations also
run on each pass. Cache counts cover only the shared Verilator runner.

## Use the cache in development

```bash
NEON_CACHE_TRACE=build/cache.jsonl python3 -m pytest -q tb/test_grid_multicast.py
NEON_CACHE=0 python3 -m pytest -q tb/test_grid_multicast.py
python3 -m pytest -q tb/test_grid_cache.py
```

The optional trace appends a JSON object per Verilator run with the top
module, status, key, executable size in bytes and elapsed seconds. A hit
skips compilation. Every simulation runs in a fresh directory and uses
the current Python test. Icarus runs directly without the Verilator cache.

The helper retains up to 32 compiled executables under
`$XDG_CACHE_HOME/neonsilicon/v1`, defaulting to
`~/.cache/neonsilicon/v1`. Keep this directory private and writable.
Use local Linux storage for lower filesystem overhead. Eviction follows
publication time. The limit counts executables and does not cap bytes.

Source paths, ordered source contents, build options, tool identities and
selected environment variables participate in the key. For explicit HDL includes the
runner also hashes Verilator preprocessor output. It repeats the check
before publication. Active nested headers and include priority affect
the result. Inactive formal headers do not require a rebuild. Unsupported
options or failed preprocessing bypass reuse. CI and `NEON_CACHE=0` bypass both reads and publication.
For a compiler or library replacement in place, choose a new cache root.
A one-off bypass leaves existing cache entries untouched.

After the suite finishes, run `python3 tools/sim_report.py` and open
`build/sim-report.html` to sort and filter simulation timings offline.

## Include-aware benchmark

On 2026-12-14, both passes on WSL 2 Ubuntu 24.04 ran 157 tests successfully
and skipped the two modules that require Optuna. The run used Verilator
5.055 (`gabfb70971`), Python 3.11.6, cocotb `2.1.0.dev0+41564633` and
pytest 9.1.1. The checkout at `2164646` included local changes to the Grid
dispatcher, SRAM and integration runners and the neonBench tests.

| Pass | Wall time | Cache hits | Cache misses | Bypasses | Cache bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 581.363 s | 0 | 19 | 0 | 16,562,048 |
| Warm | 105.317 s | 19 | 0 | 0 | 16,562,048 |

The warm pass was 5.52× faster. The burst DMA and SRAM DMA integration
simulations both reused compiled executables. The largest saving was
67.477 s for a `neonbolt_sram_vec` build. `grid_sram_tb` was the longest
warm simulation handled by the shared runner at 5.330 s.

```bash
source env.sh
export PYTHONPATH="$HOME/.cache/neon-burst-pydeps:$PYTHONPATH"
make bench-sim-suite
python3 tools/sim_report.py --baseline build/sim-suite-before-includes.json
```

The baseline flag is optional. The earlier local report covered 141 tests
and four bypasses. The HTML report flags the coverage difference and leaves
the cross-run percentage unset.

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

The helper retains up to 12 compiled executables under
`$XDG_CACHE_HOME/neonsilicon/v1`, defaulting to
`~/.cache/neonsilicon/v1`. Keep this directory private and writable.
Use local Linux storage for lower filesystem overhead. Eviction follows
publication time. The limit counts executables and does not cap bytes.

Source paths, ordered source contents, build options, tool identities and
selected environment variables participate in the key. Sources containing
an HDL include directive bypass reuse because external header dependencies
are untracked. CI and `NEON_CACHE=0` bypass both reads and publication.
For a compiler or library replacement in place, choose a new cache root.
A one-off bypass leaves existing cache entries untouched.

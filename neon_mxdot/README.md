# neon_mxdot

MXFP4 x INT8 decode GEMV engine for gpt-oss expert weights, built with the professional ASIC flow on open tools. What it computes, why, and the plan: [docs/SPEC.md](docs/SPEC.md). Results: [docs/DESIGN_REPORT.md](docs/DESIGN_REPORT.md).

## Layout

| Path | What |
| --- | --- |
| `model/` | Bit-accurate golden model (pure Python integers), stimulus generators, model tests (V1 against the engine's `gemv_q_ref`) |
| `rtl/` | SystemVerilog: `mxdot_lane` (e2m1 x int8 by shift-add), `mxdot_dotpath` (rotating activation buffer + block sum), `mxdot_fma` (fp32 FMA, 14 stages), `mxdot_core` (frame FSM, accumulators, responses), `tt_um_neon_mxdot` (Tiny Tapeout pins) |
| `tb/` | cocotb testbenches: lane (exhaustive), dot path, FMA (bit-exact + coverage), top (random streams, hazards, reset, engine data); `run_tests.py` is the pytest entry |
| `formal/` | SymbiYosys: lane vs table, core and FMA properties (`ifdef FORMAL` blocks in the RTL) |
| `syn/` | Yosys synthesis to sky130_fd_sc_hd, RTL-vs-netlist equivalence, SDC |
| `scripts/install_tools.sh` | Toolchain into `~/tools` in WSL (no root) |

## Running (WSL Ubuntu, from this folder)

This folder moved from `neonML/hw/neon_mxdot` to `NeonSilicon/neon_mxdot` on 2026-12-01. It still checks against the engine's reference `gemv_q_ref` in the neonML repo (`shaders/ML/tests/llm_formats.py`); `model/engine_path.py` finds that checkout, or set `NEONML_TESTS` to its `shaders/ML/tests` folder. The `shaders/ML/...` paths in SPEC.md refer to the neonML repo.

```bash
bash scripts/install_tools.sh   # once
make model    # golden model tests
make lint     # verilator -Wall
make test     # cocotb on Verilator
make formal   # SymbiYosys
make syn      # Yosys, tt / ss / ff libraries
make equiv    # RTL == netlist
make gls      # top test on the netlist (Icarus + sky130 cell models)
make regress  # all of the above
```

Every random test logs its seed; `SEED=<n> make test` replays it. Test sizes are environment knobs (`FMA_JOBS`, `DOT_BLOCKS`, `TOP_STREAMS`, `TOP_RESETS`, `ENGINE_N`, `ENGINE_K`).

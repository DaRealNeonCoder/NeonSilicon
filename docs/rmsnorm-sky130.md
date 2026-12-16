# RMSNorm slow-corner timing

The original `v1_sky130` route of `rmsnorm_lut` had −2.547 ns worst setup slack
at a 20 ns clock. In the slowest corner, the worst path started at the FSM
register for `S_SC_XW_A` and reached the register for `out[3]`. This corner
had 115 setup violations and −210.121 ns total negative setup slack.

The revised datapath registers the high-half select ahead of each `B` state.
The scale operands serve as the default input to the multiplier whenever the
Newton iteration does not own it. The FSM, output timing, 25×13 multiplier
and two partial products retain the existing operation schedule. The formal
invariant proves that the registered select is asserted in precisely the five
high-half states, starting from reset.

The revised RTL passed the Verilator and Icarus golden-model checks. Formal
k-induction established the half-select invariant alongside the existing
handshake and cycle-count properties.

## Routed timing

The post-route slow-corner setup slack improved from −2.547 ns to −2.071 ns.
The revised layout had zero hold violations across all nine corners with
worst hold slack of +0.177 ns. The worst slow corner recorded 116 setup
violations and up to 1,249 slew violations. Setup at 50 MHz remains open.
The revised run resumed after antenna repair and used the original clock
and I/O constraints.

The revised GDS uses 13,583 standard cells covering 84,781.3 µm² on a
140,255 µm² die. Detailed routing, Magic DRC, KLayout DRC, LVS and antenna
checks each reported zero violations. The final netlist passed Icarus gate
simulation in 63.16 s. The local GDS, netlist and timing metrics are in
`build/sky130-signoff/rmsnorm-half-select`. The netlist SHA-256 is
`5ded286eeb075677a365ecc5cdccd6ef0935e1fe02c823caea0745df70c1207e`.

## Reproduce

Run from the repository root in WSL.

```bash
bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=2 \
    --run-tag half-select-50mhz asic/rmsnorm_lut/config.json
source env.sh
export PYTHONPATH="$HOME/.cache/neon-burst-pydeps:$PYTHONPATH"
verilator --lint-only -Wall --top-module rmsnorm_lut rtl/norm/rmsnorm_lut.sv
(cd formal && sby -f rmsnorm_lut.sby)
SIM=verilator python3 -m pytest -q tb/test_rmsnorm_lut.py
SIM=icarus python3 -m pytest -q tb/test_rmsnorm_lut.py
```

For functional simulation of the routed gates, set `SKY130_MODELS` to the
PDK's `sky130A/libs.ref/sky130_fd_sc_hd/verilog` directory and run the same
Python model checks against the unpowered netlist.

```bash
RMSNORM_LUT_NETLIST="$PWD/asic/rmsnorm_lut/runs/half-select-50mhz/final/nl/rmsnorm_lut.nl.v" \
    python3 -m pytest -q tb/test_rmsnorm_lut.py
```

The tests cover 315 directed and seeded inverse-square-root inputs and a
128-element scaling vector with activation outliers. Gate simulation does
not apply SDF delays. LibreLane reports provide nine-corner timing.

## Part 2 A5 — 50 MHz DRV closure attempt (2026-12-16)

A full nine-corner LibreLane 3.0.17 run (`asic/rmsnorm_lut/runs/rms_a5_final`)
with `USE_SLANG: true` and the tuned `asic/rmsnorm_lut/config.json` improved
every open metric relative to `v1_sky130`, but setup at 50 MHz is still open:

| Metric | `v1_sky130` | `rms_a5_final` |
| --- | ---: | ---: |
| Worst setup slack | −2.547 ns | −1.708 ns |
| Worst hold slack | +0.173 ns | +0.174 ns |
| Setup violations (all corners) | 335 | 314 (slow corners only: 114 max_ss, 108 nom_ss, 92 min_ss) |
| Hold violations | 0 | 0 |
| Max-slew violations | 1781 | 175 (175 max_ss, 44 nom_ss) |
| Max-cap violations | 0 | 14 |
| Max-fanout violations | 493 | 0 |

Configuration: `SYNTH_STRATEGY: "DELAY 2"`, `FP_CORE_UTIL: 45`,
`PL_TARGET_DENSITY_PCT: 55`, `MAX_FANOUT_CONSTRAINT: 25`,
`MAX_TRANSITION_CONSTRAINT: 1.4`, resizer setup margins 0.8 / 0.8 ns,
`DESIGN_REPAIR_MAX_SLEW_PCT: 25`, `RUN_POST_GRT_DESIGN_REPAIR: true`,
`GRT_DESIGN_REPAIR_MAX_SLEW_PCT/CAP_PCT: 20`, `RUN_HEURISTIC_DIODE_INSERTION: false`.
Magic DRC, KLayout DRC, LVS, XOR and antenna checks reported 0 violations.

Remaining open: setup at 50 MHz (−1.708 ns worst slow corner, 314 violations)
and 175 max-slew / 14 max-cap violations. A follow-up attempt with
`SYNTH_STRATEGY: "DELAY 4"`, `FP_CORE_UTIL: 35`, `PL_TARGET_DENSITY_PCT: 45`
and 1.5 ns resizer margins stalled in a non-converging PostCTS resizer loop
(worst path `_9371_/D`, slack −0.769 ns, >1,400 iterations) and was aborted;
RTL changes were avoided because the formal invariant fixes the exact
FSM cycle states.

Reproduce:

```bash
bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=2 \
    --run-tag rms_a5_final asic/rmsnorm_lut/config.json
```

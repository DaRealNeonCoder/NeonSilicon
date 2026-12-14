# SDRAM controller routed gate-level simulation

`tb/test_sdram_ctrl.py` runs the same independent SDRAM chip model, protocol
timing checks, and transaction scoreboard against either the RTL or a routed
SKY130 standard-cell netlist. The cocotb suite covers initialization, directed
data and byte-enable behavior, row hits and misses, deterministic random
traffic, and refresh under load.

After `source env.sh`, set `SDRAM_CTRL_NETLIST` to the routed controller
netlist and `SKY130_MODELS` to the SKY130 HD Verilog model directory containing
`primitives.v` and `sky130_fd_sc_hd.v`. Routed GLS defaults to Verilator and
`SIM` can override the simulator. With no netlist, the existing `SIM` setting
and RTL flow are used (Icarus is skipped for RTL, which rejects the
controller's enum ternary). Icarus GLS builds define `FUNCTIONAL` for the
SKY130 cell models, but this environment's `vvp` exits with signal 11 after
reporting all five checks passed, so use Verilator for a clean pytest result.

Example for the December 10, 2026 routed result (netlist SHA-256
`38ae8ab543de85eeec72cf315a44d59729ea3eb89d49ae1aa41d7604426843b8`):

```sh
source env.sh
export PYTHONPATH="$HOME/.cache/neon-burst-pydeps:$PYTHONPATH"
export SIM=verilator
export SDRAM_CTRL_NETLIST="$PWD/asic/sdram_ctrl/runs/RUN_2026-12-10_17-07-29/final/nl/sdram_ctrl.nl.v"
export SKY130_MODELS="$HOME/tools/pdk/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
python3 -m pytest -q tb/test_sdram_ctrl.py -s
```

GLS build products live in a private short directory under `/tmp`; the regular
RTL simulation continues to use the pytest temporary directory. The routed
netlist and PDK models are external flow artifacts and are not tracked here.

The route-only Verilator run completed with five Cocotb checks passed and no
failures or skips. Its random soak checked 720 reads and 480 writes in 20,928
cycles, with 26 refreshes, 1,398 activates, 1,394 precharges, and zero SDRAM
timing violations. Icarus also reported all five checks passed but `vvp`
exited with signal 11 afterward, so pytest reported failure for that run.

# Weight DMA routed functional simulation

The existing directed and seeded backpressure cocotb tests can run against a
fixed-width routed `weight_dma` netlist. The SDRAM controller runs as RTL.
The independent SDRAM and weight-stream Python models provide the memory and
scoreboard. The wrapper omits DMA parameter overrides in GLS because the
netlist has fixed default widths.

Run from the repository root in WSL after `source env.sh`.

```sh
SKY130_MODELS="$HOME/tools/pdk/sky130A/libs.ref/sky130_fd_sc_hd/verilog" \
WEIGHT_DMA_NETLIST="$PWD/asic/weight_dma/runs/RUN_2026-12-10_17-07-29/final/nl/weight_dma.nl.v" \
python3 -m pytest tb/test_weight_dma.py -q --basetemp=/tmp/neon-weight-dma-gls
```

Set `SKY130_MODELS` to the local SKY130 HD Verilog directory and
`WEIGHT_DMA_NETLIST` to the desired routed netlist. The cited netlist has
SHA-256 `58f133d765f7b570d2b187b5a3e5dce3982d0e78d34f2eee07da490e1982a50a`.
On 2026-12-14 the routed Verilator run passed both cocotb tests in 113.82 s.
The RTL regression passed in 68.31 s. Both builds used one compiler job.
The gate-level run uses Verilator's functional cell simulation without SDF
annotation. Use the LibreLane reports for timing. Icarus cannot elaborate the
accompanying SDRAM RTL's enum assignment. The GLS runner suppresses warnings
for unused model pins, missing timescales and ignored specify blocks.

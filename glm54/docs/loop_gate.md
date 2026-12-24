# WP-2.1 · Progressive loop update

[loop_gate_unit.sv](../rtl/vec/loop_gate_unit.sv) accepts a binary32 residual
x, loop output h and scalar beta for each lane. It evaluates
`x + beta * (h - x)` with separate round-to-nearest-even operations.
Both additions use [loop_add_pipe](../rtl/vec/loop_add_pipe.sv), a
seven-stage adaptation of the original adder. The seven intervening
multiply stages combine four 12×12 partial products, normalize, align for
gradual underflow and round. Invalid operations return canonical quiet
NaN 0x7fc00000.

A transfer occurs on a rising edge with valid and ready high. Hold inputs
and in_last until accepted. With out_ready high, a lane accepted on edge n
can transfer out on edge n+21. The pipeline can accept one lane per clock.
A stalled valid output freezes all stages and deasserts in_ready. Active-low asynchronous
reset discards all pending lanes. Ignore data while out_valid is low.

## Verification

Generate the default vectors from the repository root with NumPy 2,
then switch to the repository CAD environment.

```bash
python3 glm54/model/glm54_mini.py
source env.sh
export GLM54_REPLAY_MINI=1
SIM=icarus python3 -m pytest -qs glm54/tb/test_loop_gate_unit.py
SIM=verilator python3 -m pytest -qs glm54/tb/test_loop_gate_unit.py
(cd glm54/formal && sby -f --prefix ../../build/glm54_gate loop_gate.sby)
bash tools/bench_asap7.sh glm54-gate
```

The scoreboard reconstructs h from the four rank partials in order and
compares against 1,536 recorded Mini outputs (two passes × four tokens ×
192 lanes). Each simulator also checks 4,913 corner combinations and
5,000 seeded inputs. Reset flushes, stalls and packet boundaries are
exercised. Formal checks cover queue capacity, tag order, reset and stall
stability. Arithmetic is verified by simulation.

## Synthesis timing

ASAP7 RVT TT mapping with ABC buffering and sizing estimated 660.91 ps
and 1,885.65 µm² for the 21-stage gate. The original eight-stage gate
measured 1,174.08 ps and 973.22 µm². The new estimate leaves only
5.76 ps of the 666.67 ps budget before register timing, placement and
routing. Physical timing closure remains open.

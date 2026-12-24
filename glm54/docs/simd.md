# WP-2.3 · Streaming vector SIMD

[glm54_vec_simd.sv](../rtl/vec/glm54_vec_simd.sv) issues one operation
on 64 binary32 lanes per clock. The ports carry completed FP32 vectors
from an accumulator or scratchpad. A GEMV producer can continue working
while earlier vectors pass through the cluster. Weight scheduling,
block-dot accumulation and SRAM address generation live outside this unit.

## Stream contract

Transfer on a rising edge with both valid and ready high. Hold input
fields while stalled. Bit zero starts lane zero. The 8-bit tag, last bit
and operation code travel with each vector. The first result can transfer
22 clocks after acceptance. All operations retire in issue order.

The 32-slot queue reserves a result slot at issue, including for operations
in flight. After 21 computation stages, the vector writes its slot.
Retirement frees that slot. A full queue can accept another input on the
same edge that its oldest result retires. Active-low asynchronous reset
discards all reservations and results. Invalid output data is unspecified.

| op_i | Operation | Input and result |
| --- | --- | --- |
| 0 | ADD | a + b with binary32 round-to-nearest-even |
| 1 | NORM | (a × b) × inv_rms with b as per-lane weight |
| 2 | SWIGLU | (a × sigmoid(a)) × b with gate a and up b |
| 3 | ROPE | Rotate adjacent pairs of a by 2π × phi_i[j] / 65536, one 16-bit phase per pair |
| 4 | GATE | a + beta_i × (b − a) with three separate roundings |
| 5 | QUANT | Two independently scaled [MXFP8 blocks](mx.md) from a, packed at bits 263:0 and 527:264 with zeros above |

Codes 6 and 7 are refused. The production width is 64. Even reduced widths
are available for verification. Incomplete 32-lane quantization blocks
are padded with zeros. For narrow simulations the output has a minimum
width of nine 32-bit words to hold an entire MXFP8 block.

The upstream reduction supplies mean(x²) + epsilon on mean_sq_eps with
rsqrt_valid. Wait for rsqrt_ready to accept it and rsqrt_done before
issuing NORM. The reciprocal is shared until the next completion. Submit
all scale beats for the current group before replacing it. The independent
reciprocal engine takes 38 stages for a positive normal input, including
capture and packing. Special inputs complete on the capture edge.

The [Python model](../model/glm54_vec_simd.py) defines the arithmetic
checked by the RTL scoreboard. The sigmoid uses the 64 PWL segments
from model.swiglu with a unit input slope, Q4.14 argument truncation
and saturation at magnitude 10. The gate and up multiplicands remain
unclipped. The two products reuse the RMS scaler's flush-to-zero rules.
RMSNorm uses a 256-entry seed LUT and two Newton iterations. RoPE shares
the 14-stage [MLA rotation pipeline](mla_rope.md). Each FP32 scale uses
two five-stage multipliers. SwiGLU takes six additional stages for sigmoid.
These approximations can differ from the
Mini model's scalar math functions.

## Verification and synthesis

Run from the repository root inside the CAD environment.

```bash
source env.sh
SIM=icarus python3 -m pytest -qs glm54/tb/test_glm54_{vec_simd,rsqrt}.py
SIM=verilator python3 -m pytest -qs glm54/tb/test_glm54_{vec_simd,rsqrt}.py
mkdir -p build
(cd glm54/formal && sby -f --prefix ../../build/glm54_vec vec_queue.sby)
bash tools/bench_asap7.sh glm54-simd
```

The Icarus harness uses 64 lanes and forwards retired QUANT beats to a
one-row, one-token [WP-1.3 tile](mx.md) with two FP4 blocks. It checks
both exact results, scales and NaN flags during concurrent issue.
Verilator uses two lanes for simulation. Set GLM54_LANES=64 to select the
same full-width harness. Both streams exercise reset with a full queue,
backpressure, pointer wrap, consecutive commands and mixed latencies.
The queue proof checks occupancy, read/write separation and stability of
stalled metadata. Simulation checks arithmetic and vector ordering.

Hierarchical ASAP7 RVT TT mapping estimated 485,055.09 µm² for the
64-lane cluster including register-based writeback storage. The previous
design used 387,796.41 µm². The longest individual module delay fell
from 1,670.92 ps to 630.31 ps. The clock budget is 666.67 ps.

| Module | ABC delay |
| --- | ---: |
| loop_gate_unit | 630.31 ps |
| glm54_rope_pair | 607.38 ps |
| glm54_mul25 | 597.38 ps |
| glm54_swiglu | 569.18 ps |
| glm54_mul_ftz | 521.91 ps |
| glm54_rsqrt | 375.60 ps |

Physical timing remains open. These are individual module estimates before
cross-module paths, clock uncertainty and routing. The one-vector-per-clock
issue rate is a cycle-level result. It does not establish a 1.5 GHz clock.

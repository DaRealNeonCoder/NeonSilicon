# W1 arithmetic interfaces

The original multiplier and quantizer are combinational. The pipelined
quantizer and dot row accept one block on every rising edge with valid_i
high. A synchronous active-high rst flushes all validity bits. Data is
unspecified while valid_o is low. There is no downstream stall input.

## WP-1.1 · e4m3_mul

Inputs a and b are raw E4M3FN bytes. Finite results represent
`(-1)^sign × mant × 2^exponent` with unsigned 8-bit mantissa and signed
6-bit exponent in [-18, 10]. This preserves the complete product before
block scaling. Add the two unbiased block exponents in a wider accumulator.
Signed zeros retain the XOR sign. Either 0x7f or 0xff input raises nan
and clears all other outputs.

## WP-1.4 · act_quant_mxfp8

Lane i occupies `lanes[32*i +: 32]`. Output follows the frozen
[Mxfp8Block](SPEC.md) layout with lane i at `block_o[8*i +: 8]`.
For a finite nonzero block the unbiased scale is the maximum base-two
floor exponent minus eight, clamped below at -127. All-zero blocks use
scale code zero. Round to nearest even, preserve signed zero, and saturate
at magnitude 448. The local nonfinite policy maps any infinity or NaN
to scale 0xff and 32 canonical 0x7f lanes.

### Pipelined quantizer

`act_quant_mxfp8_pipe` uses the same data format and special-value policy.
An input accepted at edge n produces valid output after edge n+11.
Five levels of pairwise exponent comparison run alongside normalization.
Each lane carries only the leading bits, guard and sticky through rounding.

## WP-1.2 · mxdot_dual_row

An input accepted at edge n produces output after edge n+15. Both 264-bit
ports use bits 263:256 for UE8M0. Activations always use E4M3FN. Select
E4M3FN weights with fp8_i high. With fp8_i low, use the low 128 payload
bits for 32 E2M1 nibbles and ignore bits 255:128. To adapt a packed
Mxfp4Block, insert 128 zero bits between its scale and payload.

For valid finite results, the exact value is signed sum_o times two
raised to signed exp_o. The exponent equals the two raw scales added
together minus 272 (two biases of 127 and 18 fractional bits). The 42-bit
sum covers all 32 products at magnitude 448². Each reduction level adds
one guard bit and propagates the carry between half-width sums on the
following cycle. Rounding for FP32 accumulation belongs to the consumer.
If either scale is 255 or an active FP8 element is NaN, nan_o is high
and the numeric outputs must be ignored.

## WP-1.3 · mxdot_dual_tile

The default tile broadcasts each of 16 stationary weight rows to four
token lanes. Each enabled token produces 16 MXFP8 dots or 32 MXFP4 dots
per issue. At full occupancy this is 2,048 or 4,096 scalar products per
cycle respectively. These are peak counts before accumulation.

* Pulse load_i to capture all weights and fp8_i together. A load takes
  effect on the following cycle. Simultaneous valid_i and load_i issue
  against the previous bank when ready_o is high. Reset has priority
  and invalidates the bank and all pending results.
* Pack row r at bit 272r of weights_i. FP8 uses a packed Mxfp8Block
  in the low 264 bits. FP4 uses two adjacent packed Mxfp4Blocks, each
  136 bits including its own scale. Block zero occupies the low bits.
* Pack activation block b of token t at bit 264(2t+b) of acts_i.
  Activations are always MXFP8. FP8 weights consume only block zero.
  Set mask_i[t] for each active token. Sparse masks are legal.
* For an issue at edge n, read valid_o after edge n+15. For result
  k = 2(r × TOKENS + t) + b, use valid_o[k], nan_o[k], signed
  sums_o[42*k +: 42] and signed exps_o[10*k +: 10]. FP8 keeps odd
  indices invalid. In FP4 mode the downstream accumulator must align
  the two exponents before addition. The output has no stall input.

The full 16×4 Icarus regression checks all 128 result slots against the
Python model. The Verilator simulation uses one row and one token to
limit C++ build cost. Formal verification checks all 128 valid signals
and ready_o with arbitrary masks and reloads using the row latency
contract proved in pipes.sby. It abstracts arithmetic and weight data.

## Reproduce

From the repository root with OSS CAD Suite and the repository ASAP7 assets available:

```bash
source env.sh
sources=(rtl/mx/e2m1_mul.sv glm54/rtl/mx/*.sv)
for f in glm54/rtl/mx/*.sv; do
  top=$(basename "$f" .sv)
  params=()
  if [[ $top == mxdot_dual_tile ]]; then params=(-GROWS=2 -GTOKENS=2); fi
  verilator --lint-only -Wall "${params[@]}" --top-module "$top" "${sources[@]}"
done
slang "${sources[@]}"
python3 tools/neon_lint_cdc.py "${sources[@]}"
SIM=icarus python3 -m pytest -q glm54/tb
SIM=verilator python3 -m pytest -q glm54/tb
mkdir -p build
(cd glm54/formal && sby -f --prefix ../../build/glm54_mx mx.sby)
(cd glm54/formal && sby -f --prefix ../../build/glm54_pipes pipes.sby)
(cd glm54/formal && sby -f --prefix ../../build/glm54_tile tile.sby)
bash tools/bench_asap7.sh glm54-mx
bash tools/bench_asap7.sh glm54-quant-pipe
bash tools/bench_asap7.sh glm54-dot
bash tools/bench_asap7.sh glm54-tile
```

Both simulators passed all 65,536 byte pairs and 1,400 quantizer blocks
including every positive finite adjacent midpoint. SymbiYosys proved
sign, exponent and magnitude bounds, zero and NaN invariants for the
multiplier, and scale bounds, special handling, sign and zero properties
for quantizer lane zero with arbitrary inputs across the block. All six
covers were reached. The Python Mini regression independently compares
256 blocks against the nearest-neighbor model.

The pipeline test compares valid outputs with independent Python models
under continuous traffic, mode changes, random bubbles and midstream
reset. Pipeline proofs cover validity, reset flushing, dot scale alignment
and NaN propagation. Arithmetic is checked by simulation.

## ASAP7 RVT TT synthesis estimates

| Leaf | ABC delay | Cell area (µm²) | Reciprocal delay |
| --- | ---: | ---: | ---: |
| e4m3_mul | 287.67 ps | 11.82 | 3.48 GHz |
| act_quant_mxfp8 | 4339.09 ps | 1533.87 | 0.23 GHz |

The pipeline runs include ABC buffering and cell sizing after mapping.

| Pipeline | Stages | ABC delay | Cell area including registers (µm²) |
| --- | ---: | ---: | ---: |
| act_quant_mxfp8_pipe | 12 | 194.12 ps | 4836.19 |
| mxdot_dual_row | 16 | 401.14 ps | 4683.48 |

Both pipelines fit the 666.67 ps combinational budget. Splitting the dot
arithmetic increased area from 3598.08 µm² for ten stages while reducing
delay from 724.08 ps. These estimates exclude clock uncertainty, register
timing and routing. Routed timing and pod throughput remain unverified.
The roofline projection is unchanged.

The hierarchical tile benchmark maps one reusable dual-mode row and
counts 128 instances. It reports 606,682.80 µm² total including
2,517.46 µm² of tile logic. The row and tile logic mapped separately
at 399.40 ps and 75.93 ps. Neither number includes paths across the
module boundary. The estimate gives no area credit for specializing
the second dot to FP4.

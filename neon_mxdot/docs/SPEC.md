# neon_mxdot: MXFP4 x INT8 decode GEMV engine

Specification, microarchitecture, verification plan and milestones for a small ASIC that computes the expert-weight GEMV of gpt-oss decode, the way NeonEngine's GPU kernel does. Learning companion: [../../docs/ASIC_GUIDE.md](../../docs/ASIC_GUIDE.md).

Status (2026-12-02): **M0–M5 complete** (`make regress` + LibreLane 3.0.17 SKY130 hardening + post-PnR routed GLS all pass in WSL Ubuntu 24.04). `tt_um_neon_mxdot` (with LFSR + CRC-32 BIST) hardens to a **DRC-, LVS-, and antenna-clean GDS** in a 4×2 Tiny Tapeout footprint (`677.12 × 225.76 µm`, `91,829 µm²` stdcell area, 0 hold violations across all 9 corners, `+5.93 ns` TT setup slack / 102.6 MHz typical r2r Fmax, 48.85 MHz worst-case 100 °C 1.60 V SS, 8.97 mW @ 50 MHz). Full signoff metrics in [DESIGN_REPORT.md](DESIGN_REPORT.md). Milestone table in [section 9](#9-milestones).

---

## 1. Why this block

* In gpt-oss-20b decode, the MXFP4 expert matrices are most of the bytes read per token (10.15 GB of experts across 24 layers, `shaders/ML/docs/gpt_oss.md`), and decode is pure weight streaming (`shaders/ML/docs/quant.md`, "Performance notes").
* The arithmetic is unusually cheap in hardware. Doubled e2m1 magnitudes are {0, 1, 2, 3, 4, 6, 8, 12}, each one of {0, 1, 3} shifted by 0 to 3 bits, so a weight times an int8 activation needs no multiplier (ASIC_GUIDE section 13). The GPU spends about 0.5 instructions per weight on the same thing (two dp4a per 4 weights plus SWAR decode, `sml_mxfp4_dot` in `slangml-llm.slang`).
* It has an exact standalone software reference in `model/mxfp4_ref.py` (originally matching `gemv_q_ref("mxfp4", ...)` from `NeonML`'s `shaders/ML/tests/llm_formats.py`), producing test vectors in the same MXFP4 byte layout.
* It is the right size for one person: one floating-point unit, one integer datapath, one byte protocol. Small enough to fit a few Tiny Tapeout tiles, large enough to exercise every stage of the flow.

Alternatives considered: top-k sampling (too little arithmetic to be interesting), the MoE router (small, mostly a sorter), flash attention (needs exp and large buffers, too big for a first chip), a systolic GEMM for prefill (compute bound, area far beyond a shuttle tile). The GEMV is the block whose ASIC version answers the most interesting question: what does it take to stream MXFP4 weights at memory speed for less energy than a GPU?

---

## 2. Function

### 2.1 What it computes

For a group of R weight rows (R is a build parameter, default 4) and one activation vector, over nb blocks of 32 elements:

```text
for each row r:
    acc[r] = +0
    for b in 0 .. nb-1, in this order:
        dot = sum_{k=0}^{31} v(code[r][b][k]) * xq[b][k]          (exact integer)
        acc[r] = fma_step(acc[r], dx[b], E[r][b], dot)           (one rounding, section 2.3)
    y[r] = acc[r]
```

This is the per-lane arithmetic of the engine's decode kernel, `acc = fma(dw * xs.x, float(dot), acc)` in `gemv_core.slang` with `dw = 2^(E-128)`, applied to the blocks in order. The GPU splits K across lanes and subgroups and sums partial results in another order, so GPU outputs are not bit-identical to this. The chip is bit-identical to the golden model (section 6), and agrees with the float64 reference `gemv_q_ref` within the bound of section 2.4.

Not on chip (the host applies them, as the engine's epilogue does): `alpha`, bias, residual, SwiGLU, more than one activation row (M = 1 only).

### 2.2 Input formats

All match the engine's buffers byte for byte, so the host can stream slices of the real arrays.

| Input | Format | Engine source |
| --- | --- | --- |
| `dx[b]` | fp32, little endian. The activation block scale `d = amax / 127`. | `Xs[m][b].x` from `sml_quant_quantize_q8act_fwd_f32` (`s` is not used by MXFP4) |
| `xq[b][0..31]` | int8, element order | `Xq[m][32b .. 32b+31]` |
| `E[r][b]` | uint8 e8m0 exponent | MXFP4 scale bytes, row layout |
| `codes[r][b][0..15]` | 16 bytes, split-nibble order: byte j holds element j in bits 3:0 and element j+16 in bits 7:4 | MXFP4 code bytes after `repack_mxfp4` (row layout, not T32) |

e2m1 code c (4 bits): `v(c) = (-1)^c[3] * mag2(c[2:0])`, `mag2 = {0, 1, 2, 3, 4, 6, 8, 12}`. Code 8 (negative zero) gives 0. Range: |dot| <= 32 * 12 * 128 = 49152 < 2^16, so dot fits in 17 bits signed.

### 2.3 `fma_step`: the arithmetic contract

The accumulator invariant: `acc` is always `+0` (bits `0x00000000`) or a normal fp32 number, or the row is in the overflow state.

```text
fma_step(acc, dx, E, dot):
    if row overflowed:                  return (still overflowed)
    if dot == 0:                        return acc                       # term is zero
    ex = dx[30:23]
    if ex == 0:                         return acc                       # dx zero or subnormal: flushed
    if ex == 255:                       set overflow; return             # dx Inf or NaN
    es = ex + E - 128                   # biased exponent of the scale 2^(E-128) * dx
    if es <= 0:                         return acc                       # scale below the normal range: flushed
    if es >= 255:                       set overflow; return             # scale above fp32 range
    mx = 1.dx[22:0]                     # 24-bit significand
    term = (-1)^(dx[31] xor dot<0) * |dot| * mx * 2^(es - 150)          # exact, |dot| * mx < 2^40
    S = value(acc) + term                                                # exact
    if S == 0:                          return +0
    round S to 24 significant bits, nearest, ties to even, unbounded exponent -> (m, e)
    if e >= 255:                        set overflow; return
    if e <= 0:                          return +0                        # result flushed to +0
    return fp32(sign(S), e, m)
```

Reading the result: a row in the overflow state reads as `0x7FC00000` (quiet NaN); otherwise `acc`.

Deviations from IEEE 754 and from the GPU, all outside what gpt-oss produces:

| Case | Chip | IEEE / GPU |
| --- | --- | --- |
| Subnormal `dx`, scale or result | Flushed to `+0` | Kept as subnormal (or flushed, driver dependent) |
| Zero results | Always `+0` | Can be `-0` |
| Overflow of scale or result, `dx` Inf/NaN | Row reads NaN until CLEAR | Inf, then possibly NaN |
| `E = 255` (NaN in OCP MX) | Treated as 2^127, like `sml_e8m0_half_scale` | OCP: NaN |

Why this contract (decision D2): it is the engine's own line of arithmetic, it has one rounding per block so it can be checked exactly, and every special case has one defined output, so the scoreboard never needs a tolerance.

### 2.4 Accuracy against the engine reference

Each `fma_step` rounds once, with error at most 2^-24 times the magnitude of the running sum, which is at most the sum of the absolute terms. Over nb blocks:

```text
|y_chip - y_ref| <= nb * 2^-24 * sum_b |term_b|
```

where `y_ref = gemv_q_ref("mxfp4", ...)` (float64). At gpt-oss shapes, nb = 90. This is the check between the golden model and the engine reference (V1); the RTL is checked against the golden model with exact equality.

---

## 3. Interface (Tiny Tapeout wrapper)

The core (`mxdot_core`) has byte-wide valid/ready streams. The wrapper `tt_um_neon_mxdot` maps them to the Tiny Tapeout pin set (8 in, 8 out, 8 bidirectional, `clk`, `rst_n`, `ena`).

| Pin | Dir | Name | Meaning |
| --- | --- | --- | --- |
| `ui_in[7:0]` | in | `in_data` | Command stream byte |
| `uio[0]` | in | `in_valid` | Host has a byte on `ui_in` |
| `uio[1]` | out | `in_ready` | Chip takes the byte on this edge if `in_valid` |
| `uio[2]` | out | `out_valid` | Chip has a byte on `uo_out` |
| `uio[3]` | in | `out_ready` | Host takes the byte on this edge if `out_valid` |
| `uio[4]` | out | `ovf_any` | OR of the row overflow flags |
| `uio[5]` | out | `bist_pass` | Self-test result (M5; 0 before) |
| `uio[6]` | in | `bist_start` | Start self-test (M5; ignored before) |
| `uio[7]` | out | `busy` | FMA or a command in progress |
| `uo_out[7:0]` | out | `out_data` | Response byte |

Handshake rules (checked by assertions, V4): a byte moves on a rising edge with valid and ready both high; a valid side holds valid and data until the transfer; `out_valid` does not depend combinationally on `out_ready`, and `in_ready` does not depend combinationally on `in_valid`. `rst_n` is synchronized inside (async assert, sync deassert).

The host is synchronous to `clk` (decision D9): it changes its inputs away from the rising edge (for example on the falling edge, or by stepping the clock itself) and samples the outputs the same way. A slow host can run at any rate this way; the chip waits. An asynchronous host would need synchronizers and a four-phase handshake on `in_valid` / `out_ready`, which this version does not have.

### 3.1 Commands

Each frame starts with an opcode byte.

| Opcode | Name | Payload in | Response out | Effect |
| --- | --- | --- | --- | --- |
| `0x00` | NOP | none | none | none |
| `0x01` | CLEAR | none | none | `acc[0..R-1] = +0`, overflow flags cleared |
| `0x02` | BLOCK | `dx` (4 bytes, LE), `xq` (32 bytes), then for r = 0 .. R-1: `E` (1 byte), `codes` (16 bytes) | none | One `fma_step` per row with this block |
| `0x03` | READ | none | 4R bytes: `y[0]` .. `y[R-1]`, each fp32 LE | Waits for the last FMA to finish, then sends |
| `0x04` | STATUS | none | 1 byte: bit 7 = error (an unknown opcode was seen), bits R-1..0 = row overflow flags | Clears the error bit |
| `0x05` | ID | none | 4 bytes `"MXD1"`, then 1 byte R | none |
| `0x10` | BIST | none | 1 byte: `0x01` pass, `0x00` fail | Runs the self-test (M5). Until M5 it is an unknown opcode. |
| other | | none | none | Sets the error bit, otherwise ignored |

A BLOCK frame is 37 + 17R bytes. Host sequence for one output row group: CLEAR, nb BLOCK frames, READ. STATUS and READ wait until the FMA is idle before answering, so the flags and values they send cannot change mid-response. R is limited to 1..7 because STATUS packs the row flags below the error bit.

---

## 4. Microarchitecture

```text
 in_data ──► frame FSM ──┬─► dx register ───────────────────────────────┐
                         ├─► activation buffer (2 x 16 bytes, rotating) │
                         │        │ x[j], x[j+16]                        │
                         └─► code byte ─► 2 lanes ─► block-dot acc (17b) │
                                              (v(c) * x, shift-add)     │
                                                         │ dot, E       │ dx
                                                         ▼              ▼
                                              FMA unit (shared by all rows)
                                                         │
                                               acc[0..R-1] register file ──► READ serializer ──► out_data
```

### 4.1 Frame FSM

States: `IDLE` (expect opcode), `DX` (4 bytes), `XQ` (32 bytes), `ROW_E`, `ROW_CODES` (16 bytes) repeated R times, `READ_WAIT`, `SEND`, `BIST`. A byte counter and a row counter. `in_ready` is high in every receiving state except when the block-dot result for a finished row cannot be handed to the FMA yet (section 4.4) and in `READ_WAIT` / `SEND`.

### 4.2 Activation buffer

32 int8 registers organized as two loops of 16 (low: x[0..15], high: x[16..31]). During `XQ` they act as one 32-deep shift chain: bytes enter in element order and end up in place. During `ROW_CODES` each loop rotates by one position per code byte, so the head of the low loop is x[j] and the head of the high loop is x[j+16] when code byte j arrives. After 16 bytes both loops have rotated by 16 and are back at the start for the next row. This replaces two 16:1 byte multiplexers (decision D5).

### 4.3 Lanes and block dot

Per code byte, two lanes: low nibble with x[j], high nibble with x[j+16]. Each lane: `x3 = x + (x << 1)`, pick `0`, `x` or `x3` by `c[2:0]`, shift left by 0-3, negate if `c[3]` (decode table in ASIC_GUIDE section 13). The two lane results and the running 17-bit block sum are added each cycle. After the 16th byte, `dot` and the row's `E` go to the FMA.

### 4.4 FMA unit

One unit, shared by the R rows, since rows arrive 17 bytes apart. It captures its operands (`dot`, `E`, `dx`, row index) when it accepts a job, so the next frame can overwrite `dx` and the activation buffer at once (hazard H1).

Stages as built (`rtl/mxdot_fma.sv`; timing checked at M4):

1. **CHK** (1 cycle): special cases (overflow state, `dot = 0`, `dx` zero / subnormal / Inf / NaN, scale out of range), `|dot|` shifted left by its leading-zero count so its top bit is bit 15, `3 * mx` precomputed.
2. **MUL** (8 cycles), radix 4: normalized `|dot|` (16 bits) times `mx` (24 bits), two bits per cycle from `{0, mx, 2mx, 3mx}`. The product lands in [2^38, 2^40), so it needs at most a one-bit normalization afterwards.
3. **ORDER**: both operands as 40-bit significands left-justified at bit 39, each with the weight of its bit 39; pick the larger magnitude.
4. **SHIFT**: window of 1 carry + 40 + 3 bits; the smaller operand is shifted right by the weight difference, and the bits shifted out are ORed into sticky (a shift of 44 or more makes it pure sticky).
5. **ADD**: `big + small`, or `big - small - sticky` (the borrow of the shifted-out bits).
6. **NORM**: leading-zero count of the 44-bit sum, shift left so the leading one is at bit 43.
7. **ROUND**: 24 bits, guard, sticky, nearest-even, exponent, overflow and flush, then write `acc[r]` back in the next cycle.

14 cycles from accept to the last stage, plus one write-back cycle, against a budget of 17 (one row's input bytes), so the unit keeps up with a host that sends a byte every cycle. The FMA takes a row's dot on the same edge as the row's 16th code byte. If it were busy, that byte would simply wait (`in_ready` low), so no hand-off register is needed. At full rate this cannot happen (H3 is unreachable); the formal properties cover the path anyway.

Why one window is enough for one correct rounding: when the exponent gap is 2 or more, subtraction loses at most one leading bit, so guard, round and sticky below the 24 kept bits decide the rounding correctly; when the gap is 0 or 1, both operands fit in the window with no bits lost, so even total cancellation is exact. The golden model computes the exact sum, so the verification checks this argument rather than trusting it.

### 4.5 Hazards

| Id | Hazard | Resolution | Test |
| --- | --- | --- | --- |
| H1 | Next BLOCK overwrites `dx` / activations while the last row's FMA runs | FMA captures its operands on accept | Back-to-back BLOCK frames, no idle cycles |
| H2 | READ arrives while the last FMA runs | `READ_WAIT` until the FMA is idle | READ immediately after the last code byte |
| H3 | FMA still busy when a row's 16th code byte arrives | That byte waits (`in_ready` low) | Unreachable at full rate (job 15 cycles, rows 17 bytes apart); `t3_full_rate_hazards` checks no data-state stall ever happens, formal checks the `in_ready` rule |
| H4 | CLEAR while an FMA runs | CLEAR waits for idle | CLEAR right after a BLOCK |

### 4.6 Storage (estimate, R = 4)

| Item | Flops |
| --- | --- |
| Activation buffer | 256 |
| `dx` | 32 |
| `acc[0..3]` + overflow flags | 132 |
| Block-dot sum, row `E` | 25 |
| FMA operands, multiplier, pipeline | about 200 |
| FSM, counters, status, IO registers | about 40 |
| **Total** | **about 690** |

The activation buffer is the largest item and does not grow with R. Each extra row costs 33 flops and cuts the bytes per weight (section 5). R is fixed after M4 from the synthesized area and the tile budget.

---

## 5. Performance model

Host streaming one byte per cycle, R rows per group:

| R | Bytes per BLOCK frame | Weights per frame | Bytes per weight | Weights per cycle |
| --- | --- | --- | --- | --- |
| 1 | 54 | 32 | 1.69 | 0.59 |
| 4 | 105 | 128 | 0.82 | 1.22 |
| 8 | 173 | 256 | 0.68 | 1.48 |
| ideal (codes + E only) | | | 0.53 | |

At a 50 MHz core clock and R = 4: about 61 M weights/s. One gpt-oss expert matrix (2880 x 2880 = 8.3 M weights) takes about 0.14 s. The RTX 3050 Laptop does the same matrix in 31.6 us (`quant.md`). The shuttle chip is IO bound by its 8 input pins; it proves the function, the verification and the flow, not speed.

The speed question is milestone M7: a macro configuration with a wide weight port (one full block per row per cycle, P = 32 lanes per row, R rows in parallel) and on-chip activation SRAM, synthesized and placed in the same PDK to get area, Fmax and pJ per weight. As a first sizing, streaming at the 3050's measured ~140 GB/s means about 260 G weights/s, which is about 530 weights per cycle at 500 MHz, for example P = 32 lanes and R = 16 rows (512). Comparing pJ/weight across 130 nm and the GPU's process needs a scaling caveat in the report.

---

## 6. Golden model

`model/mxdot_model.py`, pure Python integers (no floats in the arithmetic):

* `e2m1_value(code)`, `block_dot(codes16, xq32)`, `fma_step(acc_bits, dx_bits, E, dot) -> (acc_bits, ovf)`, `run_frames(bytes) -> responses` (the whole command protocol).
* `round_rne(sign, mant, exp)`: one rounding function, tested on its own against `fractions.Fraction`-based rounding for random and tie cases.
* Data generation through standalone `model/mxfp4_ref.py` (matching `NeonML`'s `shaders/ML/tests/llm_formats.py` packers; optional `NEONML_TESTS` override), plus a pure-random generator for the corners.

The model is the only source of expected values for the RTL tests.

---

## 7. Verification plan

| Id | What | How | Pass |
| --- | --- | --- | --- |
| V1 | Golden model vs engine | Random gpt-oss-shaped data (nb = 90) and random data; compare `run_frames` to `gemv_q_ref` | Within the bound of section 2.4, every row |
| V2a | Lane decode | Exhaustive: 16 codes x 256 activations | Equal to the table |
| V2b | Block dot | Directed (all max, all min, alternating signs) + 100k random blocks | Exact |
| V2c | FMA unit | Directed corners (list below) + 1M random jobs biased toward corners | Bit-exact vs `fma_step` |
| V3 | Top level | Random command streams through the pins, random `in_valid` gaps and `out_ready` stalls, reset mid-frame, unknown opcodes, hazards H1-H4 | Every response bit-exact vs `run_frames` |
| V4 | Formal | SymbiYosys: handshake rules of section 3 on both ports, FSM legal states, H1-H4 never corrupt state, every BLOCK finishes within a bounded number of cycles after its last byte while `out_ready` is high, lane decode equals the table | Proofs pass (bounded depth stated in the log; induction where it converges) |
| V5 | Coverage | Functional points below, Verilator line/toggle coverage | 100% of functional points hit or excluded with a reason; line coverage reported |
| V6 | Gate level | V3 smoke test + 1000 random blocks on the synthesized netlist, and on the routed netlist | Bit-exact |
| V7 | Silicon (only if M6) | Board script sends frames from engine data, compares with `run_frames` | Bit-exact |

FMA directed corners: `dot` = 0, +-1, +-49152; `dx` = 0, subnormal, smallest and largest normal, Inf, NaN; `E` = 0, 1, 127, 128, 254, 255; `acc` = +0; exponent gap 0, 1, 2, 23, 24, 25, 40, 41, 42, 43, 60, 200 in both directions; exact cancellation to zero; cancellation leaving 1 to 40 leading zeros; carry out; round down, round up, tie to even with even and odd LSB; mantissa all ones rounding up into the next exponent; overflow on rounding; result just above and just below the flush threshold.

Functional coverage points: each code x activation class {-128, -1, 0, 1, 127, other}; FMA path {add, subtract, cancel to zero} x exponent-gap bin {0, 1, 2-23, 24-41, 42+} x rounding {exact, down, up, tie-even, tie-odd}; overflow from `dx`, scale and rounding; flush of `dx`, scale and result; each row index; each opcode; input stall and output stall in each FSM state; READ in `READ_WAIT`.

---

## 8. Implementation rules

* SystemVerilog in the subset Yosys reads: `logic`, `always_ff`, `always_comb`, `enum`, parameters, packed arrays; no interfaces, classes or `initial` in design code. Checked by running Yosys from M2 on, not only at synthesis.
* One clock, rising edge, one reset (async assert, sync deassert). No latches. No `#` delays.
* `verilator --lint-only -Wall` clean; any waiver is a comment with its reason.
* Every module has a cocotb test before it is used by another module.
* One `Makefile` target per step: `make model`, `make test`, `make formal`, `make lint`, `make syn`, `make gls`, `make harden`, `make regress` (all of the above).

Directory layout:

```text
neon_mxdot/
  docs/SPEC.md            this file; later DESIGN_REPORT.md (results)
  model/                  golden model, standalone mxfp4_ref.py, and pytest suite
  rtl/                    mxdot_lane.sv, mxdot_dotpath.sv, mxdot_fma.sv,
                          mxdot_core.sv, tt_um_neon_mxdot.sv
  tb/                     cocotb tests per module + top + GLS
  formal/                 .sby files and property assertions
  syn/                    Yosys synthesis + ABC dsec equivalence scripts, constraints.sdc
  Makefile
```

---

## 9. Milestones

| Id | Milestone | Done when | Status |
| --- | --- | --- | --- |
| M0 | Toolchain in WSL Ubuntu 24.04 (`scripts/install_tools.sh`): OSS CAD Suite (Yosys, SymbiYosys + solvers, ABC/EQY, Icarus, Verilator, GTKWave), Python venv with cocotb, pytest, numpy; sky130 `sky130_fd_sc_hd` from the PDK release; OpenLane / LibreLane later (M5) | `make lint` and a cocotb run | **done 2026-12-01/02**: OSS CAD Suite, `~/tools/mxdot-venv`, and `~/tools/pdk/sky130A` installed in WSL Ubuntu 24.04; `make lint` and cocotb suites pass |
| M1 | Golden model | V1 passes | **done 2026-11-29 / 2026-12-02** (`model/`, pytest suite passes standalone via `model/mxfp4_ref.py`). V1 at N = 10, K = 2880, R = 4, three seeds: worst error 1.2% of the section 2.4 bound, worst row 1.3e-5 relative to `gemv_q_ref` |
| M2 | Lane, block dot, activation buffer, FMA RTL | V2a-V2c pass, lint clean | **done 2026-12-02**: `make lint` clean (`verilator --lint-only -Wall`), `tb/test_lane.py`, `test_dotpath.py`, `test_fma.py` pass under Verilator |
| M3 | Frame FSM, core, Tiny Tapeout wrapper | V3, V4 pass; V5 report | **done 2026-12-02**: `tb/test_top.py` cocotb top suite and `formal/lane.sby` + `formal/core.sby` (`bmc3`, `bmc4`, `prove4`) pass |
| M4 | Synthesis to sky130_fd_sc_hd, SDC at 50 MHz, area by module, STA estimate, RTL vs netlist equivalence | V6 (synthesized) passes; R fixed; measured area recorded | **done 2026-12-02**: synthesized at `tt`/`ss`/`ff` (`47,588.14 µm²` flat total, 56.53% seq at `R = 4`, modules `core` 8,528.18 / `fma` 28,257.10 / `dotpath` 9,326.44 / `lane` 705.68 µm²); ABC `dsec` sequential equivalence proves `Networks are equivalent`; `make gls` (`V6` on `sky130` gate netlist) passes. Real OpenSTA timing deferred to M5 |
| M5 | Hardening to GDS in a Tiny Tapeout footprint; signoff (DRC, LVS, STA at tt/ss/ff, antenna); power with simulated activity; BIST mode | Signoff table all green; V6 (routed) passes; `DESIGN_REPORT.md` written | **done 2026-12-02**: `mxdot_bist` (`OP_BIST = 0x10` + `bist_start`/`bist_pass`, 16b LFSR + CRC-32) verified across RTL, ABC `dsec`, syn-GLS, and routed-GLS; hardened via LibreLane 3.0.17 (`m5_4x2`, 4×2 TT tile `677.12 × 225.76 µm`): **0 Magic/KLayout/route DRC, 0 LVS, 0 antenna, 0 hold vio (all 9 corners), 0 TT/FF setup vio (`+5.93 ns` TT, `-0.469 ns` @ 50 MHz `max_ss_100C_1v60` = 48.85 MHz SS Fmax), 8.97 mW, 1.16 mV IR drop**; `make gls-routed` passes; [DESIGN_REPORT.md](DESIGN_REPORT.md) written |
| M6 | Tiny Tapeout submission (optional, paid, user's decision) | Shuttle accepts the design | not started |
| M7 | Scale-up macro study (P = 32, R = 16, SRAM) | Area, Fmax, pJ/weight vs RTX 3050 in the report | not started |

First pass proposed: M0 to M4.

---

## 10. Decisions

| Id | Decision | Why |
| --- | --- | --- |
| D1 | Build the MXFP4 x int8 decode GEMV | Section 1 |
| D2 | Contract = one fp32 FMA per block in block order, FTZ, `+0` only, NaN on overflow | Section 2.3: the engine's arithmetic, one rounding per step, no tolerance in the scoreboard |
| D3 | M = 1, no bias/alpha on chip | Keeps the chip to the part that is new; the host epilogue is trivial |
| D4 | One shared FMA unit, R accumulators | Rows arrive 17 bytes apart; one FMA keeps up (section 4.4), extra rows cost 33 flops each |
| D5 | Rotating activation buffer | Removes two 16:1 byte muxes (section 4.2) |
| D6 | Byte stream with valid/ready on `uio` | Fits the Tiny Tapeout pins; works at any host speed |
| D7 | Default R = 4, final value at M4 | Bytes per weight 0.82 vs 1.69 at R = 1, for 99 extra flops |
| D8 | sky130 first, RTL portable | Most documented open PDK and flow; shuttle PDKs change, so nothing in the RTL is PDK specific |
| D9 | Host synchronous to `clk` | One clock, no CDC on the chip; a microcontroller can step the clock or drive data on the falling edge. An asynchronous host interface is a possible later version |
| D10 | FMA normalizes `\|dot\|` before the multiply | A 16-bit leading-zero count up front leaves at most a one-bit normalization of the 40-bit product, instead of a 40-bit count and shifter after it |

## 11. Open questions

* Which Tiny Tapeout shuttle and PDK, and how many tiles the budget allows (sets R and whether BIST fits). Check tinytapeout.com at M4.
* Whether Yosys 0.33 from apt reads all the SystemVerilog used, or a newer Yosys (OSS CAD Suite) is needed. Found out at M2.
* The clock rate the demo board can drive the pins at, for the silicon test plan (M6).

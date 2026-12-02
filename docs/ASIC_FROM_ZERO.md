# ASIC from zero, using neon_mxdot as the running example

Written 2026-12-01 from what was then in `neonML\hw`. **Note:** on 2026-12-01 `neon_mxdot` and `ASIC_GUIDE.md` moved into this project (`NeonSilicon\neon_mxdot`, `NeonSilicon\docs`); read `neonML\hw` below as that. Part A says what exists. Part B teaches the field from nothing and keeps pointing back at that project.

Contents

- [Part A: What was done](#part-a-what-was-done)
- [Part B: The guide](#part-b-the-guide)
  1. [What an ASIC is, and why anyone builds one](#1-what-an-asic-is-and-why-anyone-builds-one)
  2. [Digital logic in ten minutes](#2-digital-logic-in-ten-minutes)
  3. [Thinking in hardware instead of software](#3-thinking-in-hardware-instead-of-software)
  4. [The whole flow on one page](#4-the-whole-flow-on-one-page)
  5. [Stage by stage, with neon_mxdot](#5-stage-by-stage-with-neon_mxdot)
  6. [The central trick: a multiplier-free weight times activation](#6-the-central-trick-a-multiplier-free-weight-times-activation)
  7. [Walking through the neon_mxdot design](#7-walking-through-the-neon_mxdot-design)
  8. [Getting real silicon, and what it costs](#8-getting-real-silicon-and-what-it-costs)
  9. [Tools on this machine](#9-tools-on-this-machine)
  10. [A learning roadmap](#10-a-learning-roadmap)
  11. [Glossary](#11-glossary)

---

# Part A: What was done

## A.1 Where it lives

Both designs now live inside `NeonSilicon` (`C:\Users\ZyBros\Documents\GitHub\NeonSilicon`), completely split from `NeonML` and `NeonEngine`:

| Project | Path | Role |
| --- | --- | --- |
| **neon_mxdot** | `neon_mxdot/` | A complete small chip design: spec, golden model (with bundled `mxfp4_ref.py`), RTL, testbenches, formal proofs, synthesis scripts. |
| ASIC guide | `docs/ASIC_GUIDE.md` | 618-line learning guide written for someone who already knows digital logic. |
| **e2m1_mul** (root flow) | `rtl/`, `model/`, `tb/`, `formal/`, `synth/`, `asic/` | The original from-scratch MX block in `NeonSilicon`, taken all the way through FPGA P&R (`ecp5_top`) and LibreLane SKY130 GDS layout. |

(`neon_mxdot` and `ASIC_GUIDE.md` originated in the pre-split repo and moved here on 2026-12-01.)

## A.2 What neon_mxdot is

A small chip that does the most expensive step of running an LLM token by token: multiplying one input vector by a big matrix of weights (a "GEMV"), for the mixture-of-experts layers of gpt-oss.

- **Weights** are stored in **MXFP4**: 4 bits per weight, plus one shared 8-bit scale per block of 32 weights.
- **Activations** (the input vector) are **int8** with an fp32 scale per block of 32.
- For each row of weights and each block of 32, the chip computes an exact integer dot product, then folds it into an fp32 running total with one fused multiply-add (one rounding), block after block.

That is exactly what the Vulkan decode kernel in NeonEngine does per lane (`acc = fma(dw * xs.x, float(dot), acc)`), so the chip can be checked against the engine's own Python reference, `gemv_q_ref`.

**Why this block:** LLM decode is limited by how fast weights can be read from memory, and the arithmetic on a 4-bit weight is nearly free in hardware (section 6). A chip built for that job can use less energy per weight than a GPU. The long-term question in the spec (milestone M7) is how much less.

## A.3 What exists, file by file

About 630 lines of RTL, 600 of testbench, 700 of Python model.

| Piece | Files | What it does |
| --- | --- | --- |
| Spec | `docs/SPEC.md` (321 lines) | Function, byte protocol, microarchitecture, performance model, verification plan, milestones M0 to M7, 10 recorded decisions |
| Golden model | `model/mxdot_model.py`, `vectors.py`, `fma_uarch.py`, `test_model.py` | Bit-accurate reference in pure Python integers (no floats), one rounding function tested on its own, test-vector generators using the engine's byte layout |
| RTL | `rtl/mxdot_lane.sv` | One e2m1 code times one int8: select x or 3x, shift 0 to 3, negate. No multiplier |
| | `rtl/mxdot_dotpath.sv` | 32-byte rotating activation buffer, two lanes per cycle, 17-bit running block sum |
| | `rtl/mxdot_fma.sv` | 14-stage fp32 fused multiply-add: check, radix-4 multiply, order, align, add, normalize, round |
| | `rtl/mxdot_core.sv` | Frame state machine, R accumulators, command protocol (CLEAR, BLOCK, READ, STATUS, ID) |
| | `rtl/tt_um_neon_mxdot.sv` | Wrapper onto the Tiny Tapeout pin set, with a reset synchronizer |
| Testbenches | `tb/` | cocotb: lane exhaustively (16 codes x 256 activations), dot path, FMA bit-exact with coverage, top level with random streams, stalls, mid-frame resets, hazards, real engine data. Run at R = 4, 3 and 1 |
| Formal | `formal/` | SymbiYosys: lane equals the decode table; core handshake, FSM and liveness properties (BMC depth 60, induction depth 24) |
| Synthesis | `syn/synth.tcl`, `equiv.tcl`, `constraints.sdc` | Yosys + ABC to the sky130 cell library at three corners, RTL-vs-netlist equivalence, a 50 MHz SDC |
| Flow | `Makefile` | `make model / lint / test / formal / syn / equiv / gls / regress` |
| Setup | `scripts/install_tools.sh` | Toolchain into `~/tools` in WSL, no root needed |

## A.4 Honest status

The documents disagree with each other, so here is what I could establish.

| Claim | Evidence | Verdict |
| --- | --- | --- |
| Spec written | `SPEC.md` | Yes |
| Golden model done and checked against `gemv_q_ref` (M1) | SPEC says 15 tests pass, worst error 1.2% of the bound | Documented. I did not rerun it |
| RTL and testbenches written (M2, M3) | Files exist | Yes |
| RTL tests have been run | `build_test.log`: `6 passed, 1 skipped in 212.38s`, dated 2026-11-29 15:41 | **Probably yes.** 6 passed is lane, dot path, FMA and top at R = 4/3/1; the skipped one is the gate-level test. But `SPEC.md` still says "not yet run" and `hw/README.md` still says "no RTL yet". Both are stale |
| Formal proofs pass | No log or build output exists | Unknown |
| Synthesis, equivalence, gate-level sim (M4) | No `build/` folder, no results in the spec | Not shown |
| Layout to GDS (M5), Tiny Tapeout (M6), scale-up study (M7) | No `flow/` directory, no `DESIGN_REPORT.md` (the README links to one that does not exist) | **Not started** |

In short: the front half of the flow (spec, model, RTL, simulation, probably formal) is built. Nothing has gone through physical design for neon_mxdot. The toolchain was blocked on 2026-11-29 because the C: drive had under 1 GB free and WSL's disk lives there. Free space is the first thing to check before resuming.

**NeonSilicon, for contrast.** Its README reports a single tiny block, `e2m1_mul` (MXFP4 weight times int8, shift-add), that was simulated exhaustively (4,096 inputs), proven formally, and hardened to a real layout with LibreLane on SKY130: timing met with 1.57 ns setup and 0.11 ns hold slack at a 10 ns clock, DRC/LVS/antenna clean, 3,633 µm² of cells in a 72 x 83 µm die. That is the only place in either project where you have actually reached GDS. neon_mxdot is the bigger design that still has to follow it there.

---

# Part B: The guide

## 1. What an ASIC is, and why anyone builds one

An **ASIC** (application-specific integrated circuit) is a chip whose logic is fixed when it is made. Compare:

| | What it is | Flexibility | Energy per task | Up-front cost |
| --- | --- | --- | --- | --- |
| CPU | General processor, runs any program | Maximum | Highest | Zero for you |
| GPU | Thousands of simple cores running the same program | High | Medium | Zero for you |
| FPGA | Chip full of reprogrammable logic blocks and wiring | Reprogrammable in seconds | Medium-low | Low (a board) |
| ASIC | Wires and gates laid out for one job | None after manufacture | Lowest | High (masks, months) |

Why would you pay for fixed logic? Because most of the energy and area in a general processor goes to flexibility: fetching instructions, decoding them, routing data through a general register file. An ASIC does only the operation you need, with exactly the right bit widths, wired directly. For a repetitive, well-understood operation like "multiply a 4-bit weight by an 8-bit activation and add", that can be 10x to 100x better in energy than a general processor.

**The catch is risk.** A bug in software costs a recompile. A bug in a chip costs the chip: a new set of masks, months of delay. So the whole discipline of ASIC design is organized around finding bugs before manufacture. That is why this guide, and the neon_mxdot project, spend most of their effort on checking.

Your own project fits the pattern. NeonEngine's GPU decode is limited by memory bandwidth, and the arithmetic per weight is trivial. A chip with no wasted flexibility can stream the same weights for less energy.

## 2. Digital logic in ten minutes

You need five ideas.

**Transistors and gates.** A transistor is a switch controlled by voltage. Wire a few together and you get a logic gate: NAND, NOR, NOT, and so on. Everything digital is built from gates. A modern chip has billions of transistors; neon_mxdot has a few thousand gates.

**Bits and buses.** A wire carries 0 or 1. A group of wires is a bus. An 8-bit bus holds 0 to 255, or, read as two's complement, −128 to 127 (that is the int8 activation).

**Combinational logic** has no memory. Its outputs depend only on its current inputs, like a function. An adder is combinational. After the inputs change, the output settles after a short **propagation delay**.

**Sequential logic** has memory. The basic memory cell is a **flip-flop** (flop): it copies its input D to its output Q on each rising edge of a clock, and holds it otherwise.

**The clock** is a signal that ticks regularly. Every flop in the design updates on the same edge. Between ticks, the combinational logic between flops computes. The rule that holds the whole thing together:

> Between two flops, the combinational logic must finish before the next clock edge.

That single rule is why clock frequency is limited by the *longest* path between any two flops, and why the next section matters.

```text
          clock edge                       clock edge
             │                                │
   ┌─────┐   │    ┌────────────────────┐      │   ┌─────┐
   │ flop├───┼───►│ combinational logic├──────┼──►│ flop│
   │  A  │   │    │  (adder, mux, ...) │      │   │  B  │
   └─────┘   │    └────────────────────┘      │   └─────┘
             │◄──── must settle within ──────►│
                      one clock period
```

At 50 MHz the period is 20 ns. neon_mxdot is constrained to 50 MHz in `syn/constraints.sdc`.

## 3. Thinking in hardware instead of software

You write hardware in a **hardware description language** (HDL): Verilog or SystemVerilog (this project), or VHDL. It looks like code. It is not.

| Software | Hardware |
| --- | --- |
| Statements run one after another | Everything exists at once and runs at once, every clock |
| A loop repeats in time | A loop usually *unrolls into copies* of the logic in space, or you build a counter and reuse one copy over several cycles |
| Variables live in memory | Registers are physical flops that cost area; wires cost nothing but have delay |
| Cost = instructions executed | Cost = area (gates, flops) and the longest delay path |
| Division, float math: library call | A divider or FPU is a block you design, and it is big |
| A bug: crash or wrong output | A bug: wrong output, or a design that cannot be built, or a latch you never intended |

A minimal example. This is a register that adds one each clock:

```systemverilog
always_ff @(posedge clk or negedge rst_n) begin
  if (!rst_n) count <= '0;          // reset: known starting value
  else        count <= count + 1;   // on every rising edge: copy (count+1) into the flop
end
```

`always_ff` means "this describes flops". The `<=` is a non-blocking assignment: all flops update together at the edge. The tools turn this into a flop plus an adder. Nothing "executes".

Two habits in the project's own rules (`ASIC_GUIDE.md` section 3) that prevent most beginner bugs: use `always_ff` with `<=` for flops and `always_comb` with `=` for logic, and size every constant (`8'd3`, not `3`), because Verilog arithmetic goes unsigned the moment one operand is unsigned.

**Pipelining**, the most important idea in fast hardware. If a long chain of logic limits your clock, cut it in half and put flops in the middle. Each half is shorter, so the clock can run faster. The price is latency (the answer takes two cycles) and extra flops. The FMA in neon_mxdot is a 14-stage pipeline for exactly this reason.

**Throughput versus latency.** A pipelined unit can accept a new job every cycle while earlier jobs are still in flight. neon_mxdot's FMA takes 14 cycles per job but is only needed once per 17 input bytes, so it keeps up.

## 4. The whole flow on one page

```mermaid
flowchart TD
    A["1. Spec and architecture<br/>what, exactly, and how fast"] --> B["2. Golden model<br/>bit-exact software reference"]
    B --> C["3. RTL design<br/>SystemVerilog"]
    C --> D["4. Verification<br/>simulation, coverage, formal"]
    D --> E["5. Synthesis<br/>RTL to gate netlist"]
    E --> F["6. Static timing analysis"]
    F --> G["7. Physical design<br/>floorplan, place, clock tree, route"]
    G --> H["8. Signoff<br/>DRC, LVS, STA, power, antenna"]
    H --> I["9. Tapeout<br/>GDSII to the foundry"]
    I --> J["10. Bring-up<br/>test the real chip"]
    D -. "bug found: fix and re-run" .-> C
    F -. "too slow: fix RTL or constraints" .-> C
    G -. "timing broken after wires: fix" .-> E
```

The output of the whole thing is a **GDSII** file: a stack of polygons, layer by layer, that the foundry turns into photomasks. Everything before it is a way of making sure that file is right.

Words you will hear constantly:

- **RTL**: register-transfer level, the HDL description of flops and the logic between them.
- **Front end**: stages 1 to 5. **Back end**: stages 7 to 9.
- **PPA**: power, performance (speed), area. Every choice trades these.
- **PDK** (process design kit): the foundry's package for one manufacturing process: transistor models, layout rules, a library of ready-made gates.
- **Standard cell**: a pre-drawn gate or flop (NAND2, DFF, ...) in the PDK. Synthesis builds your design out of these, like Lego.
- **Netlist**: a list of cells and how they are wired.
- **Corner**: a combination of process speed, voltage and temperature. Timing must hold in all of them.

## 5. Stage by stage, with neon_mxdot

### 5.1 Specification and architecture

Before any code, write down what the chip must do so exactly that two engineers would build the same thing. For arithmetic that means every rounding rule, every special case (zero, infinity, NaN, subnormal numbers), the byte-by-byte protocol, and the performance target.

`SPEC.md` is the model of this. A few things it settles that a beginner would not think to settle:

- **What happens on overflow?** The row reads as NaN until cleared. One defined output, so tests never need a tolerance.
- **What about subnormal (tiny) numbers?** Flushed to zero, documented in a deviation table versus IEEE and the GPU.
- **How do bytes move on and off the chip?** A valid/ready handshake over the 8 + 8 + 8 Tiny Tapeout pins (section 3.4 of the ASIC guide explains the protocol).
- **How fast is it?** A performance model: with 4 rows per group and one byte per cycle in, about 1.22 weights per cycle, or 61 million weights per second at 50 MHz. One 2880 x 2880 expert matrix would take about 0.14 s, against 31.6 µs on your RTX 3050. The spec says plainly that this shuttle chip is limited by its 8 input pins and exists to prove the function and the flow, not speed. The scale-up study (M7) is where speed is addressed.

That performance model is a roofline calculation, the same reasoning you already do on GPUs: if input bandwidth is the bottleneck, adding more arithmetic is wasted area.

### 5.2 The golden model

Write the same function as a plain Python program, **bit-exact**: not "close", but producing exactly the bits the hardware must produce. The RTL will be compared against it on every output bit.

`model/mxdot_model.py` uses only Python integers, never floats. Reason: every value in the datapath is an integer times a power of two, so the exact result is an integer pair (mantissa, exponent) and the single rounding step is one function you can test separately against exact `Fraction` arithmetic. Python 3.12 has no fused multiply-add, and relying on the host's float behaviour would make the reference untrustworthy.

There are two levels of reference:

1. **Algorithmic**: what the math is (the engine's float64 `gemv_q_ref`).
2. **Bit-accurate**: what the hardware outputs (the integer model). Checked against level 1 within a derived error bound (`nb * 2^-24 * sum|term|`), and against the RTL with exact equality.

### 5.3 RTL design

Write the synthesizable SystemVerilog. neon_mxdot is built in layers, each tested before the next uses it (the spec's rule: "every module has a cocotb test before it is used by another module"):

```text
mxdot_lane       one weight code x one activation          (combinational)
mxdot_dotpath    32-byte buffer + 2 lanes + running sum    (small datapath)
mxdot_fma        fp32 fused multiply-add                   (14-stage pipeline)
mxdot_core       frame state machine + accumulators        (control + glue)
tt_um_neon_mxdot pins + reset synchronizer                 (wrapper)
```

Three concepts you will meet in this RTL:

- **FSM (finite state machine)**: control logic as a set of named states (`IDLE`, `DX`, `XQ`, `ROW_E`, `ROW_CODES`, `READ_WAIT`, `SEND`). The core is an FSM reading a command byte stream.
- **Reset**: flops power up random. A reset signal forces control flops to a known state. Neon_mxdot uses *asynchronous assert, synchronous deassert*: reset can hit at any moment, but its release is re-timed to the clock with two flops so nothing sees it change near a clock edge (it is in `tt_um_neon_mxdot.sv`).
- **Hazards**: when a new input arrives while an old job is still in the pipeline. The spec lists four (H1 to H4) and how each is resolved, for example the FMA copies its operands when it accepts a job, so the next frame can overwrite the buffers immediately.

Notice one design saving in `mxdot_dotpath.sv`: the activation buffer *rotates*. Instead of two 16-to-1 byte multiplexers to select x[j], the 16 registers shift in a ring so the right element is always at position 0. A mux is area; a shift costs nothing extra because the flops are there anyway.

### 5.4 Verification

This is the biggest stage in industry, often more than half of all engineering effort. The project follows the standard structure:

```text
 stimulus ─► driver ──pins──► DUT ──pins──► monitor ─┐
 (random +         │                                 ▼
  directed)        └──► reference model ───────► scoreboard ──► pass / fail
                       (the golden model)             ▲
                                          coverage ◄──┘
```

- **Directed tests**: you pick inputs for known corners (zero, max, rounding ties).
- **Constrained random**: random inputs inside legal bounds, run with many seeds. Every random test here logs its seed and `SEED=<n> make test` replays a failure.
- **Coverage**: a count of which interesting cases actually happened. *Code* coverage says lines ran. *Functional* coverage says features were exercised (every weight code, every FMA path, every exponent gap). Passing tests only prove the cases you thought of; coverage shows what you missed.
- **Assertions and formal proofs**: a rule such as "valid never drops before the transfer happens" is written once; simulators check it every cycle, and a **formal tool** (SymbiYosys here) tries to *prove* it for all inputs, not just tested ones. Formal is strong on control logic and weak on wide arithmetic, so arithmetic is covered by simulation against the golden model and control by proofs. The `formal/` folder follows exactly that split.
- **Gate-level simulation (GLS)**: re-run a test on the synthesized netlist to catch reset and unknown-value (X) problems that RTL hides. `make gls`.
- **Regression**: run everything, every time. `make regress`.

The tools are **cocotb** (testbenches written in Python, which is why the golden model plugs in directly), **Verilator** (fast simulator that converts RTL to C++), and **Icarus Verilog** (slower, but needed for GLS with cell models).

### 5.5 Synthesis

Synthesis turns RTL into a **netlist of real standard cells** from the PDK. The tool (Yosys, with ABC for gate mapping) reads your logic, optimizes it, and picks cells like `sky130_fd_sc_hd__nand2_1` from a **Liberty** (`.lib`) file, which lists each cell's function, area, delay tables and power at each corner.

It needs **constraints** in an SDC file telling it the clock period and the timing budget of the I/O. A wrong constraint is worse than none, because it hides real failures. Look at `syn/constraints.sdc`:

```tcl
create_clock -name clk -period 20.0 [get_ports clk]     ;# 50 MHz
set_input_delay  8.0 -clock clk [get_ports {ui_in[*] ...}]   ;# 40% of the cycle belongs to the board
set_false_path -from [get_ports rst_n]                  ;# async reset: only feeds the synchronizer
```

After synthesis you get the first real numbers: cell count, area by module, and a delay estimate. Then **equivalence checking** (`syn/equiv.tcl`) proves the netlist computes exactly the same function as the RTL. It must be re-run after any netlist change, because a synthesis tool can have bugs and you cannot afford to find out in silicon.

### 5.6 Static timing analysis

STA checks timing on *every* path without simulating, using the cell delay tables. For each flop-to-flop path:

```text
setup slack = (clock period − setup time − uncertainty) − (clk-to-q + logic delay)      must be ≥ 0
hold  slack = (clk-to-q + logic delay_min) − hold time                                  must be ≥ 0
```

- **Setup** violation: the data arrives too late. Fix: slow the clock, add a pipeline stage, restructure logic, use faster cells.
- **Hold** violation: the data changes too soon after the edge. **Slowing the clock does not fix it.** It is a silicon killer; the layout tool inserts delay cells to repair it.
- **Slack** is the margin. NeonSilicon's `e2m1_mul` closed with 1.57 ns setup slack, which means the path had 1.57 ns to spare at a 10 ns clock.
- You check **multiple corners** because transistors are slower when hot, low-voltage and manufactured "slow", and faster otherwise. The Makefile synthesizes against tt (typical), ss (slow) and ff (fast) libraries for this reason.

### 5.7 Physical design

Now you place the cells on silicon and connect them. In order:

1. **Floorplan**: choose the die size and shape, where the pins go, and the utilization (the fraction of area covered by cells; 40 to 70 percent is typical because higher is hard to route).
2. **Power grid**: lay metal rails and straps so every cell gets VDD and ground without too much voltage drop (IR drop).
3. **Placement**: put each cell in a row position, minimizing wire length and congestion.
4. **Clock tree synthesis (CTS)**: build a buffered tree that delivers the clock to every flop at almost the same time. Hold problems appear and are fixed here, because real clock arrival times are now known.
5. **Routing**: draw the actual wires and vias on the metal layers.
6. **Optimization and fill**: fix remaining timing, add metal fill for density rules, add antenna-protection diodes (long wires collect charge during manufacture that can damage gates).

Open-source flow: **OpenROAD** does floorplan through routing; **LibreLane** (successor to OpenLane) wraps it with Yosys, Magic, KLayout and Netgen into one command. NeonSilicon already runs this: `make asic` hardens `e2m1_mul` in about 3.5 minutes.

### 5.8 Signoff

A final checklist. Every row must pass before the file goes out:

| Check | Meaning | Open-source tool |
| --- | --- | --- |
| DRC | The layout obeys the foundry's geometry rules (minimum widths, spacings) | Magic, KLayout |
| LVS | The transistors drawn match the netlist you meant | Netgen |
| Signoff STA | Timing holds in all corners using real extracted wire delays | OpenSTA |
| IR drop / EM | The power grid is strong enough and will not wear out | OpenROAD |
| Antenna, density | Manufacturing-process rules | Magic, KLayout |
| LEC | Final netlist equals the RTL | Yosys / EQY |

### 5.9 Design for test, power, and the rest

- **Power** = dynamic (switching: α·C·V²·f) plus leakage. Voltage is squared, so it is the strongest knob. Clock gating (stop the clock to idle registers) is the standard saving. Power numbers are only meaningful if you feed the estimator real switching activity from a simulation, which is why M5 plans to do exactly that.
- **DFT (design for test)**: factories need to test every chip for defects. Scan chains turn every flop into part of a shift register so internal state can be set and read. Open-source support is thin, so M5 plans a **built-in self test (BIST)**: an LFSR drives the datapath, a MISR compresses the outputs into a signature, and the chip raises a pass pin if it matches the golden model's prediction.
- **Clock-domain crossing**: only matters when two unrelated clocks meet. neon_mxdot has one clock, so it has none, but an asynchronous FIFO is the classic interview exercise, and the guide recommends writing one anyway.

### 5.10 Tapeout and bring-up

Tapeout is the handoff of the GDS. Masks take weeks, wafers take months. When chips come back, you power up carefully, check clock and reset, then run test scripts against the golden model on a board. Failures go on an **errata** list. For Tiny Tapeout, the demo board has a microcontroller that drives your pins; the V7 test in the spec is a script that streams real engine data and compares to the model.

## 6. The central trick: a multiplier-free weight times activation

Multipliers are big and slow in hardware. The point of the MXFP4 format is that this one multiplication disappears.

**MXFP4.** Weights come in blocks of 32. Each weight is a 4-bit **e2m1** number: 1 sign bit, 2 exponent bits, 1 mantissa bit. The possible magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. Each block shares one **e8m0** scale: an 8-bit exponent giving a power of two, 2^(E−127).

**The observation.** Double the magnitudes and you get the integers 0, 1, 2, 3, 4, 6, 8, 12. Each of those is 0, 1 or 3 shifted left by 0 to 3 places:

| e2m1 code (low 3 bits) | doubled magnitude | = base << shift |
| --- | --- | --- |
| 0 | 0 | 0 |
| 1 | 1 | 1 << 0 |
| 2 | 2 | 1 << 1 |
| 3 | 3 | 3 << 0 |
| 4 | 4 | 1 << 2 |
| 5 | 6 | 3 << 1 |
| 6 | 8 | 1 << 3 |
| 7 | 12 | 3 << 2 |

So weight x activation needs only: pick x or 3x (where 3x = x + 2x is computed once per activation), shift by 0 to 3, negate if the sign bit is set. That is a small mux, a shifter and an adder, which is what `mxdot_lane.sv` is.

**Worked example.** Weight code `0b0101` (sign 0, low bits 5 → doubled value 6, so the real value is 3.0) and activation x = −50:

```text
x3  = x + (x << 1) = -50 + -100 = -150
mag = x3 << 1                   = -300        (this is 6 * x, since code 5 means "3 shifted by 1")
sign bit is 0, so p = -300
real product = 3.0 * -50 = -150  ->  p is 2x that, because the values were doubled
```

The doubling is absorbed by the block scale: the chip uses `dw = 2^(E−128)` instead of `2^(E−127)`, one factor of 2 smaller. That is why the spec writes the scale as `2^(E-128)`.

Add 32 of those products and you have the exact integer **block dot**. It never exceeds 32 x 12 x 128 = 49,152, which fits in 17 signed bits, so the sum is *exact* with no rounding. Rounding happens once per block, in the FMA, where the dot is scaled by the two block scales and added to the running fp32 total. One rounding per block is what makes the golden model checkable bit for bit.

A GPU does a similar trick in software at about 0.5 instructions per weight. Hardware does it in a few gates.

## 7. Walking through the neon_mxdot design

Follow one BLOCK command through the chip, the way a debugger would. Block diagram from the spec:

```text
 in_data ──► frame FSM ──┬─► dx register ─────────────────────────────┐
                         ├─► activation buffer (2 x 16 bytes, rotating)│
                         │        │ x[j], x[j+16]                      │
                         └─► code byte ─► 2 lanes ─► block-dot sum     │
                                             │ dot, E                  │ dx
                                             ▼                         ▼
                                          FMA unit (shared by all rows)
                                             │
                                  acc[0..R-1] ──► READ serializer ──► out_data
```

A BLOCK frame arrives as bytes: opcode `0x02`, then 4 bytes of `dx` (the activation scale), 32 bytes of int8 activations, then for each of R rows, one `E` byte and 16 code bytes (two 4-bit codes per byte).

1. **Opcode byte**: the FSM sees `0x02` and moves to the `DX` state.
2. **`dx`**: 4 bytes land in a register.
3. **Activations**: 32 bytes shift into the rotating buffer, one per cycle.
4. **Row 0, `E`**: one byte, the row's shared scale.
5. **Row 0, codes**: 16 bytes, one per cycle. On each cycle, the low nibble pairs with `x[j]` and the high nibble with `x[j+16]`, two lanes each, and their products are added into a 17-bit running sum. The buffer rotates one place per byte. After 16 bytes, it has turned a full circle and is ready for the next row, and `dot` is complete.
6. **Hand-off**: the finished `dot` and `E` go to the FMA on the same clock edge as the 16th byte.
7. **FMA, 14 cycles**: check special cases → multiply `|dot|` by the 24-bit significand of `dx` two bits per cycle (radix 4, eight cycles) → pick the larger of product and accumulator → shift the smaller to align → add or subtract → count leading zeros and renormalize → round to nearest even with guard and sticky bits → write the accumulator.
8. **Rows 1 to 3** repeat steps 4 to 7. The FMA is shared, which works because rows arrive 17 bytes apart and the FMA finishes in 15 cycles.
9. **READ command**: the core waits for the FMA to go idle, then streams out 4 fp32 results, 16 bytes.

A few things to notice about the engineering choices, because they are the sort of reasoning a hardware interviewer wants to hear:

- One FMA is shared across R rows because a faster input would let you use more than one, but the pins can only feed one byte per cycle. Matching resources to the bottleneck is the design.
- Each extra row costs only 33 flops (a 32-bit accumulator and an overflow flag) and cuts bytes per weight from 1.69 (R=1) to 0.82 (R=4), because the activation bytes are shared across rows. Spec decision D7 sets R=4 by default and the final value after synthesis.
- The FMA normalizes `|dot|` *before* the multiply (decision D10). A 16-bit leading-zero count up front means the 40-bit product needs at most a one-bit correction, instead of a 40-bit count and a wide shifter afterwards. This is the sort of area/timing trade that separates a working design from a good one.
- Estimated size is about 690 flops (the 256-flop activation buffer is the biggest piece). That estimate gets replaced by real numbers at M4.

## 8. Getting real silicon, and what it costs

You cannot buy one chip. A foundry makes wafers with hundreds or thousands of chips on them, and a **mask set** (the photographic stencils) is the huge fixed cost.

| Route | Cost scale | Notes |
| --- | --- | --- |
| Simulation only | Free | What NeonSilicon's top-level plan uses. You stop at a clean GDS |
| FPGA | A board, tens to a few hundred dollars | Reprogrammable. Not an ASIC, but you can run the same RTL on real hardware |
| **Shuttle / MPW** (Tiny Tapeout, others) | Typically a few hundred dollars for a small tile; check the site for the current shuttle | Many designs share one mask set. The cheapest route to real silicon. Sky130 or a similar mature node |
| Dedicated mature-node run | Tens of thousands of dollars and up | Your own masks |
| Leading-edge node (a phone or GPU chip) | Tens of millions of dollars for masks and design | Where Nvidia and Apple work |

Sky130 is 130 nm, a process from around 2000. Current GPUs are on nodes more than 10 times smaller in feature size. That is why the spec says pJ-per-weight comparisons against the RTX 3050 need a technology-scaling caveat: a 130 nm chip is a *proof of method*, not a speed record.

Tiny Tapeout gives each design 8 inputs, 8 outputs, 8 bidirectional pins, a clock and a reset, which is why the neon_mxdot interface is a byte-wide valid/ready stream. Their GitHub Actions run the hardening flow for you, so you do not strictly need the full local flow to submit. Milestone M6 (a real shuttle slot) is explicitly marked in the spec as the user's decision because it costs money.

## 9. Tools on this machine

Everything runs inside WSL Ubuntu 24.04. The project's own Makefile is the entry point.

| What | Tools |
| --- | --- |
| Simulate | Verilator, Icarus Verilog |
| Testbench | cocotb + pytest (Python) |
| Lint | `verilator --lint-only -Wall` |
| Formal | SymbiYosys (`sby`) with Yosys and a solver |
| Synthesize | Yosys + ABC |
| Layout (RTL to GDS) | LibreLane (OpenROAD, Yosys, Magic, KLayout, Netgen) |
| Timing | OpenSTA (inside OpenROAD) |
| Waveforms | GTKWave, Surfer |
| PDK | SkyWater sky130 `sky130_fd_sc_hd` standard cells |

Commands, from `neon_mxdot/` inside WSL:

```bash
bash scripts/install_tools.sh   # once, needs ~4 GB free on C: because WSL's disk is there
make model    # golden model tests
make lint     # verilator -Wall, warnings are errors
make test     # cocotb RTL tests
make formal   # SymbiYosys proofs
make syn      # synthesize to sky130 at tt, ss, ff
make equiv    # RTL == netlist
make gls      # tests on the netlist
make regress  # everything
```

The commercial tools that appear in job ads (Synopsys VCS, Design Compiler, PrimeTime, Cadence Genus, Innovus, Siemens Calibre) are not available to individuals. The concepts and the constraint language (SDC) transfer directly, the commands do not. On a resume, name the open tools you actually ran.

## 10. A learning roadmap

Ordered so each step makes the next one possible. Time estimates are rough for a first pass with no prior hardware background.

| Step | Do | Source | Time |
| --- | --- | --- | --- |
| 1 | Digital logic basics: gates, flops, adders, state machines | HDLBits (free, in-browser, listed in NeonSilicon's plan); Harris & Harris | 1 to 2 weeks |
| 2 | Write and simulate small RTL: counter, shift register, UART, FIFO | NeonSilicon Phase 0 exercises | 1 to 2 weeks |
| 3 | Read `mxdot_lane.sv` and its test, run it, change it, break it | This project | 1 day |
| 4 | Read `model/mxdot_model.py` end to end and the rounding function | This project, with `ASIC_GUIDE.md` section 13 | 2 to 3 days |
| 5 | Read `mxdot_dotpath.sv`, then `mxdot_core.sv`, with the spec beside you | This project | 1 week |
| 6 | Run `make test` and `make formal`; read one waveform in GTKWave | This project | 2 to 3 days |
| 7 | Read `mxdot_fma.sv`, drawing the pipeline on paper first | This project, Muller's floating-point book if needed | 1 to 2 weeks |
| 8 | Run `make syn` and `make equiv`; read the area report by module | This project | 2 to 3 days |
| 9 | Learn STA: setup, hold, slack, corners | Bhasker & Chadha; OpenSTA docs | 1 week |
| 10 | Harden something small to GDS, view it in KLayout | NeonSilicon `make asic` on `e2m1_mul` | 1 day |
| 11 | Harden neon_mxdot (milestone M5) and fill the signoff table | This project | Open-ended |
| 12 | Decide whether to pay for a Tiny Tapeout slot (M6) | tinytapeout.com | Your call |

Core reading, in this order: Harris & Harris *Digital Design and Computer Architecture*; Weste & Harris *CMOS VLSI Design*; the four Cummings SNUG papers (free at sunburst-design.com) on blocking assignments, reset style, async FIFOs and CDC; the OCP Microscaling Formats v1.0 spec; Sze et al. *Efficient Processing of Deep Neural Networks*; Jouppi et al. 2017 on the TPU; Horowitz ISSCC 2014 "Computing's Energy Problem". The longer list is in `ASIC_GUIDE.md` section 18.

## 11. Glossary

| Term | Meaning |
| --- | --- |
| ASIC | Application-specific integrated circuit: fixed-function chip |
| RTL | Register-transfer level description of a design in an HDL |
| HDL | Hardware description language (Verilog, SystemVerilog, VHDL) |
| Flop | Flip-flop, a one-bit register updated on a clock edge |
| Netlist | List of cells and the wires between them |
| Standard cell | Pre-drawn gate or flop from the PDK |
| PDK | Process design kit from the foundry |
| Liberty (`.lib`) | File with each cell's function, area, timing and power |
| SDC | Constraint file: clock period, I/O timing, false paths |
| STA | Static timing analysis |
| Slack | Margin on a timing path; negative means it fails |
| Corner | A process / voltage / temperature combination |
| CTS | Clock tree synthesis |
| DRC | Design rule check: layout geometry |
| LVS | Layout versus schematic: layout matches netlist |
| GDSII / GDS | The layout file sent to the foundry |
| Tapeout | Handing the final GDS to the foundry |
| MPW / shuttle | Many designs sharing one mask set |
| DFT / scan / BIST | Making chips testable in manufacture |
| FMA | Fused multiply-add: a*b + c with one rounding |
| MXFP4 / e2m1 / e8m0 | 4-bit float with a shared 8-bit power-of-two scale per block |
| GEMV | Matrix times vector: LLM decode's main operation |
| GLS | Gate-level simulation |
| Golden model | Bit-exact software reference the hardware is checked against |
| PPA | Power, performance, area |
| Hazard | Conflict between a new input and an in-flight operation |

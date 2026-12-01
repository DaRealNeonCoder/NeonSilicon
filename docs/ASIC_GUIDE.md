# How professionals build an ASIC

A working guide for going from "I know digital logic" to "I have done the ASIC flow the way industry does it, and can show it". It is written against the project in this folder, `neon_mxdot` (spec: [../neon_mxdot/docs/SPEC.md](../neon_mxdot/docs/SPEC.md)), so every topic ends with what you will actually do on that chip.

Written 2026-11-29. Tool versions and shuttle offers change; check the links in [section 14](#14-tools-pdks-and-where-to-get-them) before relying on a specific one.

Contents

1. [The map: who does what, in what order](#1-the-map-who-does-what-in-what-order)
2. [Specification and architecture](#2-specification-and-architecture)
3. [RTL design](#3-rtl-design)
4. [Verification](#4-verification)
5. [Logic synthesis and constraints](#5-logic-synthesis-and-constraints)
6. [Static timing analysis](#6-static-timing-analysis)
7. [Power](#7-power)
8. [Design for test (DFT)](#8-design-for-test-dft)
9. [Physical design](#9-physical-design)
10. [Signoff and tapeout](#10-signoff-and-tapeout)
11. [After tapeout: bring-up and validation](#11-after-tapeout-bring-up-and-validation)
12. [ML accelerators specifically](#12-ml-accelerators-specifically)
13. [Number formats in hardware](#13-number-formats-in-hardware)
14. [Tools, PDKs and where to get them](#14-tools-pdks-and-where-to-get-them)
15. [Learning path mapped to the project](#15-learning-path-mapped-to-the-project)
16. [Putting it on a resume](#16-putting-it-on-a-resume)
17. [Interview topics](#17-interview-topics)
18. [Reading list](#18-reading-list)

---

## 1. The map: who does what, in what order

An ASIC (application-specific integrated circuit) is a chip whose logic is fixed at manufacture. The flow turns a written specification into GDSII, the polygon file a foundry turns into masks. In a company the flow is split between teams:

| Stage | Team | Main output | What "done" means |
| --- | --- | --- | --- |
| Architecture | Architects, performance modelling | Spec, performance model, PPA targets | Signed-off spec, model shows the targets are reachable |
| RTL design | Design engineers | Synthesizable SystemVerilog | Lint clean, passes the verification plan |
| Verification (DV) | Verification engineers | Testbenches, test plan, coverage | Coverage closed, no open bugs above an agreed severity |
| Synthesis | Front-end / implementation | Gate-level netlist | Meets timing with margin at the synthesis stage, equivalence proved |
| DFT | DFT engineers | Scan chains, test patterns, BIST | Target fault coverage reached (often 95-99%) |
| Physical design (PD) | Back-end engineers | Placed, routed layout | Timing, power, DRC and LVS clean |
| Signoff | STA, physical verification, power | Signoff reports | Every check passes in every corner and mode |
| Tapeout | Program | GDSII to the foundry | Foundry accepts the database |
| Bring-up | Post-silicon validation | Working boards, errata | Chip does what the spec says, or the errata say what it does not |

Words you will hear:

* **Front end** is spec, RTL, verification, synthesis. **Back end** is floorplan through GDSII.
* **PPA**: power, performance, area. Every decision trades these three.
* **PDK** (process design kit): the foundry's package for one process: transistor models, design rules, standard cell libraries, layer maps.
* **Standard cells**: pre-drawn gates (NAND2, DFF, MUX2, ...) at several drive strengths. Synthesis maps your logic onto them.
* **Macro / hard IP**: a pre-built block placed as one rectangle (SRAM, PLL, IO pad, a CPU from another team).
* **MPW / shuttle**: many designs sharing one mask set, which is how small teams and students get silicon.
* **Corner**: a combination of process (slow/typical/fast transistors), voltage and temperature. Timing must close in all of them.

In a company, verification is often more than half the engineering effort. A bug found after tapeout costs a mask set, months of schedule, or a recall. That is why the professional flow is mostly checking, and why your project should be too.

**How your GPU experience maps over.** You already think about the things that matter:

| GPU kernel world | ASIC world |
| --- | --- |
| Memory-bound vs compute-bound, roofline | Same, plus you choose the bandwidth and the compute |
| Registers, shared memory budget, occupancy | Area: every flop and SRAM bit costs silicon |
| Software pipelining, double buffering | Pipeline stages, ping-pong buffers |
| Producer/consumer queues | valid/ready handshakes, FIFOs |
| Warp divergence | Datapath idle cycles, utilization |
| Bit-exact reference checks (`gemv_q_ref`) | Golden model + scoreboard |
| Kernel tuning on a profile | Timing closure on an STA report |

The difference: a GPU kernel bug costs a recompile. A silicon bug costs the chip.

**On neon_mxdot:** you will play every role in the table above except bring-up, unless you pay for a shuttle seat.

---

## 2. Specification and architecture

The spec is the contract every other stage checks against. A professional spec states:

1. **Function**, exact enough that two engineers would build the same thing. For arithmetic this means bit-exact: rounding mode, overflow, NaN, denormal behaviour, summation order.
2. **Interfaces**: every port, its timing, the handshake protocol, reset values, what happens on illegal input.
3. **Performance targets**: throughput, latency, clock frequency, and what limits each.
4. **Area and power budgets.**
5. **Configuration and registers**: a register map if software talks to it.
6. **Verification requirements**: what has to be shown before tapeout.
7. **Open questions and decisions**, with the reason for each decision.

**Golden model.** Before RTL, someone writes a reference model in C++, SystemC or Python. It is bit-accurate, not "close": the RTL must match it on every bit of every output. Two levels are common:

* An **algorithmic model** (float64 numpy, like `gemv_q_ref` in `shaders/ML/tests/llm_formats.py`): says what the math is.
* A **bit-accurate model**: says exactly what the hardware outputs, including every rounding. The RTL is compared to this one. The bit-accurate model is compared to the algorithmic one with a tolerance.

**Performance model.** A spreadsheet or a short script that answers "how fast, at what cost" before any RTL exists. For a streaming design: bytes per cycle in, operations per cycle, cycles per output. If the model says the IO is the bottleneck, adding multipliers is wasted area.

**Microarchitecture document.** Below the spec: block diagram, pipeline stages, which register holds what in which cycle, FSM states. This is what a reviewer reads before reading your RTL.

**On neon_mxdot:** the spec is written ([SPEC.md](../neon_mxdot/docs/SPEC.md)). You will write the bit-accurate golden model in pure Python integers (section 13 explains why integers) and check it against the engine's `gemv_q_ref`.

---

## 3. RTL design

RTL (register-transfer level) describes registers and the combinational logic between them. Industry RTL is SystemVerilog (sometimes VHDL in Europe, aerospace and defence). You write a subset that synthesis tools understand.

### 3.1 The synthesizable subset, as habits

```systemverilog
// Flop with asynchronous active-low reset: the most common style.
always_ff @(posedge clk or negedge rst_n) begin
  if (!rst_n) q <= '0;
  else if (en) q <= d;          // non-blocking (<=) in sequential logic, always
end

// Combinational logic: always_comb, blocking (=), assign every output on every path.
always_comb begin
  y = '0;                       // default first: prevents latches
  unique case (sel)
    2'd0: y = a;
    2'd1: y = b;
    default: y = c;
  endcase
end
```

Rules that prevent most real bugs:

* `always_ff` for flops, `always_comb` for logic, never plain `always`. The tools then warn if you write a latch by accident.
* Non-blocking (`<=`) in `always_ff`, blocking (`=`) in `always_comb`. Mixing them is the classic simulation-vs-synthesis mismatch (Cummings, "Nonblocking Assignments in Verilog Synthesis", see the reading list).
* No `initial` blocks in design code (ASIC flops power up random; only reset sets them). No `#delays`.
* Every signal has one driver.
* Size every constant (`8'd3`, not `3`) and watch signed/unsigned: in Verilog, one unsigned operand makes the whole expression unsigned. This is the most common arithmetic bug, and your design is arithmetic.
* Parameterize widths and counts (`parameter int LANES = 2`), and check parameters with assertions.

### 3.2 Reset

* **Asynchronous assert, synchronous deassert** is the usual answer: the reset can arrive any time, but its release is synchronized to the clock with two flops so no flop sees the release near a clock edge.
* Not every flop needs a reset. Datapath registers that are always written before being read can skip it, which saves area. Control state (FSM, valid bits, counters) always gets one.

```systemverilog
// Reset synchronizer: async assert, sync deassert.
logic r1, r2;
always_ff @(posedge clk or negedge rst_n_async)
  if (!rst_n_async) {r2, r1} <= 2'b00;
  else              {r2, r1} <= {r1, 1'b1};
assign rst_n = r2;
```

### 3.3 FSMs

Two styles: one `always_ff` for the state register plus one `always_comb` for next state and outputs; or registered outputs when timing matters. Use an `enum` for states so waveforms show names. Have a `default` that goes to a safe state.

### 3.4 Handshakes: valid/ready

The protocol almost every block uses (AXI-Stream is the standard form):

* The producer drives `valid` and `data`. The consumer drives `ready`.
* A transfer happens on a clock edge where `valid && ready`.
* Once `valid` is high, the producer must hold `valid` and `data` stable until the transfer. `valid` must not depend combinationally on `ready` (otherwise two blocks can form a loop).
* `ready` may depend on `valid`.

These rules are exactly what you write as assertions (section 4.4). A **skid buffer** (a 2-entry buffer) lets you register `ready` for timing without losing data. Write one; it comes up in interviews.

### 3.5 Pipelining

A long combinational path limits the clock. Cutting it with registers raises frequency but adds latency and needs the control (valid bits) to move with the data. Rule of thumb: pipeline the datapath, keep a valid bit per stage, and stall the whole pipe with one `ready` (or use skid buffers between stages).

### 3.6 Clock domain crossing (CDC)

When a signal goes between two unrelated clocks, the receiving flop can go **metastable** (stuck between 0 and 1 for an unbounded time). The fixes:

* **Single bit, slow changing:** two-flop synchronizer. MTBF = e^(t_r / tau) / (T_w * f_clk * f_data), where t_r is the resolution time (about one clock period), tau and T_w are flop constants. Each extra flop multiplies MTBF by a huge factor.
* **Multi-bit values:** never synchronize the bits separately. Use a handshake (req/ack, each synchronized) or an asynchronous FIFO with Gray-coded pointers (one bit changes per increment, so a pointer sampled mid-change is off by at most one).
* **Pulses:** convert to a toggle, synchronize the toggle, detect the edge.

CDC is checked by dedicated tools (Spyglass CDC, Questa CDC). neon_mxdot has one clock, so it has no CDC, but learn the async FIFO anyway: it is the most common interview design question.

### 3.7 Lint

Lint tools (Synopsys SpyGlass, Cadence HAL, Verilator `--lint-only -Wall` in open source) catch width mismatches, latches, multiple drivers, unused signals, combinational loops. Industry runs lint on every commit and treats warnings as errors unless waived with a written reason.

**On neon_mxdot:** you will write the lane, block-dot, FMA and protocol RTL in SystemVerilog, keep it `verilator --lint-only -Wall` clean, use valid/ready inside, and write a reset synchronizer.

---

## 4. Verification

### 4.1 Plan first

A **verification plan** lists every feature in the spec, how it will be checked (directed test, random test, assertion, formal proof), and which coverage item proves it was checked. Signoff is "every line of the plan is green", not "the tests pass". Tests passing only tells you the tests you thought of pass.

### 4.2 Testbench structure

Every professional testbench, UVM or not, has the same parts:

```text
            +-------------+          +-----------+
 stimulus ->|   driver    |--pins--> |    DUT    |--pins--> monitor --+
 (random,   +-------------+          +-----------+                   |
 directed)        |                                                  v
                  +-----> reference model (golden) ---------> scoreboard
                                                               (compare)
                                       coverage collector <--- monitor
```

* **Driver**: turns transactions ("compute this block") into pin wiggles.
* **Monitor**: watches pins and rebuilds transactions. Passive, never drives.
* **Reference model**: computes the expected result from the same transaction.
* **Scoreboard**: compares DUT output to expected, reports mismatches.
* **Coverage**: records which interesting cases actually occurred.

**UVM** (Universal Verification Methodology, IEEE 1800.2) is the industry library that standardizes this in SystemVerilog: `uvm_driver`, `uvm_monitor`, `uvm_sequencer`, `uvm_agent`, `uvm_env`, `uvm_test`, with phases (build, connect, run, report) and a factory for swapping components. Most DV job ads ask for UVM. It needs a commercial simulator for full support (VCS, Xcelium, Questa). Verilator has been adding UVM support; check its current release notes.

**cocotb** is the same structure in Python, running against Icarus or Verilator. It is used in industry for some teams and widely in open-source silicon. For you it has one big advantage: the golden model can import the engine's own Python reference (`llm_formats.py`) directly.

### 4.3 Directed vs constrained random

* **Directed**: you pick the inputs. Needed for corners you know about (zero, max, ties in rounding).
* **Constrained random**: random inputs inside legal limits, often weighted toward interesting regions (e.g. 30% of activations at +-127). Finds the corners you did not think of. Run with many seeds; log the seed so any failure can be replayed.

### 4.4 Assertions (SVA)

Assertions state rules that must hold every cycle; the simulator checks them continuously, formal tools prove them.

```systemverilog
// Producer holds data stable while valid && !ready.
property p_stable;
  @(posedge clk) disable iff (!rst_n)
  (in_valid && !in_ready) |=> (in_valid && $stable(in_data));
endproperty
a_stable: assert property (p_stable);

// Every accepted block produces a result within 40 cycles.
a_latency: assert property (@(posedge clk) disable iff (!rst_n)
  (blk_start) |-> ##[1:40] blk_done);

c_tie: cover property (@(posedge clk) fma_round_tie);   // did we ever hit a rounding tie?
```

`|->` checks the consequent in the same cycle, `|=>` in the next. `cover` asks "can this happen", which is how you know a test reached a case.

### 4.5 Coverage

* **Code coverage** (line, branch, toggle, FSM state and transition): did the tests execute the code? Collected automatically. 100% code coverage does not mean the design is right.
* **Functional coverage**: did the tests exercise the features in the plan? You write it (covergroups in SV, `cocotb-coverage` in Python). For example: every e2m1 code x activation sign, every FMA path (add, cancel, overflow, zero), exponent differences binned 0, 1-23, 24-48, >48.

Coverage closure means: look at the holes, then either write a test that reaches them or show they cannot happen and exclude them.

### 4.6 Formal verification

A formal tool proves a property for all inputs and all reachable states, up to a depth, or completely by induction. Two kinds you should know:

* **Property checking** (Cadence Jasper, Synopsys VC Formal; SymbiYosys in open source): prove your SVA. Strong on control logic: handshakes, FIFOs, arbiters, "no deadlock".
* **Equivalence checking / LEC** (Synopsys Formality, Cadence Conformal; Yosys `equiv_*` and EQY in open source): prove two designs are the same function, e.g. RTL vs synthesized netlist. Every tapeout runs it after each netlist change.

Formal is weak on wide arithmetic (a 24x17 multiplier blows up the solver), so datapaths are covered by simulation against the golden model and control by formal.

### 4.7 Gate-level simulation (GLS)

Simulate the synthesized or routed netlist with the standard cell models, and with SDF timing annotation after layout. Catches reset and X-propagation problems that RTL simulation hides, and confirms the netlist works. Slow, so run a small subset of tests.

### 4.8 Regression

All tests, all seeds, run nightly (or on each commit in CI), with a dashboard of pass rate and coverage. Your version: a `make regress` target and a GitHub Actions workflow.

**On neon_mxdot:** cocotb testbench with driver/monitor/scoreboard against the bit-accurate golden model; directed corners plus constrained random; functional coverage of the FMA paths and e2m1 codes; SVA on the protocol, proven with SymbiYosys; GLS on the synthesized netlist; one `make regress`.

---

## 5. Logic synthesis and constraints

Synthesis turns RTL into a netlist of standard cells from a **Liberty** (`.lib`) file, which gives each cell's function, area, timing tables and power per corner. Commercial: Synopsys Design Compiler / Fusion Compiler, Cadence Genus. Open: Yosys + ABC.

What synthesis does: elaborate (expand parameters and generates), optimize logic, map to cells, size cells to meet timing, and report area, timing and power.

Synthesis needs **constraints** in SDC (Synopsys Design Constraints, a Tcl dialect that every tool reads):

```tcl
create_clock -name clk -period 20.0 [get_ports clk]        ;# 50 MHz
set_clock_uncertainty 0.25 [get_clocks clk]                ;# jitter + margin
set_input_delay  4.0 -clock clk [all_inputs]               ;# board/IO budget
set_output_delay 4.0 -clock clk [all_outputs]
set_load 0.05 [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 [all_inputs]
set_false_path -from [get_ports rst_n]                     ;# async reset
```

Other constraint types you should be able to explain: `set_multicycle_path` (a path allowed N cycles, e.g. a slow multiplier whose output is only sampled every N cycles), `set_false_path` (a path that never matters functionally), generated clocks, `set_max_transition`, `set_max_fanout`.

A wrong constraint is worse than none: a false path you declared by mistake hides a real failure. Constraints are reviewed like code.

After synthesis: run **LEC** (RTL vs netlist), read the timing report (worst path), area report (by hierarchy) and check that no flops were removed unexpectedly (a sign that logic is unused because of a bug).

**On neon_mxdot:** Yosys synthesis to the sky130 high-density library, an SDC file you write, area by module, the worst timing path at 50 MHz, Yosys equivalence of RTL vs netlist.

---

## 6. Static timing analysis

STA checks every path without simulation. A path starts at a flop's clock pin (or an input) and ends at a flop's data pin (or an output).

**Setup** (data must arrive before the capture edge):

```text
arrival  = t_launch_clk + t_clk_to_q + t_logic_max
required = T_period + t_capture_clk - t_setup - t_uncertainty
setup slack = required - arrival        (must be >= 0)
```

**Hold** (data must not change too soon after the capture edge):

```text
arrival  = t_launch_clk + t_clk_to_q_min + t_logic_min
required = t_capture_clk + t_hold
hold slack = arrival - required         (must be >= 0)
```

Things to understand, not memorize:

* Setup depends on the clock period; hold does not. A hold violation cannot be fixed by slowing the clock, so it is fatal in silicon. PD fixes hold by inserting delay buffers.
* **Clock skew** (capture clock later than launch) helps setup and hurts hold.
* **Corners**: setup is usually worst at slow process, low voltage, high temperature (and at low temperature in advanced nodes, "temperature inversion"); hold at fast process. Signoff runs all of them: **MCMM**, multi-corner multi-mode.
* **OCV** (on-chip variation): two paths on the same die are not identical, so STA derates launch and capture differently. AOCV and POCV are statistical refinements.
* **WNS / TNS**: worst negative slack, total negative slack. A timing report's first lines.
* Before layout, wire delay is estimated (wire-load models or placement-aware synthesis). After routing, it comes from **parasitic extraction** (SPEF), which is the only number that counts.

Commercial: Synopsys PrimeTime (the signoff standard), Cadence Tempus. Open: OpenSTA (used inside OpenROAD and OpenLane).

**On neon_mxdot:** OpenSTA reports at the tt, ss and ff corners after routing. You will read the worst setup and hold paths and explain them in the design report.

---

## 7. Power

* **Dynamic power** = alpha * C * V^2 * f: activity factor, switched capacitance, supply voltage, frequency. Voltage is squared, which is why lowering V is the strongest lever.
* **Leakage** flows whether or not anything switches. Grows with temperature and with low-threshold (fast) cells.
* **Clock gating**: stop the clock to registers that are not being written. The clock tree is often a large share of dynamic power. Synthesis inserts integrated clock gating cells (ICGs) where it sees an enable.
* **Operand isolation**: hold a datapath's inputs constant when its result is unused, so it does not toggle.
* **Multi-Vt**: use slow, low-leakage cells off the critical path and fast, leaky ones only on it.
* **Power domains and UPF** (Unified Power Format, IEEE 1801): switch off whole blocks, with isolation cells and retention flops. Mobile chips depend on this. neon_mxdot will not use it, but know what it is.
* **Power estimation**: use real switching activity from simulation (a VCD or SAIF file) rather than a default toggle rate. The number is only as good as the activity it was given.

Energy per operation is the number that compares architectures: pJ per weight here.

**On neon_mxdot:** OpenROAD power report with switching activity from a realistic simulation; pJ per MXFP4 weight, compared (carefully, different nodes) with the RTX 3050's energy per weight.

---

## 8. Design for test (DFT)

Manufacturing leaves defects: shorts, opens, weak transistors. Functional tests cannot reach most internal nodes in reasonable time, so the chip is built to be testable.

* **Fault models.** Stuck-at (a node stuck at 0 or 1) and transition (a node too slow to switch). Fault coverage is the percent of modelled faults the test patterns detect.
* **Scan.** Every flop is replaced with a scan flop (a mux in front of D). In test mode the flops form shift registers (scan chains): shift a state in, run one clock, shift the result out. This makes a sequential circuit testable as combinational logic.
* **ATPG** (automatic test pattern generation; Synopsys TetraMAX/TestMAX, Siemens Tessent, Cadence Modus) computes the patterns. **At-speed** tests launch and capture at the functional clock to catch transition faults.
* **MBIST**: SRAMs get a built-in self test controller running march algorithms.
* **LBIST**: logic BIST, with an LFSR generating patterns and a MISR compressing responses into a signature.
* **JTAG** (IEEE 1149.1): the standard test access port, and boundary scan for board-level interconnect tests.

Open-source DFT is thin (Fault, an open ATPG, exists but is not production grade), and Tiny Tapeout designs do not use scan. You can still show the skill with a self-test mode.

**On neon_mxdot (planned, M5):** a BIST mode: an LFSR drives the datapath, a MISR compresses the outputs, the chip compares against the signature the golden model predicts and raises a pass pin. This exercises the same ideas as LBIST.

---

## 9. Physical design

Netlist to layout. Commercial: Cadence Innovus, Synopsys IC Compiler II / Fusion Compiler. Open: OpenROAD (inside OpenLane / LibreLane).

1. **Floorplan.** Die and core size, aspect ratio, IO pin placement, macro placement (SRAMs at the edges, near what uses them), target utilization (fraction of the core area filled with cells; 40-70% is typical, higher is harder to route).
2. **Power planning.** Power rings around the core, straps across it, rails along the cell rows. Sized so that **IR drop** (voltage loss in the grid) stays within budget, often a few percent of VDD, and **electromigration** (metal wear from current density) stays within the rules.
3. **Placement.** Global placement (analytic, minimizes wire length and congestion), then legalization onto rows, then timing-driven optimization (resize, buffer).
4. **Clock tree synthesis (CTS).** Builds a buffered tree from the clock pin to every flop, targeting low skew and low insertion delay. Before CTS, timing assumes an ideal clock; after, it uses the real one, and hold violations appear and are fixed here.
5. **Routing.** Global routing (which regions each net uses), then detailed routing (exact tracks and vias on each metal layer), obeying design rules.
6. **Post-route optimization and ECOs.** Fix remaining timing, signal integrity (crosstalk: a switching neighbour slowing or glitching a net) and DRC. An ECO (engineering change order) is a small, local change to an almost-finished layout.
7. **Fill and finishing.** Metal fill for density rules (chemical-mechanical polishing needs even density), antenna fixes (long wires collect charge during manufacture and can damage gates; fixed with diodes or layer hops).

**On neon_mxdot:** the full OpenLane / LibreLane flow on sky130: floorplan sized to a Tiny Tapeout footprint, power grid, placement, CTS, routing, with reports at each step. You will look at the layout in KLayout and keep the screenshots for the report.

---

## 10. Signoff and tapeout

Before GDSII goes to the foundry, every check must pass:

| Check | What it proves | Commercial | Open |
| --- | --- | --- | --- |
| DRC | Layout obeys the foundry's geometric rules | Siemens Calibre, Synopsys IC Validator | Magic, KLayout |
| LVS | Layout's transistors match the netlist | Calibre | Netgen |
| Signoff STA | Timing in all corners with extracted parasitics | PrimeTime, Tempus | OpenSTA |
| IR / EM | Power grid is strong enough | Ansys RedHawk, Cadence Voltus | OpenROAD PSM |
| LEC | Final netlist equals RTL | Formality, Conformal | Yosys equivalence, EQY |
| Antenna, density, ERC | Manufacturing rules | Calibre | Magic, KLayout |

Then the database is "taped out" (the name is from when it went out on magnetic tape). Masks take weeks; wafers take months; on a shuttle the whole cycle is usually many months.

**On neon_mxdot:** a signoff table in the design report with every row filled, from your own runs.

---

## 11. After tapeout: bring-up and validation

When chips come back: power them up carefully (current limits), check the clock and reset, run the scan tests if any, then functional tests against the golden model on a board. Bugs found here go into an **errata** list with workarounds. Post-silicon validation engineers write the board-level test suites.

For a Tiny Tapeout chip, the demo board has a microcontroller that drives your pins and a clock you set; your test is a script that sends blocks and compares answers with the golden model.

---

## 12. ML accelerators specifically

This is the part of the field closest to NeonEngine, and the part to read most about.

* **Roofline.** Attainable throughput = min(peak compute, bandwidth x arithmetic intensity). LLM decode is a GEMV: 2 operations per weight and each weight is read once, so it is memory bound on any chip. In MXFP4 a weight is 4.25 bits, about 0.53 bytes, so intensity is about 3.8 operations per byte. An accelerator for decode is a weight-streaming engine: the job is to consume weights at the memory's rate with the least energy.
* **Prefill and training are GEMMs**, compute bound, which is where **systolic arrays** (a grid of multiply-accumulate cells passing operands to neighbours; Google's TPU) and tensor cores earn their area.
* **Dataflows.** Which operand stays in the processing element: weight stationary (TPU v1), output stationary, row stationary (Eyeriss). Each minimizes a different data movement. Data movement, not arithmetic, dominates energy: reading DRAM costs orders of magnitude more energy than an 8-bit add (see Horowitz's ISSCC 2014 energy table, and Sze et al. in the reading list).
* **Quantized datapaths.** Low-bit formats make multipliers tiny. An MXFP4 element times an int8 activation is a shift and an optional add (section 13), not a multiplier.
* **On-chip memory.** SRAM is most of an accelerator's area. Sizing buffers so each weight and activation is fetched from DRAM once is most of the design work.
* **The software interface.** Real accelerators need a driver, a command format, and a compiler or runtime. Your engine already has the runtime; the ASIC needs a byte protocol the engine (or a test script) can produce.

---

## 13. Number formats in hardware

You will build a floating-point unit, so this matters more than usual.

**IEEE 754 binary32 (fp32)**: 1 sign bit, 8 exponent bits (bias 127), 23 fraction bits with an implicit leading 1 for normal numbers. Exponent 0 is zero or subnormal, 255 is infinity or NaN.

**Rounding** to nearest, ties to even (RNE), using three extra bits below the kept bits:

* **guard** (first bit dropped), **round** (second), **sticky** (OR of everything below).
* Round up if guard and (round or sticky or the kept LSB). That last term is the tie-to-even rule.

**An FMA** (fused multiply-add, a*b + c with one rounding) is: multiply exactly, align the addend to the product, add, count leading zeros, normalize, round once. The alignment and normalization shifters and the leading-zero counter are most of the area. Cancellation (adding nearly opposite values) is the hard case: the result can lose many leading bits, which is why the normalize shifter must be wide.

**MXFP4** (OCP Microscaling spec v1.0): blocks of 32 elements in **e2m1** (1 sign, 2 exponent, 1 mantissa bit; values 0, 0.5, 1, 1.5, 2, 3, 4, 6) sharing one **e8m0** scale (an 8-bit power of two, 2^(E-127); 0xFF is NaN). Doubled, the magnitudes are the integers 0, 1, 2, 3, 4, 6, 8, 12. Each of those is 1, 3, or 0 shifted left by 0 to 3 bits:

| code (low 3 bits) | doubled value | = base x 2^s |
| --- | --- | --- |
| 0 | 0 | 0 |
| 1 | 1 | 1 << 0 |
| 2 | 2 | 1 << 1 |
| 3 | 3 | 3 << 0 |
| 4 | 4 | 1 << 2 |
| 5 | 6 | 3 << 1 |
| 6 | 8 | 1 << 3 |
| 7 | 12 | 3 << 2 |

So "weight x activation" is: pick x or 3x (3x = x + 2x, computed once per activation), shift by 0-3, negate if the sign bit is set. No multiplier. This is the central trick of neon_mxdot.

**Why the golden model uses Python integers.** Python 3.12 (your WSL version) has no `math.fma`, and numpy has none either. Every value in this datapath is an integer times a power of two, so the exact result is an integer pair (mantissa, exponent) and the only rounding is one function you write and test. That makes the golden model short, exact, and independent of the host's float behaviour.

---

## 14. Tools, PDKs and where to get them

### Commercial (what job ads name)

| Area | Synopsys | Cadence | Siemens EDA |
| --- | --- | --- | --- |
| Simulation | VCS | Xcelium | Questa |
| Formal | VC Formal | Jasper | Questa Formal |
| Lint / CDC | SpyGlass | Conformal / HAL | Questa CDC |
| Synthesis | Design Compiler, Fusion Compiler | Genus | |
| Equivalence | Formality | Conformal LEC | |
| STA | PrimeTime | Tempus | |
| Place and route | IC Compiler II, Fusion Compiler | Innovus | Aprisa |
| DFT / ATPG | TestMAX | Modus | Tessent |
| Physical verification | IC Validator | Pegasus | Calibre |

These need company or university licences. Individuals usually cannot get them, which is why open tools are the normal route for personal projects. The concepts transfer completely; the commands do not. On a resume, name the open tools you used and the concepts; do not list commercial tools you have not run.

### Open source (what you will use)

| Step | Tool |
| --- | --- |
| Simulation | Icarus Verilog, Verilator |
| Testbench | cocotb (+ cocotb-coverage) |
| Lint | Verilator `--lint-only -Wall` |
| Formal | SymbiYosys (sby) with Yosys |
| Synthesis | Yosys + ABC |
| Full RTL-to-GDS | OpenLane 2 / LibreLane (wraps OpenROAD, Yosys, Magic, KLayout, Netgen) |
| STA | OpenSTA |
| Layout view, DRC | KLayout, Magic |
| LVS | Netgen |
| Waveforms | GTKWave, Surfer |

### Open PDKs

* **SkyWater SKY130** (130 nm): the most used open PDK. Standard cells `sky130_fd_sc_hd`.
* **GlobalFoundries GF180MCU** (180 nm).
* **IHP SG13G2** (130 nm SiGe BiCMOS).

### Getting real silicon

* **Tiny Tapeout** (tinytapeout.com): a shuttle where each project gets one or more small tiles with 8 inputs, 8 outputs, 8 bidirectional pins, clock and reset, and the chip comes back on a demo board. You submit a GitHub repo built from their template; their GitHub Actions run the hardening flow, so you do not need the full flow locally to submit. Shuttle dates, the PDK in use, tile sizes and prices change between shuttles: check the site.
* Other MPW programs (university and foundry shuttles) exist and change often; search for current ones when you are ready.

**On this machine:** WSL Ubuntu 24.04 has none of these installed yet; apt offers Yosys 0.33, Verilator 5.020 and Icarus 12, cocotb comes from pip, and OpenLane / LibreLane runs in Docker (Rancher Desktop is installed). WSL currently has about 3 GB of RAM, enough for a design of this size. Setup steps are milestone M0 in the spec.

---

## 15. Learning path mapped to the project

Each phase teaches one stage of the flow by doing it on neon_mxdot. Read the "learn" column before starting the phase; the "show" column is what you keep for the portfolio.

| Phase | Learn | Do (spec milestone) | Show |
| --- | --- | --- | --- |
| 1. Spec | Sections 2, 12, 13 | Read SPEC.md and challenge every decision; write the performance model | Spec + model in the repo |
| 2. Golden model | Section 13, rounding | M1: bit-accurate Python model, checked against `gemv_q_ref` | Test log: model vs reference |
| 3. RTL | Section 3 | M2-M3: lane, block dot, FMA, protocol, top | Lint-clean RTL, block diagram |
| 4. Verification | Section 4 | M2-M3: cocotb tests, coverage, SVA, SymbiYosys proofs | Coverage report, proof log, a bug you found |
| 5. Synthesis + STA | Sections 5, 6 | M4: Yosys + SDC + OpenSTA, equivalence, GLS | Area table, worst path explained |
| 6. Physical design | Sections 9, 10 | M5: OpenLane / LibreLane to GDS, DRC/LVS clean | Layout render, signoff table |
| 7. Power + DFT | Sections 7, 8 | M5: power report with real activity, BIST mode | pJ/weight number, BIST test |
| 8. Tapeout (optional, costs money) | Section 11 | M6: Tiny Tapeout submission | Shuttle project page |
| 9. Scale-up study | Section 12 | M7: 16-row macro PPA vs the GPU | Design report |

Alongside, do the classic exercises that are not in this chip but come up in every interview: an async FIFO with Gray pointers, a skid buffer, a round-robin arbiter, a reset synchronizer, a 2-flop synchronizer with an SVA check. Each is under 100 lines; verify each with cocotb and a SymbiYosys proof. They can live in `hw/exercises/`.

---

## 16. Putting it on a resume

Rules:

* Claim only what you did, in the words that are true. "Designed and verified" when the RTL passes your tests. "Hardened to GDSII, DRC/LVS clean" only after signoff runs pass. "Taped out" only after a shuttle accepts the design. "Silicon-validated" only after you test returned chips.
* Put numbers in: frequency, area, cell count, coverage, energy per operation, bugs found.
* Link the repo. A reviewer will open it. Make the README show the block diagram, the verification results, the layout picture and the signoff table on the first screen.

Example bullets, to be filled with your measured numbers once the milestones are done (the brackets are placeholders, not results):

* Designed an MXFP4 x INT8 dot-product accelerator for LLM decode in SystemVerilog, implementing the per-block arithmetic of my Vulkan LLM engine's GPU kernel (fp32 FMA, round to nearest even), bit-exact against a golden model ([N] cells).
* Built a cocotb verification environment with a bit-accurate Python golden model, constrained-random stimulus and functional coverage ([X]% of [Y] coverage points); proved handshake and liveness properties with SymbiYosys.
* Synthesized and hardened the design on SkyWater 130 nm with OpenLane / LibreLane: [F] MHz at the slow corner, [A] um^2, DRC/LVS clean, [P] pJ per weight.
* (If done) Taped out on Tiny Tapeout [shuttle] and validated returned silicon against the golden model.

Skills line: SystemVerilog, RTL design, cocotb, SVA, formal verification (SymbiYosys), Yosys, OpenROAD / OpenLane, OpenSTA, SDC, STA, SkyWater 130 nm, floating-point arithmetic design, Python, plus your GPU / Vulkan / LLM experience, which is a strong combination for ML accelerator roles.

---

## 17. Interview topics

Be able to answer these without notes; most come straight out of the sections above.

RTL and logic

* Blocking vs non-blocking; what goes wrong if you mix them.
* How do latches get inferred, and how do you avoid them.
* Write an FSM that detects a pattern; Moore vs Mealy.
* Design a skid buffer; why `valid` must not depend on `ready`.
* Sync vs async reset; why async-assert sync-deassert.
* Design an async FIFO; why Gray code; how full and empty are computed.
* FIFO depth for a burst: writes of B words at f_w, reads at f_r with idle cycles. Depth >= B - (words read during the burst).
* Metastability, the MTBF formula, why two flops.
* Clock gating: why a plain AND gate glitches, how an ICG cell (latch + AND) avoids it.

Timing

* Setup and hold equations; which one the clock period fixes; how skew affects each.
* What to do about a setup violation (pipeline, restructure logic, upsize cells, use faster cells, useful skew) and a hold violation (insert delay).
* What multicycle and false paths are, and the danger of each.
* Why timing is checked in several corners.

Verification

* Testbench components; what a scoreboard does; why a monitor is passive.
* Code vs functional coverage; why 100% code coverage is not enough.
* Write an SVA for a handshake; `|->` vs `|=>`.
* UVM phases and the factory, in outline.
* What formal is good and bad at.

Physical and DFT

* Floorplan to GDSII steps in order.
* What CTS optimizes; why hold fixing happens after CTS.
* IR drop, electromigration, antenna, crosstalk: one sentence each.
* Scan chains and stuck-at faults; what ATPG produces.

Arithmetic (strong for ML hardware roles)

* Round to nearest even with guard/round/sticky.
* Why an FMA is more accurate than multiply-then-add.
* Booth encoding; Wallace/Dadda trees vs carry-save adders.
* Leading-zero counting.
* Fixed point vs floating point, and block floating point / MX formats.

---

## 18. Reading list

Pick by phase; you do not need all of them.

Design and digital

* N. Weste, D. Harris, *CMOS VLSI Design: A Circuits and Systems Perspective*: the standard chip-design textbook (cells, timing, power, design flow).
* D. Harris, S. Harris, *Digital Design and Computer Architecture*: SystemVerilog idioms, if you want a refresher.
* S. Sutherland, *RTL Modeling with SystemVerilog for Simulation and Synthesis*: synthesizable coding style in depth.
* C. Cummings's SNUG papers (free at sunburst-design.com): "Nonblocking Assignments in Verilog Synthesis, Coding Styles That Kill!", "Synchronous Resets? Asynchronous Resets? I am so confused!", "Simulation and Synthesis Techniques for Asynchronous FIFO Design", "Clock Domain Crossing (CDC) Design & Verification Techniques Using SystemVerilog". These four are asked about in interviews.

Verification

* C. Spear, G. Tumbush, *SystemVerilog for Verification*: testbenches, constrained random, coverage, the base for UVM.
* The cocotb documentation (docs.cocotb.org) and the SymbiYosys documentation (symbiyosys.readthedocs.io).
* E. Seligman, T. Schubert, M. V. A. K. Kumar, *Formal Verification: An Essential Toolkit for Modern VLSI Design*.

Timing, physical design, test

* J. Bhasker, R. Chadha, *Static Timing Analysis for Nanometer Designs*.
* A. Kahng, J. Lienig, I. Markov, J. Hu, *VLSI Physical Design: From Graph Partitioning to Timing Closure*.
* M. Bushnell, V. Agrawal, *Essentials of Electronic Testing for Digital, Memory and Mixed-Signal VLSI Circuits*.
* The OpenROAD and OpenLane / LibreLane documentation: the step-by-step flow, with every report explained.

Arithmetic and ML hardware

* J.-M. Muller et al., *Handbook of Floating-Point Arithmetic*: rounding and FMA design.
* V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer, *Efficient Processing of Deep Neural Networks*: dataflows, energy, quantization.
* N. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit" (ISCA 2017).
* OCP, *Microscaling Formats (MX) Specification v1.0* (2023): the MXFP4 definition.
* M. Horowitz, "Computing's Energy Problem (and what we can do about it)", ISSCC 2014: the energy-per-operation table.

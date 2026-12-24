# Contributing to `NeonLoop-54` (`glm54/`)

Welcome! `NeonLoop-54` is a collaborative, open-source, speed-first multi-chip ASIC design for **`zai-org/GLM-5.4`** inside `NeonSilicon`. Every block is written from scratch in synthesizable SystemVerilog, verified bit-exact against an independent Python golden model, formally proven with SymbiYosys, and timed/hardened using $0 open-source EDA tools (ASAP7 + SKY130).

Start by reading [`glm54/docs/PLAN.md`](docs/PLAN.md) and the frozen wire contract in [`glm54/docs/SPEC.md`](docs/SPEC.md).

For [WP-0.4 golden vectors](docs/mini.md), download the `glm54-mini` CI artifact or run `python glm54/model/glm54_mini.py` from the repository root with NumPy 2 installed.

---

## 1. Quick-Pick Starter Tasks (`good-first-issue`)

| Work Package | Module / Tool | Track | Why It's a Great First PR |
| :--- | :--- | :---: | :--- |
| **WP-4.2** | `glm54/rtl/moe/moe_union_sched.sv` | RTL / Control | Clean FSM/bitmask unit deduplicating 4 tokens' Top-8 expert IDs into a unique-expert stream |
| **WP-6.1** | `glm54/rtl/c2c/d2d_flit_link.sv` | RTL / NoC | Credit-based 3-VC flit link with CRC and formal credit conservation |
| **WP-8.3** | `tools/glm54_weight_pack.py` | Python / ML | Standalone safetensors sharder & Hybrid MXFP4-FP8 binary packer |
| **Toolstack Bounty** | Any missing EDA / verification helper | Python / EDA | Hit a bottleneck in multi-die debugging, formal coverage, or PnR? File or claim a `toolstack-bounty` issue! |

---

## 2. How to Claim & Ship a Work Package

1. **Claim before coding:** Open or find the GitHub Issue for `WP-X.Y` (using the *GLM-5.4 Work Package* template) and comment `/claim WP-X.Y`.
2. **Never edit generated interface files by hand:** All shared bus structs, enums, and CSR addresses live in [`glm54/docs/spec.json`](docs/spec.json). If you need a wire change, propose it in `spec.json` and run:
   ```bash
   python3 tools/glm54_specgen.py
   ```
   This regenerates `glm54/rtl/glm54_pkg.sv`, `glm54/model/glm54_types.py`, and `glm54/docs/SPEC.md` atomically. CI runs `--check` and fails on drift.
3. **File ownership (zero merge conflicts):** Each work package owns its own isolated files:
   * RTL: `glm54/rtl/<subsys>/<module>.sv`
   * Golden model: `glm54/model/<module>.py`
   * Simulation testbench: `glm54/tb/test_<module>.py`
   * Formal proof: `glm54/formal/<module>.sby`
   * Tier-2 physical config: `glm54/asic/<module>/config.json`
4. **Reuse hardened `NeonSilicon` blocks & tools:** Import proven leaf modules from `rtl/{common,norm,act,attn,mx}/` and reuse existing EDA scripts in `tools/` (`neon_lint_cdc.py`, `bench_asap7.sh`, `neon_hier_pnr.py`, `neon_perfetto.py`, `neon_scorecard.py`, `asic/librelane.sh`).

---

## 3. Two-Tier PR Merge Gates

To keep contributor velocity high without compromising bit-exactness or multi-GHz speed, verification is split into two tiers:

### Tier 1 — Required to Merge Any RTL PR (Fast CI, `< 5 min`)
Every RTL PR must pass all four checks:
1. **Strict Lint & CDC:** Zero warnings in `verilator --lint-only -Wall`, `slang`, and `python3 tools/neon_lint_cdc.py`.
2. **Bit-Exact Golden Match:** Independent Python golden model (`glm54/model/<mod>.py`) matched bit-for-bit in **both Verilator and Icarus** via `cocotb` + `pytest`, including corner cases (NaN scales `0xFF`, subnormals, tie-breaking, mid-burst resets, and randomized `ready/valid` backpressure).
3. **Formal Proof:** `SymbiYosys` (`sby`) proving safety invariants (handshake stability, no overflow/underflow, reset clearing, deadlock freedom) plus reachable `cover` properties.
4. **ASAP7 Speed Check:** `tools/bench_asap7.sh` synthesis/STA summary (`Fmax` against the `1.5 GHz` target, cell area, and impact on `tools/glm54_perf_sim.py` projected pod `tok/s`).

### Tier 2 — Parallel Physical Hardening PRs (Claimable Separately!)
Physical design & PnR specialists can claim Tier-2 hardening tickets for any merged Tier-1 block:
1. **ASAP7 7nm Routed PnR:** Close extracted setup/hold/slew STA at **`>= 1.5 GHz`** using `tools/neon_openroad_tile.py` / `tools/neon_hier_pnr.py`.
2. **SKY130 LibreLane GDS:** Clean layout via `asic/librelane.sh` with **0 Magic DRC, 0 KLayout DRC, 0 LVS, 0 antenna**, plus passing routed Gate-Level Simulation (`tools/neon_sdf_gls.py`).

---

## 4. RTL & Coding Conventions

* Begin every SystemVerilog file with `` `default_nettype none `` and import `glm54_pkg::*`.
* Use **synchronous active-low reset** (`rst_n`) on datapath/FSM registers unless an explicit clock-domain crossing requires async reset (checked by `tools/neon_lint_cdc.py`).
* Use `ready/valid` elastic handshakes on all module boundaries: once `valid` is asserted, payload and `valid` MUST remain stable until `valid && ready`.
* **Fixed-order FP32 reductions:** In any multi-die collective (`W6`) or multi-lane dot product (`W1`, `W3`), reduction tree order must be strictly fixed and independent of arrival skew so simulation stays bit-exact against `glm54/model/`.
* **No vendor IP, no HLS, no paid tools.** Behavioral SRAM macros must synthesize cleanly and pair with OpenRAM/ASAP7 wrappers in `W5`.

---

## 5. Local Quickstart

Inside WSL (`Ubuntu-24.04`) after installing the OSS CAD Suite (`setup_wsl.sh`):

```bash
source env.sh
make glm54-check                # specgen --check + SV package lint + Phase 0 pytest + pod perf sim
python3 tools/glm54_perf_sim.py # print full 1,248-die NeonLoop-54 tok/s roofline & ablation tables
```

---

## 6. Open Toolstack Bounties (`Workstream W8`)

Developing a 1,248-die ASIC exposes tooling gaps faster than any single-chip project. If you spot a missing script, linter check, waveform helper, formal harness, or PnR automation step while working on `glm54/`, open a **GLM-5.4 Toolstack Bounty** issue (label `toolstack-bounty`)—contributions to the open-source ASIC dev stack are just as valued as RTL!

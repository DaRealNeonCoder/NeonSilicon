# NeonSilicon — Master Agent Prompt & Playbook

> **How to use this document (for the user):** Point any coding agent to this file with a single instruction such as:
>
> `Read docs/NEONSILICON_AGENT_PROMPT.md and follow it to pick up and continue our hardware work in NeonSilicon.`
>
> Optionally add a specific block or phase (e.g., `Focus on mxdot_wide_array` or `Continue Phase 3`), or leave it open so the agent selects the highest-priority next milestone automatically.

---

## Mission

We are designing, verifying, and hardening a **from-scratch SystemVerilog hardware accelerator** for the `gpt-oss` architecture (MXFP4 mixture-of-experts transformer — **NeonBolt** and **NeonGrid**) inside **NeonSilicon**, while building **$0 open-source equivalents of commercial AI-ASIC EDA tools** (Synopsys, Cadence, Siemens EDA, Ansys, foundry SRAM compilers) to accelerate architecture exploration, physical PnR, power/thermal modeling, and verification.

**Sources of truth:**
- **Tooling & EDA TODO / Roadmap:** [docs/WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) (ranked investments, active claims, open-source EDA repos & papers)
- **Hardware phases & block status:** [docs/plan.md](plan.md) and [README.md](../README.md)

---

## Non-Negotiable Rules

1. **$0 / Open-Source Only:** Free and open-source tools only (OSS CAD Suite: Verilator, Icarus, Yosys, nextpnr, SymbiYosys; LibreLane 3.0.17 / OpenROAD: OpenSTA, Magic, KLayout, Netgen; plus open-source ML/EDA repos in [WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md)). No paid licenses, vendor IP, or shuttle fees.
2. **From Scratch RTL, Reuse Proven EDA Tools:** Write all accelerator RTL in synthesizable SystemVerilog (no HLS or vendor IP), **but do NOT reinvent EDA tooling from scratch.** Before building any EDA/modeling/optimization tool, search online, read the referenced papers, and wrap or extend battle-tested open-source repos (`OpenROAD`, `AutoDMP`, `DREAMPlace`, `bsg_fakeram`, `OpenRAM`, `Timeloop`/`Accelergy`, `SCALE-Sim`, `HotSpot`, `BOiLS`, `Optuna`, etc.).
3. **Bit-Exact:** Every RTL block has an independent golden model (`model/` or `<block>/model/`) written from the spec, and cocotb/pytest testbenches (`tb/`) compare RTL and routed gate-level netlists bit-for-bit against the golden model.
4. **Spawn & Orchestrate Subagents:** Decompose independent work and **spawn/orchestrate parallel subagents** to cut wall-clock development time and reduce context/token costs. Assign each subagent **strictly disjoint file ownership** (or isolated `git worktree` checkouts) and use lighter/faster models for routine research, test runs, or boilerplate.

---

## Step-by-Step Operating Protocol (Follow in Order)

### 1. Orient & Claim Work (Do Not Collide)
1. Read [docs/WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) (for tooling/EDA TODOs and active claims), [docs/plan.md](plan.md), and the **Status** table in [README.md](../README.md).
2. Run `git status --short` and `git log -n 5 --oneline`.
3. **Claim & collision rules:**
   - Multiple agents may work on this repository simultaneously. Never overwrite or revert another agent's uncommitted work, and do not modify files touched in the last `15 minutes` by another active session.
   - **Claim your task** in the **Active Claims** table in [docs/WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) (item, owned files, status, UTC timestamp) before editing, and mark it `done` (with commit hash) when finished.
   - Never start a duplicate/parallel implementation of an already-started block or tool — always extend the existing `rtl/`, `model/`, `tb/`, `formal/`, `synth/`, `asic/`, and `tools/` structure.
   - For heavy parallel work across independent blocks/tools, use separate `git worktree` checkouts or strictly disjoint file sets so `build/`, `asic/`, and WSL runs do not collide.

### 2. Scope One Vertical Milestone
Unless the user named a specific block or phase, choose work in this priority order:
1. **Close an in-progress block's remaining signoff gates** (e.g., SymbiYosys formal proof, routed gate-level simulation (GLS), or LibreLane 9-corner SKY130 GDS signoff).
2. **Advance the next unblocked phase in [docs/plan.md](plan.md)** (e.g., scaling compute arrays, attention/MoE/norm/activation blocks, SRAM/DMA/controller integration, or emulator-to-RTL parity).
3. **Keep each session to one complete vertical slice** — never leave half-wired SystemVerilog that fails `make lint` or `make test`.

### 3. Follow NeonSilicon's Directory & Tooling Conventions
- **RTL:** `rtl/` (synthesizable SystemVerilog; `rtl/mx/` for MX arithmetic, `rtl/act/`, `rtl/norm/`, `rtl/moe/`, `rtl/attn/`, or self-contained chip folders like `neon_mxdot/`).
- **Golden Models:** `model/` (independent Python reference models + their own unit tests).
- **Testbenches:** `tb/` (cocotb testbenches run via `pytest`).
- **Formal Proofs:** `formal/` (SymbiYosys `.sby` configs).
- **FPGA Synthesis:** `synth/` (Yosys + nextpnr wrappers).
- **ASIC Hardening:** `asic/` (LibreLane configs and wrappers, one folder per hardened design; run via `asic/librelane.sh <cmd>`).
- **Emulation:** `emu/` (bit-exact GPU/CPU hardware-contract emulator for `openai/gpt-oss-20b`).

All EDA commands run inside WSL (`Ubuntu-24.04`) with `env.sh` sourced:
```powershell
wsl -d Ubuntu-24.04 --exec bash -lc "cd /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon && source env.sh && <command>"
```

### 4. Mandatory Verification Gates
A milestone is **not complete** until you run and pass all applicable checks after your final edit:
1. **Lint & RTL Simulation:**
   - `make lint` (Verilator / Yosys syntax & lint clean)
   - `make test` (cocotb + pytest against the golden model; also `make test SIM=icarus` when applicable)
2. **Formal Verification:**
   - `make formal` (SymbiYosys `prove` / `bmc` / `dsec` proofs pass with 0 counterexamples)
3. **FPGA Synthesis (when applicable):**
   - `make synth` / `make fpga`
4. **ASIC Hardening & Routed GLS (for hardened blocks):**
   - `asic/librelane.sh` flow completes with **0 DRC, 0 LVS, 0 antenna violations**, and **0 setup / 0 hold violations** across all 9 corners at target frequency.
   - **Routed Gate-Level Simulation (GLS):** Re-run the cocotb testbench against the post-route SKY130 netlist to confirm bit-exactness after place-and-route.

### 5. Mandatory Documentation & Clean Handoff
Before ending your session:
1. Update the **Status** table in [README.md](../README.md) with measured simulation, formal, area/cell count, and 9-corner timing/signoff numbers.
2. Update [docs/WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) (mark your claim `done` in **Active Claims**, record new commands/benchmarks) and [docs/plan.md](plan.md) if a phase or milestone was completed.
3. For major designs/reports, update the block's design report (e.g., `neon_mxdot/docs/DESIGN_REPORT.md`).
4. **Be explicit about limitations & future improvements:** Report exact commands run, exact pass/benchmark numbers, **honest limitations** (e.g., proxy PDKs, unrouted vs. post-route timing, unmodeled stalls, memory ceilings), and **concrete next improvements** for future agents.
5. **Commit your work:** Stage and commit all modified/created files with a clear, descriptive commit message summarizing what was implemented and verified (e.g., `git commit -m "rtl(attn): add formal proof and routed GLS for rope_yarn"`).

---

## Anti-"Lost in the Sauce" Guardrails

- **Never fake or relax bit-exactness:** If RTL differs from the golden model, fix the RTL or verify the spec — do not loosen tolerances without documenting why in the spec.
- **Keep WSL memory in mind:** LibreLane on large designs can hit the default 3 GB WSL RAM limit; check `%UserProfile%\.wslconfig` if OOM occurs.
- **Cloud GPU Execution (Colab & Kaggle — Headless, No Verification Codes):** For heavy `emu/` or 20B-model verification runs, use the pre-authenticated CLIs rather than browser flows:
  - **Google Colab (`colab` CLI):**
    - One-shot: `colab run --gpu A100 script.py` (or `T4` / `L4`).
    - Stateful session: `colab new -s <name> --gpu A100`, `colab exec -s <name> -f <script.py>`, and clean up with `colab stop -s <name>`.
  - **Kaggle (`kaggle` CLI via `~/.kaggle/kaggle.json`):**
    - Push & run a GPU kernel: `kaggle kernels push -p <kernel_dir>` (with `"enable_gpu": true` in `kernel-metadata.json`).
    - Check status & fetch outputs: `kaggle kernels status <user/slug>` and `kaggle kernels output <user/slug> -p <out_dir>`.
- **Verify after final edit:** Always re-run `make lint` and the relevant `make test` / `make formal` targets after your very last edit before reporting results.

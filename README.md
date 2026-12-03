# NeonSilicon

A from-scratch hardware accelerator for the gpt-oss architecture (MXFP4 mixture-of-experts transformer), the model family trained and run by `NeonML`. Written in SystemVerilog, checked bit for bit against a golden model, and taken to FPGA timing and ASIC layout with free, open-source tools only.

The phases are in [docs/plan.md](docs/plan.md).

## Rules

- **$0.** Free and open-source tools only. No boards, shuttle fees or paid licenses. FPGA results come from simulation plus real place-and-route numbers; the ASIC ends as a GDS.
- **From scratch.** No HLS, no vendor IP, no SoC generators. Every block is written here.
- **Bit-exact.** Every block has a golden model written independently from the spec, and tests compare the two exactly.

## Layout

| Path | What |
|---|---|
| `rtl/` | Synthesizable SystemVerilog (`rtl/mx/`: MX number-format arithmetic) |
| `model/` | Golden models, written from the spec tables, plus their own tests |
| `tb/` | cocotb testbenches, run through pytest |
| `formal/` | SymbiYosys proofs |
| `synth/` | Synthesis and place-and-route wrappers (FPGA) |
| `asic/` | LibreLane configs and wrappers, one folder per hardened design |
| `tools/` | Report helpers |
| `emu/` | Bit-exact GPU (Triton/CUDA) & CPU hardware-contract emulator for `openai/gpt-oss-20b` (`gpt_oss_asic_emu.py`, 50k-corner test suite, Colab/Kaggle verification & real-weight exporter notebook) |
| `neon_mxdot/` | Self-contained chip design with its own Makefile and flow: MXFP4 x INT8 decode GEMV engine (spec, golden model, bundled `mxfp4_ref.py` MXFP4/int8 reference, RTL + BIST, cocotb, formal, synthesis, LibreLane GDS + signoff report) |
| `docs/ASIC_GUIDE.md`, `docs/ASIC_FROM_ZERO.md` | Learning guides: how industry builds an ASIC, mapped to `neon_mxdot` (the second one starts from zero) |

## Setup (once)

The toolchain is the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build): Yosys, nextpnr, Verilator, Icarus, SymbiYosys and solvers, plus a Python with cocotb and pytest. In PowerShell:

```powershell
wsl -d Ubuntu-24.04 --exec bash /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon/setup_wsl.sh
```

### ASIC flow (once)

[LibreLane](https://github.com/librelane/librelane) 3.0.17 through Nix, the way its docs recommend. It brings pinned OpenROAD, OpenSTA, Yosys, Magic, KLayout and Netgen from a binary cache (about 5 GB in `/nix`), and fetches PDKs on first use into `~/.ciel` (SKY130 is 2.2 GB). Installed with:

```bash
# as root in WSL
curl --proto '=https' --tlsv1.2 -fsSL https://artifacts.nixos.org/nix-installer | sh -s -- install --no-confirm --extra-conf "
extra-substituters = https://nix-cache.fossi-foundation.org
extra-trusted-public-keys = nix-cache.fossi-foundation.org:3+K59iFwXqKsL7BNu6Guy0v+uTlwsxYQxjspXzqLYQs=
extra-experimental-features = nix-command flakes
"
# as your user
mkdir -p ~/tools && git clone --depth 1 --branch 3.0.17 https://github.com/librelane/librelane ~/tools/librelane
```

`asic/librelane.sh <command>` runs a command inside that environment; with no arguments it opens a shell there (KLayout and Magic open windows through WSLg). `make asic` hardens `asic/e2m1_mul` to a GDS, about 3.5 minutes. The WSL VM has 3 GB of RAM plus an 8 GB swapfile (`/swapfile`); raise it with `memory=` in `%UserProfile%\.wslconfig` before the big designs.

## Run

```powershell
wsl -d Ubuntu-24.04 --exec bash -lc "cd /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon && source env.sh && make all"
```

Or inside WSL: `source env.sh`, then `make lint`, `make test`, `make formal`, `make synth`, `make fpga`. `make test SIM=icarus` uses Icarus instead of Verilator.

## Status

| Block | Simulation | Formal | SKY130 HD Area | Signoff / Notes |
|---|---|---|---|---|
| `e2m1_mul` (`rtl/mx/`) | all 4,096 inputs match golden | proven at W=8, W=16 | 3,633 µm² (72 × 83 µm die) | DRC/LVS/antenna clean, 126 MHz ECP5-85F |
| `tt_um_neon_mxdot` (`neon_mxdot/`, R=4 + BIST) | V1–V3 + `t6_bist` + V6 syn & routed GLS pass | `lane` + `core` (`prove4`, `bmc3`, `bmc4`) pass; ABC `dsec` RTL==netlist | 51,518 µm² pre-PnR / 91,829 µm² routed (4×2 TT tile `677 × 226 µm`) | **M0–M5 complete**: 0 DRC, 0 LVS, 0 antenna, 0 hold vio (all 9 corners), 102.6 MHz TT r2r / 48.9 MHz worst-case SS, 8.97 mW @ 50 MHz ([DESIGN_REPORT.md](neon_mxdot/docs/DESIGN_REPORT.md)) |
| `router_top4` (`rtl/moe/`, Top-4 of 32 FP32) | 206 directed + random 32-expert tokens bit-exact | k-induction proven (`formal/router_top4.sby`) | 13,937 µm² (1,478 cells, 50.3% seq) | Streaming 1-logit/cycle IEEE FP32 selector, 0 FP subtractors |
| `mxdot_wide_array` (`neon_mxdot/`, M7 `P=32, R=16`) | 200 cycles × 512 weights (102,400 weights) bit-exact | — | 619,659 µm² (`0.62 mm²`, 87,057 cells, 9.4% seq) | 512 MXFP4 weights/cycle (1,210 µm²/lane incl. 32→1 adder tree) |
| `emu/gpt_oss_asic_emu.py` | 50,000 adversarial FMA corners + `K=2880` bit-exact (0 bit mismatches) | — | — | Triton CUDA kernel + Colab/Kaggle 20B verification notebook |

## Phase 0 exercises (write these yourself)

1. UART transmitter and receiver, with a cocotb loopback test.
2. Synchronous FIFO, with a formal proof: no overflow or underflow, and data comes out in order.
3. Asynchronous FIFO (Gray-code pointers, two-flop synchronizers), tested with two unrelated clocks.

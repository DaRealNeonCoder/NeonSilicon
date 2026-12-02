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
| `neon_mxdot/` | Self-contained chip design with its own Makefile and flow: MXFP4 x INT8 decode GEMV engine (spec, golden model, bundled `mxfp4_ref.py` MXFP4/int8 reference, RTL, cocotb, formal, synthesis). Moved from `NeonML` on 2026-12-01 and decoupled so it runs standalone; optionally set `NEONML_TESTS` to cross-check against a `NeonML` checkout |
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

| Block | Simulation | Formal | Gates (generic) | ECP5-85F |
|---|---|---|---|---|
| `e2m1_mul` (W=8): MXFP4 weight × int8, shift-add, no multiplier | all 4,096 inputs match the golden model | proven at W=8 and W=16 | 155 | 126 MHz, 81 LUTs |

ASIC (SKY130 HD, `make asic`, registered wrapper at a 10 ns clock): `e2m1_mul` closes timing with 1.57 ns setup and 0.11 ns hold slack; DRC, LVS and antenna checks are clean. 705 instances including fill and taps, 3,633 µm² of cells in a 72 × 83 µm die.

## Phase 0 exercises (write these yourself)

1. UART transmitter and receiver, with a cocotb loopback test.
2. Synchronous FIFO, with a formal proof: no overflow or underflow, and data comes out in order.
3. Asynchronous FIFO (Gray-code pointers, two-flop synchronizers), tested with two unrelated clocks.

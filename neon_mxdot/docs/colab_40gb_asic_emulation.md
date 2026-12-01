# Emulating Full gpt-oss-20B on ASICs with a 40 GB Colab GPU

## Short Answer

**It depends on what "emulate on ASICs" means:**

1. **Bit-exact behavioral / functional ASIC emulation on the 40 GB GPU (CUDA / Slang / Python contract):** **Yes, reliably — if you keep `gpt-oss-20b` in its native 4-bit MXFP4 checkpoint (~13 GB).** It does **not** reliably fit as a "plain" dequantized BF16 model (~40 GB weights alone before KV cache and runtime buffers).
2. **Cycle-accurate RTL or gate-level ASIC simulation of the entire 20B model:** **No.** Not because 40 GB VRAM cannot hold the 13 GB weights, but because (a) no full-chip 20B RTL exists yet in this repo, and (b) simulating millions to billions of clock cycles per generated token at RTL/gate-level speeds is orders of magnitude too slow for a Colab GPU session.

---

## 1. Memory Reality on a 40 GB VRAM GPU (e.g., Colab A100 40 GB)

From `GPT_OSS_VK.tex`, `shaders/ML/docs/gpt_oss.md`, `shaders/ML/tests/gpt_oss_real_logits.py`, and `train/estimate_memory.py`:

* **Model dimensions (`gpt-oss-20b`):** 21B total parameters, ~3.6B active per token, 24 layers (12 sliding-window `W=128`, 12 full-attention), `hidden_size = 2880`, 64 query heads, 8 KV heads (`head_dim = 64`), 32 experts per layer (top-4 routed), vocab `201,088`.
* **"Plain" dequantized BF16 implementation:** Expanding the 32 MXFP4 experts per layer to BF16 brings the weights alone to **~40 GB** (as noted in `shaders/ML/tests/gpt_oss_real_logits.py` and `shaders/ML/docs/compute_jobs.md`). Once you add the KV cache (24 KiB/token + 6–12 MiB ring, or ~100 MiB at 4K context / 3.0 GiB at 128K), activation workspaces, and CUDA/runtime reserves, it leaves **zero headroom** and cannot reliably run inside 40 GB VRAM.
* **Native 4-bit MXFP4 + BF16/Q8 dense checkpoint (the actual `openai/gpt-oss-20b` format):**
  * MXFP4 experts (24 × 32): **10.15 GB** (423 MB/layer)
  * Attention + router weights: **1.28 GB** (BF16) or **0.68 GB** (Q8)
  * Output LM head: **1.16 GB** (BF16) or **0.61 GB** (Q8)
  * Embedding table: **1.16 GB** (BF16; can sit in host RAM since only one 5.6 KB row is read per token, or fit easily in 40 GB VRAM)
  * **Total inference footprint:** **~12.1–13.8 GB** at moderate context (verified running on a 16 GB T4 at `12,099 MiB` VRAM with 1,280 context in `GPT_OSS_VK.tex`).
  * **Headroom on 40 GB VRAM:** **~24–27 GB free** for long-context KV cache, activation/accumulator traces, and emulator state.

---

## 2. Two Meanings of "Emulating on ASICs"

### A. Bit-Exact Hardware-Contract Emulation on GPU — **YES (Reliable)**

If the goal is to verify that an ASIC architecture produces the exact logits and tokens of `gpt-oss-20b`, a 40 GB GPU can reliably emulate the full 20B model by running a **bit-exact behavioral model** of every hardware block in CUDA/Slang:

* Keeping weights in native MXFP4 (~13 GB) leaves >24 GB of VRAM free.
* You can implement the exact fixed-point / integer / rounding contracts of every planned ASIC unit (`SPEC.md`, `NeonSilicon/docs/plan.md`):
  * **MXFP4 × INT8 block dot product + sequential FP32 FMA** (deterministic block order `0..nb-1`, FTZ, `+0`-only zero, NaN on overflow — matching `neon_mxdot`'s `fma_step` rather than parallel GPU subgroup reduction)
  * **Online softmax with attention sinks** and sliding-window ring buffer
  * **RMSNorm** (LUT + Newton inverse square root)
  * **YaRN RoPE** (ROM sin/cos table)
  * **Clamped SwiGLU** (piecewise-linear sigmoid)
  * **Top-4 of 32 router** (sorting network)
* Because all ops still run as GPU kernels rather than bit-level gate/flip-flop simulation, full-model 20B evaluation (KL divergence, perplexity, multi-token generation) finishes well within Colab limits.

### B. Cycle-Accurate RTL / Gate-Level ASIC Emulation — **NO (Not Feasible for Full 20B)**

If the goal is to simulate actual SystemVerilog RTL or a synthesized gate-level netlist of the **entire** `gpt-oss-20b` on a 40 GB GPU:

1. **Full-chip RTL does not exist yet:** Current ASIC RTL only covers the `e2m1_mul` lane (`NeonSilicon`) and the `neon_mxdot` MXFP4×INT8 decode GEMV macro (`hw/neon_mxdot`). There is no RTL yet for attention, KV ring, RMSNorm, RoPE, SwiGLU, router, sequencer, or a DRAM/HBM controller.
2. **Weights live off-die in DRAM/HBM, not in ASIC flops/SRAM:** Even a full ASIC would store the ~13 GB MXFP4 weights in external DRAM/HBM and stream ~3.7 GB/token (BF16 dense) or ~2.6 GB/token (Q8 dense) on-chip. Putting 13 GB in GPU VRAM as an emulated DRAM works in principle, but **compute cycles** are the wall:
   * On the current Tiny Tapeout `neon_mxdot` macro (`R=4`, 8-bit serial interface, `105` bytes per 128-weight BLOCK frame), one `2880 × 2880` expert matrix (`720` row-groups × `90` blocks) requires `~6.8M` bytes/cycles. Across ~3.7 GB read per token, a byte-serial macro takes **billions of simulated cycles per token**.
   * Even for a scaled-up full-chip ASIC (e.g., `SPEC.md` M7's `P=32, R=16` = 512 MACs/cycle, or larger multi-thousand-MAC arrays), generating **1 token** still requires **hundreds of thousands to millions of clock cycles**.
   * RTL/gate simulation throughput (even in Verilator or GPU-accelerated RTL simulators) is typically ~100 Hz to a few tens of kHz for a multi-million-gate SoC (for reference, `build/sim/top_r4/results.xml` shows the tiny `tt_um_neon_mxdot` macro simulating `t5_engine_data` at `~16k` 10-ns cycles/sec on CPU Verilator). At ~10 kHz, 1M cycles = ~100 seconds **per token**, and gate-level netlist simulation is much slower still — making end-to-end 20B generation impossible within Colab session timeouts.
3. **Simulator memory overhead:** While 40 GB easily holds the 13 GB weights plus small macro RTL state, a full multi-million-gate SoC netlist with on-chip SRAM banks, activity dumps/waveforms, and GPU RTL simulator state leaves far less room and still hits the simulation-time wall first.

---

## 3. Recommended Workflow with a 40 GB Colab GPU

1. **Full 20B verification (Behavioral / Golden-Model):** Run the full 20B model in ~13 GB VRAM on the 40 GB GPU using a bit-exact GPU emulator of the hardware arithmetic contracts (no BF16 weight expansion).
2. **Real 20B vector streaming into RTL (Tiled / Layer-level):** Use the 40 GB GPU / host to extract real `gpt-oss-20b` weight blocks and activations (`K=2880`, `nb=90`, as `tb/test_top.py`'s `t5_engine_data` already does) and verify `neon_mxdot` RTL and gate-level netlists bit-exactly on slices.
3. **Full-chip RTL end-to-end text generation on a proxy model:** Follow `NeonSilicon/docs/plan.md` Phase 4 — run cycle-accurate RTL end-to-end generation on the smaller `t4` decoder (~114M params, ~35M active, ~18 MB/token at MXFP4), not on 20B directly.

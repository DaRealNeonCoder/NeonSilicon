#!/usr/bin/env python3
"""Roofline performance/power estimates for the NeonSilicon gpt-oss-20b ASIC.

Models compute, bandwidth and vector timing across:
  - Unoptimized baseline RTL (1-lane scalar, 5-cycle rmsnorm_lut, 1-stage vec_add_fp32)
  - Optimized RTL (gpt_oss_vec_simd 16-lane, 1-cyc/lane rmsnorm_scale_pipe,
    2-stage vec_add_fp32, pipelined weight_dma_burst, balanced mxdot_wide_array)
  - Process nodes: SKY130 (measured post-PnR), ASAP7 (7nm FinFET, Yosys+ABC measured),
    5nm FinFET (scaled from ASAP7)
  - Memory subsystems: SDR SDRAM, LPDDR5X, GDDR7 (256b/512b), HBM3E (1x/4x), On-chip SRAM
  - Batched multi-stream serving (B = 1, 64, 128 concurrent gpt-oss-20b streams)
  - Comparison against NVIDIA RTX 50-series GPUs (tok/s and tok/s/W)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import ceil


# ---------------------------------------------------------------------------
# 1. Exact openai/gpt-oss-20b Model Architecture
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    name: str = "openai/gpt-oss-20b"
    n_layers: int = 24
    d_model: int = 2880
    n_q_heads: int = 64
    n_kv_heads: int = 8
    head_dim: int = 64
    n_experts: int = 32
    top_k: int = 4
    d_ff: int = 2880
    vocab_size: int = 201_088
    sliding_window: int = 128
    n_sliding_layers: int = 12
    n_full_layers: int = 12

    @property
    def q_dim(self) -> int:
        return self.n_q_heads * self.head_dim  # 4096

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim  # 512

    @property
    def attn_params_per_layer(self) -> int:
        return (self.q_dim + 2 * self.kv_dim + self.q_dim) * self.d_model

    @property
    def moe_active_params_per_layer(self) -> int:
        return self.top_k * (2 * self.d_ff + self.d_ff) * self.d_model

    @property
    def moe_total_params_per_layer(self) -> int:
        return self.n_experts * (2 * self.d_ff + self.d_ff) * self.d_model

    @property
    def lm_head_params(self) -> int:
        return self.vocab_size * self.d_model

    def active_weight_bytes(self, batch_size: int = 1, all_mxfp4: bool = False) -> float:
        """Total weight bytes read from memory for one decode step of `batch_size` streams."""
        mxfp4_bpp = 17.0 / 32.0
        bf16_bpp = 2.0
        other_bpp = mxfp4_bpp if all_mxfp4 else bf16_bpp

        # Expected unique experts touched out of 32 for batch_size concurrent tokens
        exp_unique = self.n_experts * (
            1.0 - ((self.n_experts - self.top_k) / self.n_experts) ** batch_size
        )
        moe_bytes = (
            self.n_layers
            * (exp_unique / self.top_k)
            * self.moe_active_params_per_layer
            * mxfp4_bpp
        )
        attn_bytes = self.n_layers * self.attn_params_per_layer * other_bpp
        head_bytes = self.lm_head_params * other_bpp
        return moe_bytes + attn_bytes + head_bytes

    def kv_cache_read_bytes(self, seq_len: int, kv_bytes_per_elem: float = 2.0) -> float:
        """KV cache bytes read per token across all 24 layers."""
        per_tok_per_layer = 2 * self.kv_dim * kv_bytes_per_elem
        sliding_eff = min(seq_len, self.sliding_window)
        return (
            self.n_sliding_layers * sliding_eff * per_tok_per_layer
            + self.n_full_layers * seq_len * per_tok_per_layer
        )


# ---------------------------------------------------------------------------
# 2. Process Node & RTL Hardware Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProcessNode:
    name: str
    fmax_ghz: float           # Realistic post-PnR Fmax with optimized RTL
    array_area_mm2: float     # Area of 1x mxdot_wide_array (512 MACs/cycle)
    vec16_area_mm2: float     # Area of 1x gpt_oss_vec_simd (16 lanes)
    pj_per_mac: float         # Dynamic energy per MXFP4xINT8 MAC (pJ)
    ctrl_power_w: float       # Static/control/vector cluster power at fmax_ghz


NODES = {
    "sky130": ProcessNode(
        name="SKY130 (130nm, measured)",
        fmax_ghz=0.110,        # Post-vec_add pipelining (~110 MHz TT)
        array_area_mm2=0.620,
        vec16_area_mm2=6.50,
        pj_per_mac=2.5,
        ctrl_power_w=0.25,
    ),
    "asap7": ProcessNode(
        name="ASAP7 (7nm FinFET, Yosys+ABC measured)",
        fmax_ghz=1.10,         # Updated after ASAP7 benchmark
        array_area_mm2=0.00846,
        vec16_area_mm2=0.060,
        pj_per_mac=0.08,
        ctrl_power_w=0.25,
    ),
    "n5": ProcessNode(
        name="5nm FinFET (scaled from ASAP7)",
        fmax_ghz=1.50,
        array_area_mm2=0.0052,
        vec16_area_mm2=0.036,
        pj_per_mac=0.05,
        ctrl_power_w=0.20,
    ),
}


@dataclass(frozen=True)
class MemoryConfig:
    name: str
    peak_bw_gbs: float
    eff_util: float
    mem_power_w: float
    n_arrays: int             # Number of 512-MAC mxdot_wide_array tiles


SRAM = MemoryConfig("On-chip SRAM (multi-die/wafer)", 40000.0, 0.90, 250.0, 96)

MEM_CONFIGS = [
    MemoryConfig("SDR SDRAM (32b @ 166MHz, RTL)", 0.664, 0.80, 1.5, 1),
    MemoryConfig("LPDDR5X-8533 (128-bit, Edge)", 136.5, 0.85, 8.0, 1),
    MemoryConfig("GDDR7 (256-bit, 5070Ti class)", 896.0, 0.85, 35.0, 2),
    MemoryConfig("GDDR7 (512-bit, 5090 class)", 1792.0, 0.85, 65.0, 4),
    MemoryConfig("1x HBM3E stack", 1200.0, 0.88, 30.0, 3),
    MemoryConfig("4x HBM3E stacks", 4800.0, 0.88, 110.0, 12),
    SRAM,
]


# ---------------------------------------------------------------------------
# 3. RTL Timing Model
# ---------------------------------------------------------------------------
@dataclass
class SimResult:
    mem_name: str
    total_tok_s: float
    per_user_tok_s: float
    ms_per_step: float
    bottleneck: str
    gemv_ms: float
    mem_ms: float
    vec_ms: float
    logic_area_mm2: float
    total_power_w: float
    tok_per_s_per_w: float


def sram_swiglu_cycles(lanes: int) -> float:
    """Extra cycles per expert beyond gate/up already in the N5 SRAM roofline."""
    if lanes not in (16, 64):
        raise ValueError("NeonBolt SRAM supports 16 or 64 vector lanes")
    # 90 MXFP4 blocks/row, 17 B/block. A tile fits in 96 arrays of
    # 16 rows each. The accumulator banks feed the previous tile to SIMD.
    blocks = ModelConfig().d_model // 32
    bytes_per_cycle = SRAM.peak_bw_gbs * SRAM.eff_util / NODES["n5"].fmax_ghz
    projected = drained = 0
    roofline = 0.0
    for pairs in (768, 704, 704, 704):
        rows = 2 * pairs
        transfer = rows * blocks * 17 / bytes_per_cycle
        roofline += transfer
        projected += max(ceil(transfer), ceil(rows / (SRAM.n_arrays * 16)) * blocks)
        drained = max(drained, projected) + pairs // lanes
    # Include tile rounding, one synchronous read and six SwiGLU stages.
    return drained + 7 - roofline


def simulate(
    model: ModelConfig,
    node: ProcessNode,
    mem: MemoryConfig,
    seq_len: int = 512,
    batch_size: int = 1,
    all_mxfp4: bool = False,
    scalar_lanes: int = 16,
    rmsnorm_cycles_per_elem: int = 1,  # 5 for old rmsnorm_lut, 1 for rmsnorm_scale_pipe
    kv_bytes_per_elem: float = 2.0,    # 2.0 = BF16 KV, 1.0 = FP8/INT8 KV
    n_arrays_override: int | None = None,
    sram_stream: bool = False,
) -> SimResult:
    clk_hz = node.fmax_ghz * 1e9
    n_arrays = n_arrays_override if n_arrays_override is not None else mem.n_arrays
    macs_per_cycle = n_arrays * 512

    # 1. GEMV / Batched GEMM compute time
    gemv_macs_per_tok = (
        model.n_layers * (model.attn_params_per_layer + model.moe_active_params_per_layer)
        + model.lm_head_params
    )
    total_gemv_cycles = (gemv_macs_per_tok * batch_size) / macs_per_cycle
    gemv_ms = (total_gemv_cycles / clk_hz) * 1e3

    # 2. Memory transfer time (shared weights + per-stream KV cache)
    weight_bytes = model.active_weight_bytes(batch_size=batch_size, all_mxfp4=all_mxfp4)
    kv_bytes = model.kv_cache_read_bytes(seq_len, kv_bytes_per_elem=kv_bytes_per_elem) * batch_size
    eff_bw_bytes_s = mem.peak_bw_gbs * mem.eff_util * 1e9
    mem_ms = ((weight_bytes + kv_bytes) / eff_bw_bytes_s) * 1e3

    # 3. Non-GEMV RTL blocks (gpt_oss_vec_simd)
    eff_sliding = min(seq_len, model.sliding_window)
    avg_seq = (model.n_sliding_layers * eff_sliding + model.n_full_layers * seq_len) / model.n_layers
    score_lanes = scalar_lanes
    swiglu_cycles = model.d_ff / scalar_lanes
    if sram_stream:
        if (model != ModelConfig() or node != NODES["n5"] or mem != SRAM
                or n_arrays != SRAM.n_arrays or batch_size != 1 or not all_mxfp4
                or rmsnorm_cycles_per_elem != 1):
            raise ValueError("Streaming requires the single-stream N5 all-MXFP4 SRAM design")
        score_lanes = 16  # attention is outside neonbolt_sram_vec
        swiglu_cycles = sram_swiglu_cycles(scalar_lanes)
    vec_cycles_per_layer = (
        2 * (13 + (model.d_model * rmsnorm_cycles_per_elem) / scalar_lanes)  # 2x RMSNorm
        + ((model.q_dim + model.kv_dim) / 2) / scalar_lanes + 7              # RoPE YaRN
        + (model.n_q_heads * avg_seq) / score_lanes                          # Online Softmax
        + (2 * model.d_model) / scalar_lanes                                 # 2x VecAdd
        + (model.n_experts + 4)                                              # Router Top-4
        + model.top_k * swiglu_cycles                                        # Clamped SwiGLU
    )
    final_norm_cycles = 13 + (model.d_model * rmsnorm_cycles_per_elem) / scalar_lanes
    total_vec_cycles = (model.n_layers * vec_cycles_per_layer + final_norm_cycles) * batch_size
    vec_ms = (total_vec_cycles / clk_hz) * 1e3

    # vec_ms counts only work exposed after overlap with GEMV.
    total_ms = max(gemv_ms, mem_ms) + vec_ms

    if mem_ms >= gemv_ms and mem_ms >= vec_ms:
        bottleneck = "Memory BW"
    elif gemv_ms >= mem_ms and gemv_ms >= vec_ms:
        bottleneck = "GEMV Compute"
    else:
        bottleneck = f"Vec RTL ({scalar_lanes}L)"

    total_tok_s = (batch_size * 1e3) / total_ms
    per_user_tok_s = total_tok_s / batch_size
    logic_area_mm2 = (scalar_lanes / 16.0) * node.vec16_area_mm2 + n_arrays * node.array_area_mm2

    macs_per_s = (gemv_macs_per_tok * batch_size) / (total_ms * 1e-3)
    gemv_power_w = macs_per_s * (node.pj_per_mac * 1e-12)
    total_power_w = gemv_power_w + node.ctrl_power_w * (scalar_lanes / 16.0) + mem.mem_power_w

    return SimResult(
        mem_name=mem.name,
        total_tok_s=total_tok_s,
        per_user_tok_s=per_user_tok_s,
        ms_per_step=total_ms,
        bottleneck=bottleneck,
        gemv_ms=gemv_ms,
        mem_ms=mem_ms,
        vec_ms=vec_ms,
        logic_area_mm2=logic_area_mm2,
        total_power_w=total_power_w,
        tok_per_s_per_w=total_tok_s / total_power_w,
    )


def compare_neonbolt_sram(seq_len: int) -> None:
    print(f"NeonBolt N5 SRAM estimates | batch 1 | context {seq_len} | All-MXFP4 | BF16 KV")
    print("Design           tok/s      Gain    us/tok   Vec us   Logic mm^2   Power W")
    for lanes, stream in [(16, False), (16, True), (64, True)]:
        r = simulate(ModelConfig(), NODES["n5"], SRAM, seq_len, all_mxfp4=True,
                     scalar_lanes=lanes, sram_stream=stream)
        if not stream:
            baseline = r.total_tok_s
        label = f"{lanes}L " + ("stream" if stream else "baseline")
        print(f"{label:<13} {r.total_tok_s:8.1f} {r.total_tok_s / baseline - 1:+9.2%}"
              f" {r.ms_per_step * 1000:9.3f} {r.vec_ms * 1000:8.3f}"
              f" {r.logic_area_mm2:12.4f} {r.total_power_w:9.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NeonSilicon gpt-oss-20b ASIC performance simulator")
    parser.add_argument("--node", choices=list(NODES.keys()), default="n5")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--all-mxfp4", action="store_true")
    parser.add_argument("--scalar-lanes", type=int, default=16)
    parser.add_argument("--legacy-rtl", action="store_true", help="Model old 1-lane 5-cyc rmsnorm RTL")
    parser.add_argument("--kv-fp8", action="store_true", help="Use FP8/INT8 KV cache (1 byte/elem)")
    parser.add_argument("--batch-sweep", action="store_true", help="Scope B=1, 16, 64, 128 multi-stream ASIC")
    parser.add_argument("--neonbolt-sram", action="store_true",
                        help="Compare baseline and streaming N5 SRAM designs (batch 1, all-MXFP4, BF16 KV)")
    args = parser.parse_args()

    if args.neonbolt_sram:
        if (args.node != "n5" or args.batch != 1 or args.batch_sweep or args.legacy_rtl
                or args.kv_fp8 or args.scalar_lanes != 16 or args.seq_len < 1):
            parser.error("--neonbolt-sram uses a fixed comparison, set only --seq-len (positive)")
        compare_neonbolt_sram(args.seq_len)
        return

    model = ModelConfig()
    node = NODES[args.node]
    lanes = 1 if args.legacy_rtl else args.scalar_lanes
    rms_cyc = 5 if args.legacy_rtl else 1
    kv_b = 1.0 if args.kv_fp8 else 2.0

    if args.batch_sweep:
        # Scope 1 ASIC serving B=1, 16, 64, 128 concurrent gpt-oss-20b streams on 4x HBM3E
        hbm4 = MemoryConfig("4x HBM3E (4.8 TB/s, 144 GB)", 4800.0, 0.88, 110.0, 64)
        mode = "All-MXFP4" if args.all_mxfp4 else "Hybrid (MXFP4 MoE + BF16 Attn)"
        kv_str = "FP8 KV" if args.kv_fp8 else "BF16 KV"
        print(f"=== Batched Multi-Stream ASIC Scope: {model.name} on {node.name} ===")
        print(f"Memory: {hbm4.name} | 64x mxdot_wide_array (32,768 MACs/cyc, ~{64*node.array_area_mm2:.2f} mm^2) | {lanes}-lane SIMD")
        print(f"Context: {args.seq_len} tok | Precision: {mode} + {kv_str}\n")
        hdr = f"{'Batch':>5} | {'Total tok/s':>11} | {'Per-User':>10} | {'Weights':>8} | {'KV Pool':>8} | {'Power':>6} | {'tok/s/W':>7} | {'Bottleneck':<14}"
        print(hdr)
        print("-" * len(hdr))
        for b in (1, 16, 64, 128):
            r = simulate(model, node, hbm4, args.seq_len, b, args.all_mxfp4, lanes, rms_cyc, kv_b, n_arrays_override=64)
            w_gb = model.active_weight_bytes(b, args.all_mxfp4) / 1e9
            kv_gb = (model.kv_cache_read_bytes(args.seq_len, kv_b) * b) / 1e9
            print(
                f"{b:5d} | {r.total_tok_s:11.1f} | {r.per_user_tok_s:8.1f}/s | "
                f"{w_gb:6.2f}GB | {kv_gb:6.2f}GB | {r.total_power_w:5.1f}W | "
                f"{r.tok_per_s_per_w:7.1f} | {r.bottleneck:<14}"
            )
        return

    weight_gb = model.active_weight_bytes(args.batch, args.all_mxfp4) / 1e9
    kv_mb = (model.kv_cache_read_bytes(args.seq_len, kv_b) * args.batch) / 1e6
    mode = "All-MXFP4" if args.all_mxfp4 else "Hybrid (HF: MXFP4 MoE + BF16 Attn/Head)"
    rtl_tag = "LEGACY (1L, 5-cyc RMSNorm)" if args.legacy_rtl else f"OPTIMIZED ({lanes}L SIMD, 1-cyc RMSNorm)"

    print(f"=== NeonSilicon {model.name} Performance Simulation ===")
    print(f"Node: {node.name} @ {node.fmax_ghz:.2f} GHz | RTL: {rtl_tag}")
    print(f"Precision: {mode} | Batch: {args.batch} | Context: {args.seq_len} tok | Weights: {weight_gb:.2f} GB | KV: {kv_mb:.1f} MB\n")
    hdr = f"{'Memory Config':<34} | {'tok/s':>8} | {'ms/tok':>7} | {'Power':>6} | {'tok/s/W':>7} | {'Bottleneck':<14}"
    print(hdr)
    print("-" * len(hdr))
    for mem in MEM_CONFIGS:
        r = simulate(model, node, mem, args.seq_len, args.batch, args.all_mxfp4, lanes, rms_cyc, kv_b)
        print(
            f"{r.mem_name:<34} | {r.total_tok_s:8.1f} | {r.ms_per_step/args.batch:7.2f} | "
            f"{r.total_power_w:5.1f}W | {r.tok_per_s_per_w:7.2f} | {r.bottleneck:<14}"
        )


if __name__ == "__main__":
    main()

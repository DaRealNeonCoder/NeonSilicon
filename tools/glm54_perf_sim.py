#!/usr/bin/env python3
"""WP-0.2: Roofline & cycle-level performance simulator for the NeonLoop-54 GLM-5.4 ASIC pod.

Models the locked NeonLoop-54 architecture:
  - Target model: zai-org/GLM-5.4 (78 physical / 106 effective layers:
    26 Prelude [3 Dense + 23 MoE] -> 2x28 Looped Core -> 24 Coda + Layer-78 MTP)
  - Dual-Mode Hybrid MXFP4 (MoE experts) + MXFP8 (MLA/DSA/Dense/Router/MTP)
    with optional CSR 100% MXFP8 mode
  - All-SRAM Resident Pod: PP=39 stages x TP=32 dies = 1,248 identical dies (zero HBM)
  - Intra-stage fabric: 32-die Wafer/Interposer Tile (8x4 Planar 2D-Torus D2D)
  - Sequence-Parallel 1M-Context MLA + DSA KV (Round-Robin pos % 32, 46.2 MB/die)
    with Exact Global Top-2048 D2D merge + Pass-1 Index Cache (Pass 2 = 0 indexer cost)
    and optional CSR local-Top-64 fast mode
  - Hardware-Native T=1..4 MTP Speculative Verification + Autonomous Stage-38 Sampler

Usage:
  python3 tools/glm54_perf_sim.py
  python3 tools/glm54_perf_sim.py --json build/glm54-perf.json
  python3 tools/glm54_perf_sim.py --context 1048576 --locality 0.35
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glm54.model.glm54_types import MODEL_CONSTS, NUMERIC_CONSTS, POD_CONSTS  # noqa: E402


@dataclass(frozen=True)
class GLM54ModelConfig:
    hidden_size: int = MODEL_CONSTS["hidden_size"]
    vocab_size: int = MODEL_CONSTS["vocab_size"]
    num_hidden_layers: int = MODEL_CONSTS["num_hidden_layers"]
    loop_prelude_layers: int = MODEL_CONSTS["loop_prelude_layers"]
    loop_layers: int = MODEL_CONSTS["loop_layers"]
    loop_cycles: int = MODEL_CONSTS["loop_cycles"]
    loop_coda_layers: int = MODEL_CONSTS["loop_coda_layers"]
    first_k_dense_replace: int = MODEL_CONSTS["first_k_dense_replace"]
    intermediate_size: int = MODEL_CONSTS["intermediate_size"]
    moe_intermediate_size: int = MODEL_CONSTS["moe_intermediate_size"]
    n_routed_experts: int = MODEL_CONSTS["n_routed_experts"]
    num_experts_per_tok: int = MODEL_CONSTS["num_experts_per_tok"]
    n_shared_experts: int = MODEL_CONSTS["n_shared_experts"]
    num_attention_heads: int = MODEL_CONSTS["num_attention_heads"]
    q_lora_rank: int = MODEL_CONSTS["q_lora_rank"]
    kv_lora_rank: int = MODEL_CONSTS["kv_lora_rank"]
    qk_nope_head_dim: int = MODEL_CONSTS["qk_nope_head_dim"]
    qk_rope_head_dim: int = MODEL_CONSTS["qk_rope_head_dim"]
    v_head_dim: int = MODEL_CONSTS["v_head_dim"]
    index_n_heads: int = MODEL_CONSTS["index_n_heads"]
    index_head_dim: int = MODEL_CONSTS["index_head_dim"]
    index_topk: int = MODEL_CONSTS["index_topk"]
    loop_swa_window: int = MODEL_CONSTS["loop_swa_window"]
    max_context_len: int = MODEL_CONSTS["max_context_len"]

    @property
    def effective_layers(self) -> int:
        return (
            self.loop_prelude_layers
            + self.loop_layers * self.loop_cycles
            + self.loop_coda_layers
        )

    @property
    def physical_moe_layers(self) -> int:
        return self.num_hidden_layers - self.first_k_dense_replace

    @property
    def effective_moe_layers(self) -> int:
        return self.effective_layers - self.first_k_dense_replace

    @property
    def mla_attn_params_per_layer(self) -> int:
        h = self.hidden_size
        nh = self.num_attention_heads
        w_dq = h * self.q_lora_rank
        w_uq = self.q_lora_rank * nh * (self.qk_nope_head_dim + self.qk_rope_head_dim)
        w_dkv_kr = h * (self.kv_lora_rank + self.qk_rope_head_dim)
        w_uk = self.kv_lora_rank * nh * self.qk_nope_head_dim
        w_uv = self.kv_lora_rank * nh * self.v_head_dim
        w_o = (nh * self.v_head_dim) * h
        return w_dq + w_uq + w_dkv_kr + w_uk + w_uv + w_o

    @property
    def dsa_indexer_params_per_layer(self) -> int:
        w_q_idx = self.q_lora_rank * self.index_n_heads * self.index_head_dim
        w_k_idx = self.hidden_size * self.index_head_dim
        w_weights = self.hidden_size * self.index_n_heads
        return w_q_idx + w_k_idx + w_weights

    @property
    def dense_ffn_params_per_layer(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def single_expert_params(self) -> int:
        return 3 * self.hidden_size * self.moe_intermediate_size

    @property
    def router_params_per_layer(self) -> int:
        return self.hidden_size * self.n_routed_experts

    @property
    def lm_head_params(self) -> int:
        return self.vocab_size * self.hidden_size

    def expected_unique_routed_experts(self, mtp_tokens: int, locality: float = 0.35) -> float:
        """Expected unique routed experts activated across `mtp_tokens` sequential tokens.

        `locality` in [0, 1) captures consecutive-token expert reuse in a single
        reasoning/coding chain (0.0 = i.i.d. uniform upper bound; 0.35 = realistic default).
        """
        if mtp_tokens <= 1:
            return float(self.num_experts_per_tok)
        t_eff = 1.0 + (mtp_tokens - 1.0) * (1.0 - locality)
        p_miss = (self.n_routed_experts - self.num_experts_per_tok) / self.n_routed_experts
        return self.n_routed_experts * (1.0 - (p_miss ** t_eff))

    def total_weight_bytes(self, hybrid_mxfp4: bool = True) -> float:
        mxfp4_bpp = NUMERIC_CONSTS["mxfp4_block_bytes"] / NUMERIC_CONSTS["mx_block_size"]
        mxfp8_bpp = NUMERIC_CONSTS["mxfp8_block_bytes"] / NUMERIC_CONSTS["mx_block_size"]
        moe_bpp = mxfp4_bpp if hybrid_mxfp4 else mxfp8_bpp

        moe_total_params = (
            self.physical_moe_layers
            * (self.n_routed_experts + self.n_shared_experts)
            * self.single_expert_params
        )
        attn_total_params = self.num_hidden_layers * (
            self.mla_attn_params_per_layer + self.dsa_indexer_params_per_layer
        )
        dense_total_params = self.first_k_dense_replace * self.dense_ffn_params_per_layer
        router_total_params = self.physical_moe_layers * self.router_params_per_layer
        embed_and_head_params = 2 * self.lm_head_params
        return (
            moe_total_params * moe_bpp
            + (attn_total_params + dense_total_params + router_total_params + embed_and_head_params)
            * mxfp8_bpp
        )


@dataclass(frozen=True)
class NeonLoopPodConfig:
    pp_stages: int = POD_CONSTS["pp_stages"]
    tp_dies: int = POD_CONSTS["tp_dies"]
    torus_x: int = POD_CONSTS["torus_x"]
    torus_y: int = POD_CONSTS["torus_y"]
    layers_per_stage: int = POD_CONSTS["layers_per_stage"]
    clock_ghz: float = POD_CONSTS["target_clock_mhz"] / 1000.0
    sram_banks_per_die: int = POD_CONSTS["sram_banks_per_die"]
    sram_bank_width_bits: int = POD_CONSTS["sram_bank_width_bits"]
    sram_eff: float = 0.88
    sram_total_mb_per_die: float = float(POD_CONSTS["sram_total_mb_per_die"])
    tiles_per_die: int = POD_CONSTS["tiles_per_die"]
    tile_rows: int = POD_CONSTS["tile_rows"]
    vec_simd_lanes: int = POD_CONSTS["vec_simd_lanes"]
    d2d_edge_bw_gb_s: float = 512.0      # Per cardinal edge (UCIe-A / wafer-stitch)
    d2d_hop_ns: float = 14.0             # Short-reach D2D pipeline/PHY hop latency
    intertile_bw_gb_s: float = 200.0     # Per-die optical/copper inter-stage lane
    intertile_hop_ns: float = 110.0      # Stage-to-stage optical/copper hop
    ar_gemv_overlap_frac: float = 0.25   # Fraction of All-Reduce hidden under GEMV tail
    host_pcie_roundtrip_us: float = 10.0 # Only charged if autonomous_sampler=False

    @property
    def total_dies(self) -> int:
        return self.pp_stages * self.tp_dies

    @property
    def sram_peak_tb_s_per_die(self) -> float:
        bytes_per_cycle = self.sram_banks_per_die * (self.sram_bank_width_bits / 8.0)
        return bytes_per_cycle * self.clock_ghz / 1e3

    @property
    def sram_eff_tb_s_per_die(self) -> float:
        return self.sram_peak_tb_s_per_die * self.sram_eff


@dataclass(frozen=True)
class SimResult:
    label: str
    mtp_tokens: int
    expected_accepted: float
    context_len: int
    hybrid_mxfp4: bool
    local_top64_fast: bool
    autonomous_sampler: bool
    locality: float
    total_weights_gb: float
    std_stage_sram_mb: float
    active_weights_gb_per_step: float
    unique_routed_experts: float
    sram_weight_us: float
    d2d_allreduce_us: float
    dsa_indexer_merge_us: float
    mla_kv_attn_us: float
    intertile_hop_us: float
    vector_exposed_us: float
    sampler_mtp_us: float
    step_latency_us: float
    step_cycles: int
    effective_us_per_tok: float
    tok_per_sec: float


def default_expected_accepted(mtp_tokens: int) -> float:
    """Empirical GLM-5/DeepSeek-style MTP acceptance expectation for T=1..8."""
    table = {1: 1.0, 2: 1.85, 3: 2.50, 4: 3.00, 5: 3.40, 6: 3.72, 7: 3.98, 8: 4.20}
    return table.get(mtp_tokens, 1.0 + 0.65 * (mtp_tokens - 1))


def simulate(
    label: str,
    model: GLM54ModelConfig,
    pod: NeonLoopPodConfig,
    *,
    mtp_tokens: int = 4,
    context_len: int = 1_048_576,
    hybrid_mxfp4: bool = True,
    local_top64_fast: bool = False,
    autonomous_sampler: bool = True,
    locality: float = 0.35,
    expected_accepted: float | None = None,
) -> SimResult:
    mxfp4_bpp = NUMERIC_CONSTS["mxfp4_block_bytes"] / NUMERIC_CONSTS["mx_block_size"]
    mxfp8_bpp = NUMERIC_CONSTS["mxfp8_block_bytes"] / NUMERIC_CONSTS["mx_block_size"]
    moe_bpp = mxfp4_bpp if hybrid_mxfp4 else mxfp8_bpp

    # 1. Per-die SRAM capacity verification on a standard 2-MoE-layer stage
    std_stage_moe_bytes = (
        pod.layers_per_stage
        * (model.n_routed_experts + model.n_shared_experts)
        * model.single_expert_params
        / pod.tp_dies
        * moe_bpp
    )
    std_stage_attn_bytes = (
        pod.layers_per_stage
        * (model.mla_attn_params_per_layer + model.dsa_indexer_params_per_layer + model.router_params_per_layer)
        / pod.tp_dies
        * mxfp8_bpp
    )
    kv_bytes_per_tok_per_layer = (
        NUMERIC_CONSTS["mla_kv_elems_per_tok"] + NUMERIC_CONSTS["dsa_kidx_elems_per_tok"]
    )
    std_stage_kv_bytes = (
        pod.layers_per_stage
        * (model.max_context_len / pod.tp_dies)
        * kv_bytes_per_tok_per_layer
    )
    std_stage_aux_mb = 2.0 + 13.8  # Pass-1 DSA index cache + Pass-2 SWA + activation scratchpad
    std_stage_sram_mb = (
        (std_stage_moe_bytes + std_stage_attn_bytes + std_stage_kv_bytes) / 1e6
        + std_stage_aux_mb
    )

    # 2. Active weight bytes read across 106 effective layers (one verification step of T tokens)
    uniq_routed = model.expected_unique_routed_experts(mtp_tokens, locality=locality)
    active_moe_bytes = (
        model.effective_moe_layers
        * (uniq_routed + model.n_shared_experts)
        * model.single_expert_params
        * moe_bpp
    )
    active_attn_bytes = (
        model.effective_layers * model.mla_attn_params_per_layer
        + model.num_hidden_layers * model.dsa_indexer_params_per_layer  # Pass 2 skips indexer!
        + model.effective_moe_layers * model.router_params_per_layer
    ) * mxfp8_bpp
    active_dense_bytes = model.first_k_dense_replace * model.dense_ffn_params_per_layer * mxfp8_bpp
    active_head_bytes = model.lm_head_params * mxfp8_bpp
    active_total_bytes = active_moe_bytes + active_attn_bytes + active_dense_bytes + active_head_bytes

    # Each stage reads its TP=32 shard at sram_eff_tb_s_per_die; aggregate stage BW = tp_dies * eff_bw
    stage_agg_sram_bytes_per_us = pod.tp_dies * pod.sram_eff_tb_s_per_die * 1e6
    sram_weight_us = active_total_bytes / stage_agg_sram_bytes_per_us

    # Check compute roofline on Dual-Mode MX tiles (64 tiles x 16 rows x 32 elems/block)
    # MXFP4 runs at 2x block rate; MXFP8 runs at 1x block rate; T<=4 fits natively in 2D tile lanes.
    macs_per_cycle_fp8 = pod.tiles_per_die * pod.tile_rows * 32  # 32,768 MXFP8 MACs/cycle/die
    macs_per_cycle_fp4 = macs_per_cycle_fp8 * 2                  # 65,536 MXFP4 MACs/cycle/die
    t_waves = (mtp_tokens + 3) // 4
    fp4_ops_per_die = (
        model.effective_moe_layers
        * (model.num_experts_per_tok + model.n_shared_experts)
        * model.single_expert_params
        / pod.tp_dies
        * t_waves
        if hybrid_mxfp4
        else 0.0
    )
    fp8_ops_per_die = (
        (
            model.effective_layers * model.mla_attn_params_per_layer
            + model.first_k_dense_replace * model.dense_ffn_params_per_layer
            + model.lm_head_params
            + (0.0 if hybrid_mxfp4 else model.effective_moe_layers * 9 * model.single_expert_params)
        )
        / pod.tp_dies
        * t_waves
    )
    compute_us = (
        fp4_ops_per_die / (macs_per_cycle_fp4 * pod.clock_ghz * 1e3)
        + fp8_ops_per_die / (macs_per_cycle_fp8 * pod.clock_ghz * 1e3)
    )
    sram_weight_us = max(sram_weight_us, compute_us)

    # 3. Intra-stage 8x4 Planar 2D-Torus D2D All-Reduces (212 ARs per step)
    # 2D bidirectional torus recursive-halving / pipelined ring:
    #   Row (8 dies): 4 hops max; Col (4 dies): 2 hops max -> 6 hops total for RS+AG.
    #   Payload per AR = T * hidden_size * 2 bytes (BF16) = 12 KB * T; chunk per edge = payload / 8.
    ar_count = 2 * model.effective_layers
    ar_hops = (pod.torus_x // 2) + (pod.torus_y // 2)  # 4 + 2 = 6 hops
    ar_payload_bytes = mtp_tokens * model.hidden_size * 2.0
    ar_wire_ns = (ar_payload_bytes / 4.0) / pod.d2d_edge_bw_gb_s  # bytes / (GB/s) = ns
    ar_single_ns = ar_hops * pod.d2d_hop_ns + ar_wire_ns + 22.0  # +22 ns FP32 tree + framing
    d2d_allreduce_us = ar_count * (ar_single_ns * (1.0 - pod.ar_gemv_overlap_frac)) / 1e3

    # 4. Pass-1 DSA Lightning Indexer scan + Global Top-2048 D2D merge (Pass 2 = 0 us!)
    # SP=32 round-robin: each die scans context_len / 32 local 128-byte k_idx vectors.
    local_ctx = context_len / pod.tp_dies
    kidx_scan_bytes_per_layer_per_die = local_ctx * NUMERIC_CONSTS["dsa_kidx_elems_per_tok"]
    idx_scan_us_per_layer = kidx_scan_bytes_per_layer_per_die / (pod.sram_eff_tb_s_per_die * 1e6)
    topk_merge_us_per_layer = 0.0 if local_top64_fast else (0.14 + 0.015 * (mtp_tokens - 1))
    # Only physical 78 layers execute Pass-1 indexer; the 28 Pass-2 layers reuse Pass-1 cache!
    dsa_indexer_merge_us = model.num_hidden_layers * (idx_scan_us_per_layer + topk_merge_us_per_layer)

    # 5. Matrix-Absorbed MLA KV Gather + FlashDecoding SP=32 LSE Merge
    # Pass 1 gathers Top-2048 / 32 = 64 latent vectors (576 B each); Pass 2 adds 4 SWA vectors.
    pass1_kv_bytes = (model.index_topk / pod.tp_dies) * NUMERIC_CONSTS["mla_kv_elems_per_tok"]
    pass2_kv_bytes = (
        (model.index_topk + model.loop_swa_window) / pod.tp_dies
    ) * NUMERIC_CONSTS["mla_kv_elems_per_tok"]
    kv_read_us = (
        model.num_hidden_layers * pass1_kv_bytes + model.loop_layers * pass2_kv_bytes
    ) / (pod.sram_eff_tb_s_per_die * 1e6)
    lse_merge_us = model.effective_layers * (0.075 + 0.010 * (mtp_tokens - 1))
    mla_kv_attn_us = kv_read_us + lse_merge_us

    # 6. Inter-tile pipeline hops (13 Prelude + 14 Loop1 + 14 Loop2 + 12 Coda = 53 stage hops)
    intertile_hops = pod.pp_stages + POD_CONSTS["loop_stages"]  # 39 + 14 = 53
    intertile_shard_bytes = mtp_tokens * (model.hidden_size / pod.tp_dies) * 2.0  # 384 B * T/die
    intertile_wire_ns = intertile_shard_bytes / pod.intertile_bw_gb_s  # bytes / (GB/s) = ns
    intertile_hop_us = intertile_hops * (pod.intertile_hop_ns + intertile_wire_ns) / 1e3

    # 7. Exposed 64-lane streaming vector SIMD (RMSNorm, partial RoPE, Loop Gate, SwiGLU tail)
    # Streaming overlap hides SwiGLU/act-quant behind GEMV, leaving ~0.12-0.16 us/layer exposed.
    vec_cycles_per_layer = (
        2 * (model.hidden_size / pod.tp_dies / pod.vec_simd_lanes) * mtp_tokens * 6.0  # 2x RMSNorm + residual
        + 18.0  # pipeline fill/drain + loop gate / RoPE tail
    )
    vector_exposed_us = model.effective_layers * vec_cycles_per_layer / (pod.clock_ghz * 1e3)

    # 8. Stage-38 autonomous Hardware Sampler + local 3-step Layer-78 MTP draft (or Host PCIe)
    draft_steps = max(0, mtp_tokens - 1)
    mtp_draft_us = draft_steps * 0.95  # ~0.95 us per single-layer local MTP step on Stage 38
    sampler_us = 0.45 if autonomous_sampler else pod.host_pcie_roundtrip_us
    sampler_mtp_us = mtp_draft_us + sampler_us

    step_latency_us = (
        sram_weight_us
        + d2d_allreduce_us
        + dsa_indexer_merge_us
        + mla_kv_attn_us
        + intertile_hop_us
        + vector_exposed_us
        + sampler_mtp_us
    )
    exp_acc = default_expected_accepted(mtp_tokens) if expected_accepted is None else expected_accepted
    eff_us_per_tok = step_latency_us / exp_acc
    tok_per_sec = 1e6 / eff_us_per_tok

    return SimResult(
        label=label,
        mtp_tokens=mtp_tokens,
        expected_accepted=exp_acc,
        context_len=context_len,
        hybrid_mxfp4=hybrid_mxfp4,
        local_top64_fast=local_top64_fast,
        autonomous_sampler=autonomous_sampler,
        locality=locality,
        total_weights_gb=model.total_weight_bytes(hybrid_mxfp4=hybrid_mxfp4) / 1e9,
        std_stage_sram_mb=std_stage_sram_mb,
        active_weights_gb_per_step=active_total_bytes / 1e9,
        unique_routed_experts=uniq_routed,
        sram_weight_us=sram_weight_us,
        d2d_allreduce_us=d2d_allreduce_us,
        dsa_indexer_merge_us=dsa_indexer_merge_us,
        mla_kv_attn_us=mla_kv_attn_us,
        intertile_hop_us=intertile_hop_us,
        vector_exposed_us=vector_exposed_us,
        sampler_mtp_us=sampler_mtp_us,
        step_latency_us=step_latency_us,
        step_cycles=int(round(step_latency_us * pod.clock_ghz * 1e3)),
        effective_us_per_tok=eff_us_per_tok,
        tok_per_sec=tok_per_sec,
    )


def default_scenarios(
    model: GLM54ModelConfig,
    pod: NeonLoopPodConfig,
    context_len: int,
    locality: float,
) -> list[SimResult]:
    return [
        simulate(
            "LOCKED: Hybrid MXFP4-FP8, T=4 MTP (1M ctx)",
            model,
            pod,
            mtp_tokens=4,
            context_len=context_len,
            hybrid_mxfp4=True,
            locality=locality,
        ),
        simulate(
            "LOCKED + CSR Local-Top-64 Fast Mode (T=4)",
            model,
            pod,
            mtp_tokens=4,
            context_len=context_len,
            hybrid_mxfp4=True,
            local_top64_fast=True,
            locality=locality,
        ),
        simulate(
            "LOCKED @ 32K Context (T=4 MTP)",
            model,
            pod,
            mtp_tokens=4,
            context_len=32_768,
            hybrid_mxfp4=True,
            locality=locality,
        ),
        simulate(
            "LOCKED Worst-Case i.i.d. Experts (T=4, loc=0)",
            model,
            pod,
            mtp_tokens=4,
            context_len=context_len,
            hybrid_mxfp4=True,
            locality=0.0,
        ),
        simulate(
            "Hybrid MXFP4-FP8, Raw Decode T=1 (No MTP)",
            model,
            pod,
            mtp_tokens=1,
            context_len=context_len,
            hybrid_mxfp4=True,
            locality=locality,
        ),
        simulate(
            "Hybrid MXFP4-FP8, Aggressive T=8 MTP",
            model,
            pod,
            mtp_tokens=8,
            context_len=context_len,
            hybrid_mxfp4=True,
            locality=locality,
        ),
        simulate(
            "CSR Pure 100% MXFP8 Mode (T=4 MTP)",
            model,
            pod,
            mtp_tokens=4,
            context_len=context_len,
            hybrid_mxfp4=False,
            locality=locality,
        ),
        simulate(
            "Host-Driven PCIe Sampler Ablation (T=4 MTP)",
            model,
            pod,
            mtp_tokens=4,
            context_len=context_len,
            hybrid_mxfp4=True,
            autonomous_sampler=False,
            locality=locality,
        ),
    ]


def print_table(results: list[SimResult], pod: NeonLoopPodConfig) -> None:
    print(
        f"NeonLoop-54 Roofline Simulator — PP={pod.pp_stages} x TP={pod.tp_dies} "
        f"({pod.total_dies} dies, {pod.clock_ghz:.2f} GHz, "
        f"{pod.sram_eff_tb_s_per_die:.1f} TB/s eff SRAM/die, {pod.d2d_hop_ns:.0f} ns D2D hop)"
    )
    print("-" * 126)
    print(
        f"{'Configuration':<46} {'T':>2} {'UniqE':>5} {'SRAM':>6} {'D2D':>6} "
        f"{'DSA':>6} {'MLA':>5} {'Tile':>5} {'Vec':>5} {'MTP':>5} {'Step us':>8} {'tok/s':>9}"
    )
    print("-" * 126)
    for r in results:
        print(
            f"{r.label:<46} {r.mtp_tokens:>2} {r.unique_routed_experts:>5.1f} "
            f"{r.sram_weight_us:>6.1f} {r.d2d_allreduce_us:>6.1f} "
            f"{r.dsa_indexer_merge_us:>6.1f} {r.mla_kv_attn_us:>5.1f} "
            f"{r.intertile_hop_us:>5.1f} {r.vector_exposed_us:>5.1f} "
            f"{r.sampler_mtp_us:>5.1f} {r.step_latency_us:>8.1f} {r.tok_per_sec:>9,.0f}"
        )
    print("-" * 126)
    locked = results[0]
    print(
        f"Standard 2-MoE-Layer Stage SRAM Budget (Hybrid MXFP4-FP8 @ 1M ctx): "
        f"{locked.std_stage_sram_mb:.1f} MB / {pod.sram_total_mb_per_die:.0f} MB per die "
        f"(Total Model Weights: {locked.total_weights_gb:.1f} GB)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeonLoop-54 GLM-5.4 pod roofline simulator.")
    parser.add_argument("--context", type=int, default=1_048_576, help="Active context length")
    parser.add_argument("--locality", type=float, default=0.35, help="Sequential MoE expert locality [0, 1)")
    parser.add_argument("--clock-ghz", type=float, default=POD_CONSTS["target_clock_mhz"] / 1000.0)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    model = GLM54ModelConfig()
    pod = NeonLoopPodConfig(clock_ghz=args.clock_ghz)
    results = default_scenarios(model, pod, context_len=args.context, locality=args.locality)
    print_table(results, pod)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pod": asdict(pod),
            "scenarios": [asdict(r) for r in results],
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

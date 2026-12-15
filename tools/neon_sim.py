#!/usr/bin/env python3
"""Cycle-level architectural simulator (neonSim) for NeonBolt / NeonGrid.

Models a discrete-event token decode step for a gpt-oss-style MoE transformer
across concurrent streams/agents, quantifying scaling losses from:
  1. MoE expert routing & load imbalance (straggler tiles under Zipf skew)
  2. Shared-weight fetch & grid_multicast atomic join stalls
  3. Single-ported synchronous KV cache bank contention (lookup_stall)
  4. Memory subsystem queues (HBM vs all-SRAM bandwidth and startup latency)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any


MXFP4_BYTES_PER_ELEM = 17.0 / 32.0
KV_BYTES_PER_ELEM = 1.0  # INT8 KV cache per NeonGrid boundary
MACS_PER_TILE_CYCLE = 512  # mxdot_wide_array: 16 rows x 32 MXFP4 MACs/cycle
KV_PAGE_TOKENS = 16


@dataclass(frozen=True)
class SimConfig:
    """Architectural and workload configuration for a decode step."""

    streams: int = 64
    context_len: int = 2048
    clock_ghz: float = 1.5
    memory_type: str = "sram"
    layers: int = 24
    hidden: int = 2880
    experts: int = 32
    top_k: int = 4
    kv_heads: int = 8
    q_heads: int = 64
    head_dim: int = 64
    d_ff: int = 2880
    vocab_size: int = 201_088
    sliding_window: int = 128
    tiles: int = 128
    simd_width: int = 16
    hbm_bw_gb_s: float = 4224.0
    sram_bw_tb_s: float = 40.0
    kv_banks: int = 16
    multicast_groups: int = 4
    expert_skew: float = 0.0
    seed: int = 42

    def validate(self) -> None:
        if self.memory_type not in ("sram", "hbm"):
            raise ValueError(f"memory_type must be 'sram' or 'hbm', got {self.memory_type!r}")
        int_positive = (
            ("streams", self.streams),
            ("context_len", self.context_len),
            ("layers", self.layers),
            ("hidden", self.hidden),
            ("experts", self.experts),
            ("top_k", self.top_k),
            ("kv_heads", self.kv_heads),
            ("q_heads", self.q_heads),
            ("head_dim", self.head_dim),
            ("d_ff", self.d_ff),
            ("vocab_size", self.vocab_size),
            ("sliding_window", self.sliding_window),
            ("tiles", self.tiles),
            ("simd_width", self.simd_width),
            ("kv_banks", self.kv_banks),
            ("multicast_groups", self.multicast_groups),
        )
        for name, val in int_positive:
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.top_k > self.experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed experts ({self.experts})")
        for name, val in (
            ("clock_ghz", self.clock_ghz),
            ("hbm_bw_gb_s", self.hbm_bw_gb_s),
            ("sram_bw_tb_s", self.sram_bw_tb_s),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")
        if not math.isfinite(self.expert_skew) or self.expert_skew < 0.0:
            raise ValueError(f"expert_skew must be finite and >= 0, got {self.expert_skew!r}")


@dataclass(frozen=True)
class SimResult:
    """Cycle-level simulation report following WORKFLOW_ROADMAP reporting rules."""

    model_kind: str
    context_len: int
    streams: int
    clock_ghz: float
    memory_type: str
    single_stream_tok_s: float
    aggregate_tok_s: float
    total_cycles: int
    compute_util_pct: float
    compute_cycles: int
    weight_stall_cycles: int
    multicast_stall_cycles: int
    kv_stall_cycles: int
    expert_imbalance_cycles: int
    area: str
    cost: str
    power: str
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mxfp4_bytes(params: int) -> int:
    return math.ceil(params * MXFP4_BYTES_PER_ELEM)


def _partition_sizes(total: int, groups: int) -> list[int]:
    g = min(total, groups)
    base, rem = divmod(total, g)
    return [base + (1 if i < rem else 0) for i in range(g)]


class NeonSim:
    """Discrete-event / cycle-level decode simulator for NeonBolt and NeonGrid."""

    def __init__(self, config: SimConfig | None = None) -> None:
        self.cfg = config or SimConfig()
        self.cfg.validate()
        # Independent RNG substreams ensure memory/multicast/KV config changes
        # do not shift MoE routing or KV bank access sequences for a fixed seed.
        self.mc_rng = random.Random(f"{self.cfg.seed}:multicast")
        self.kv_rng = random.Random(f"{self.cfg.seed}:kv")
        self.moe_rng = random.Random(f"{self.cfg.seed}:moe")

        if self.cfg.memory_type == "sram":
            self.bw_bytes_per_cycle = (self.cfg.sram_bw_tb_s * 1000.0) / self.cfg.clock_ghz
            self.mem_startup_cycles = 2
            self.noc_skew_span = 3
        else:
            self.bw_bytes_per_cycle = self.cfg.hbm_bw_gb_s / self.cfg.clock_ghz
            self.mem_startup_cycles = math.ceil(100.0 * self.cfg.clock_ghz)
            self.noc_skew_span = 12

        self.macs_per_cycle = self.cfg.tiles * MACS_PER_TILE_CYCLE
        self.vec_lanes = self.cfg.simd_width * max(1, self.cfg.tiles // 16)
        self.group_sizes = _partition_sizes(self.cfg.tiles, self.cfg.multicast_groups)
        self.zipf_weights = [
            max(1e-12, (e + 1) ** (-self.cfg.expert_skew))
            for e in range(self.cfg.experts)
        ]

        self.compute_cycles = 0
        self.weight_stall_cycles = 0
        self.multicast_stall_cycles = 0
        self.kv_stall_cycles = 0
        self.expert_imbalance_cycles = 0

    def _multicast_fetch(self, weight_bytes: int, overlap_compute_cycles: int) -> None:
        """Model grid_multicast atomic join across groups and memory queue fetch."""
        join_stalls = []
        for size in self.group_sizes:
            if size <= 1:
                join_stalls.append(0)
                continue
            arrivals = [self.mc_rng.randint(0, self.noc_skew_span) for _ in range(size)]
            join_stalls.append(max(arrivals) - min(arrivals))
        self.multicast_stall_cycles += max(join_stalls)

        dma_cycles = self.mem_startup_cycles + math.ceil(weight_bytes / self.bw_bytes_per_cycle)
        self.weight_stall_cycles += max(0, dma_cycles - overlap_compute_cycles)

    def _simulate_kv_banks(self, layer: int, eff_ctx: int) -> tuple[int, int]:
        """Discrete-event single-ported KV bank contention matching grid_kv_sram."""
        streams = self.cfg.streams
        kv_banks = self.cfg.kv_banks
        n_pages = math.ceil(eff_ctx / KV_PAGE_TOKENS)

        # Deterministic per-stream base bank hash avoids prime/mod alignment artifacts
        # while strictly reflecting birthday-paradox collisions as kv_banks shrinks.
        stream_keys = [self.kv_rng.getrandbits(32) for _ in range(streams)]
        stream_time = [0] * streams
        stream_stall = [0] * streams
        bank_free = [0] * kv_banks

        for page in range(n_pages):
            tokens = min(KV_PAGE_TOKENS, eff_ctx - page * KV_PAGE_TOKENS)
            page_salt = (layer * 0x9E3779B1 + page * 0x85EBCA77) & 0xFFFFFFFF
            order = sorted(range(streams), key=lambda s: (stream_time[s], (s + page) % streams))
            for s in order:
                bank = ((stream_keys[s] ^ page_salt) + page) % kv_banks
                req_t = stream_time[s]
                free_t = bank_free[bank]
                if free_t > req_t:
                    stall = free_t - req_t
                    stream_stall[s] += stall
                    start_t = free_t
                else:
                    start_t = req_t
                end_t = start_t + tokens
                bank_free[bank] = end_t
                stream_time[s] = end_t

        kv_stall = max(stream_stall)
        kv_row_bytes = 2 * self.cfg.kv_heads * self.cfg.head_dim * KV_BYTES_PER_ELEM
        total_kv_bytes = int(streams * (eff_ctx + 1) * kv_row_bytes)
        return kv_stall, total_kv_bytes

    def _sample_experts(self) -> list[int]:
        """Efraimidis-Spirakis weighted sampling without replacement for top-k experts."""
        counts = [0] * self.cfg.experts
        for _ in range(self.cfg.streams):
            keys = [
                (math.log(max(1e-12, self.moe_rng.random())) / w, e)
                for e, w in enumerate(self.zipf_weights)
            ]
            keys.sort(reverse=True)
            for _, expert in keys[: self.cfg.top_k]:
                counts[expert] += 1
        return counts

    def _simulate_moe_layer(self, prev_compute: int) -> int:
        """Simulate expert weight multicast, compute, and tile straggler imbalance."""
        counts = self._sample_experts()
        expert_params = 3 * self.cfg.hidden * self.cfg.d_ff
        expert_bytes = _mxfp4_bytes(expert_params)

        # Active experts are multicast once per expert; DMA overlaps prior compute.
        overlap = prev_compute
        tile_macs = [0] * self.cfg.tiles
        per_expert_tiles = self.cfg.tiles // self.cfg.experts if self.cfg.tiles >= self.cfg.experts else 0

        for e, count in enumerate(counts):
            if count == 0:
                continue
            self._multicast_fetch(expert_bytes, overlap)
            # Double-buffered overlap uses this expert's balanced compute for the next expert.
            overlap = math.ceil((count * expert_params) / self.macs_per_cycle)
            if per_expert_tiles > 0:
                base_tile = (e * per_expert_tiles) % self.cfg.tiles
                rem = self.cfg.tiles - self.cfg.experts * per_expert_tiles
                n_tiles = per_expert_tiles + (1 if e < rem else 0)
                work = count * expert_params
                per_tile, extra = divmod(work, n_tiles)
                for offset in range(n_tiles):
                    t = (base_tile + offset) % self.cfg.tiles
                    tile_macs[t] += per_tile + (1 if offset < extra else 0)
            else:
                tile_macs[e % self.cfg.tiles] += count * expert_params

        tile_cycles = [math.ceil(m / MACS_PER_TILE_CYCLE) for m in tile_macs]
        mean_tile = sum(tile_cycles) // self.cfg.tiles
        max_tile = max(tile_cycles)
        imbalance = max_tile - mean_tile

        self.compute_cycles += mean_tile
        self.expert_imbalance_cycles += imbalance

        swiglu_cycles = self.cfg.streams * self.cfg.top_k * (math.ceil(self.cfg.d_ff / self.vec_lanes) + 6)
        res_cycles = self.cfg.streams * math.ceil(self.cfg.hidden / self.vec_lanes)
        post_vec = swiglu_cycles + res_cycles
        self.compute_cycles += post_vec
        return max_tile + post_vec

    def run(self) -> SimResult:
        """Execute one full multi-stream decode step and return exact cycle breakdown."""
        c = self.cfg
        q_dim = c.q_heads * c.head_dim
        kv_dim = c.kv_heads * c.head_dim
        norm_cycles = c.streams * (13 + math.ceil(c.hidden / self.vec_lanes))
        prev_compute = norm_cycles

        for layer in range(c.layers):
            # 1. Pre-attention RMSNorm + QKV multicast & projection + RoPE
            self.compute_cycles += norm_cycles
            qkv_params = (q_dim + 2 * kv_dim) * c.hidden
            self._multicast_fetch(_mxfp4_bytes(qkv_params), prev_compute)
            qkv_compute = math.ceil((c.streams * qkv_params) / self.macs_per_cycle) + 7
            rope_compute = c.streams * (math.ceil(((q_dim + kv_dim) // 2) / self.vec_lanes) + 7)
            self.compute_cycles += qkv_compute + rope_compute

            # 2. KV bank contention + attention compute
            eff_ctx = min(c.context_len, c.sliding_window) if (layer % 2 == 0) else c.context_len
            kv_stall, kv_bytes = self._simulate_kv_banks(layer, eff_ctx)
            self.kv_stall_cycles += kv_stall

            attn_macs = c.streams * 2 * c.q_heads * c.head_dim * eff_ctx
            attn_gemv = math.ceil(attn_macs / self.macs_per_cycle)
            softmax_vec = c.streams * math.ceil((c.q_heads * eff_ctx) / self.vec_lanes)
            attn_compute = attn_gemv + softmax_vec
            self.compute_cycles += attn_compute

            if c.memory_type == "hbm":
                kv_mem_cycles = self.mem_startup_cycles + math.ceil(kv_bytes / self.bw_bytes_per_cycle)
                self.weight_stall_cycles += max(0, kv_mem_cycles - (attn_compute + kv_stall))

            # 3. O-projection multicast & compute + post-attn norm + router
            o_params = q_dim * c.hidden
            self._multicast_fetch(_mxfp4_bytes(o_params), attn_compute)
            o_compute = math.ceil((c.streams * o_params) / self.macs_per_cycle) + 7
            res_norm_router = (
                c.streams * math.ceil(c.hidden / self.vec_lanes)
                + norm_cycles
                + c.streams * (c.experts + 4)
            )
            self.compute_cycles += o_compute + res_norm_router

            # 4. MoE expert routing, multicast, compute, and imbalance
            prev_compute = self._simulate_moe_layer(o_compute + res_norm_router)

        # Final RMSNorm + LM Head
        self.compute_cycles += norm_cycles
        lm_params = c.vocab_size * c.hidden
        self._multicast_fetch(_mxfp4_bytes(lm_params), prev_compute + norm_cycles)
        lm_compute = math.ceil((c.streams * lm_params) / self.macs_per_cycle) + 7
        self.compute_cycles += lm_compute

        total_cycles = (
            self.compute_cycles
            + self.weight_stall_cycles
            + self.multicast_stall_cycles
            + self.kv_stall_cycles
            + self.expert_imbalance_cycles
        )
        single_stream_tok_s = (c.clock_ghz * 1e9) / total_cycles
        aggregate_tok_s = c.streams * single_stream_tok_s
        compute_util_pct = 100.0 * self.compute_cycles / total_cycles

        return SimResult(
            model_kind="cycle_level_sim",
            context_len=c.context_len,
            streams=c.streams,
            clock_ghz=c.clock_ghz,
            memory_type=c.memory_type,
            single_stream_tok_s=single_stream_tok_s,
            aggregate_tok_s=aggregate_tok_s,
            total_cycles=total_cycles,
            compute_util_pct=compute_util_pct,
            compute_cycles=self.compute_cycles,
            weight_stall_cycles=self.weight_stall_cycles,
            multicast_stall_cycles=self.multicast_stall_cycles,
            kv_stall_cycles=self.kv_stall_cycles,
            expert_imbalance_cycles=self.expert_imbalance_cycles,
            area="unknown",
            cost="unknown",
            power="unknown",
            config=asdict(c),
        )


def simulate(config: SimConfig | None = None, **overrides: Any) -> SimResult:
    """Convenience entrypoint to run neonSim with optional field overrides."""
    if config is None:
        cfg = SimConfig(**overrides)
    elif overrides:
        data = asdict(config)
        data.update(overrides)
        cfg = SimConfig(**data)
    else:
        cfg = config
    return NeonSim(cfg).run()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streams", type=int, default=64, help="Concurrent streams/agents")
    p.add_argument("--context", dest="context_len", type=int, default=2048, help="Context length in tokens")
    p.add_argument("--clock-ghz", type=float, default=1.5, help="Assumed clock frequency in GHz")
    p.add_argument("--memory", dest="memory_type", choices=("sram", "hbm"), default="sram")
    p.add_argument("--expert-skew", type=float, default=0.0, help="Zipf skew parameter (0.0 = uniform)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--hidden", type=int, default=2880)
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--tiles", type=int, default=128)
    p.add_argument("--simd-width", type=int, default=16)
    p.add_argument("--hbm-bw-gb-s", type=float, default=4224.0)
    p.add_argument("--sram-bw-tb-s", type=float, default=40.0)
    p.add_argument("--kv-banks", type=int, default=16)
    p.add_argument("--multicast-groups", type=int, default=4)
    p.add_argument("--json", dest="json_path", type=Path, help="Optional path to write JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = SimConfig(
        streams=args.streams,
        context_len=args.context_len,
        clock_ghz=args.clock_ghz,
        memory_type=args.memory_type,
        layers=args.layers,
        hidden=args.hidden,
        experts=args.experts,
        top_k=args.top_k,
        kv_heads=args.kv_heads,
        tiles=args.tiles,
        simd_width=args.simd_width,
        hbm_bw_gb_s=args.hbm_bw_gb_s,
        sram_bw_tb_s=args.sram_bw_tb_s,
        kv_banks=args.kv_banks,
        multicast_groups=args.multicast_groups,
        expert_skew=args.expert_skew,
        seed=args.seed,
    )
    res = NeonSim(cfg).run()
    payload = res.to_dict()

    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(
        f"neonSim ({res.model_kind}) | {res.memory_type.upper()} | "
        f"context {res.context_len} | streams {res.streams} | {res.clock_ghz:g} GHz"
    )
    print(
        f"Throughput: {res.aggregate_tok_s:,.1f} aggregate tok/s | "
        f"{res.single_stream_tok_s:,.1f} per-stream tok/s | "
        f"util {res.compute_util_pct:.1f}%"
    )
    print(
        f"Cycles ({res.total_cycles:,}): "
        f"compute={res.compute_cycles:,} "
        f"weight_stall={res.weight_stall_cycles:,} "
        f"multicast_stall={res.multicast_stall_cycles:,} "
        f"kv_stall={res.kv_stall_cycles:,} "
        f"expert_imbalance={res.expert_imbalance_cycles:,}"
    )
    print(f"Area: {res.area} | Cost: {res.cost} | Power: {res.power}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

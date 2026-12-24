"""Cycle schedule for neongrid_fabric. Run from the repository root.

Estimates only. Projection latencies use the interleaved RTL regression;
the external memory, tensor transport and host rates are assumptions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import ceil
import random

if __package__:
    from .perf_sim import ModelConfig
else:
    from perf_sim import ModelConfig


@dataclass(frozen=True)
class Grid:
    ghz: float = 1.5
    stacks_gbs: float = 4224
    latency_ns: float = 100
    clusters: int = 1
    engines: int = 8
    sram: bool = False
    fast_io: bool = False
    # Full-layer pages across all clusters. Sliding rings are separate.
    pages: int = 16384


@dataclass
class Timing:
    projection: int = 0
    attention: int = 0
    vector: int = 0
    weight_bytes: int = 0
    kv_bytes: int = 0

    @property
    def cycles(self):
        return self.projection + self.attention + self.vector


def schedule(batch: int, context: int, grid: Grid, seed: int = 87) -> Timing:
    """One synchronized decode step with weight multicast across clusters."""
    if (grid.clusters not in ((1, 2, 4) if grid.sram else (1, 2)) or batch % grid.clusters
            or not 1 <= batch <= 128 or not 1 <= context <= 32768
            or min(grid.ghz, grid.stacks_gbs, grid.engines) <= 0 or grid.latency_ns < 0):
        raise ValueError("Invalid NeonGrid workload or hardware configuration")
    if grid.sram and (grid.pages < batch * ceil(context / 16) or grid.pages > 262144
                      or grid.pages < 2*grid.clusters or grid.pages & (grid.pages - 1)):
        raise ValueError("Full KV pages must be a power of two and cover all streams")
    model = ModelConfig()
    n = batch // grid.clusters
    rng = random.Random(seed)
    # Four stacks × 17 read ports × 64 bytes. One copy regardless of C.
    bw = min(grid.stacks_gbs / grid.ghz, 4 * 17 * 64)
    startup = ceil(grid.latency_ns * grid.ghz)
    if grid.sram:
        # 4 slices x 17 banks x 256 bytes per synchronous read.
        bw = 4 * 17 * 256
        startup = 2
    act_width = 64 if grid.fast_io else 32
    scatter_width = 256 if grid.fast_io else 128
    times = Timing()

    def projections(jobs):
        # Double buffering allows DMA to lead execution by one descriptor.
        # One ordered fetch stream. Charge startup, including for small tiles.
        dma = compute = prev_compute = 0
        for blocks, streams, scatter, post in jobs:
            stripe_bytes = 3 * 1024 * 17 * blocks
            times.weight_bytes += stripe_bytes
            dma = max(dma, prev_compute) + startup + ceil(stripe_bytes / bw) + 4
            groups = ceil(streams / 8)
            # Three independent rows per cell. Seven drain cycles, result
            # handshake and next launch. Down projections drain scatter banks.
            work = groups * (3 * blocks + 7 + 2)
            if scatter:
                work += streams * (3072 // scatter_width) + groups * 6
            prev_compute, compute = compute, max(dma, compute) + work + post
        times.projection += compute

    # Charge activation loads at one or two 32-element blocks/clock. Assume
    # local forwarding between producers and the activation write port.
    def norm():
        return 13 + max(ceil(model.d_model / 64) + 4, model.d_model // act_width)

    for layer in range(model.n_layers):
        times.vector += n * norm()
        # Q/K/V packed into two 3072-row descriptors, including padding.
        projections([(90, n, False, 0)] * 2)
        times.vector += n * (36 + 7)  # RoPE
        length = min(context, 128) if layer % 2 == 0 else context
        # Worst-case running max update overlaps eight value chunks.
        # Prefetch can overlap computation. KV is unshared across streams.
        traffic = batch * (length + 1) * 1024
        times.kv_bytes += traffic
        if grid.sram:
            # Round-robin issue, one complete KV position per cluster per
            # clock. Include stores, two translation/read stages and tail.
            times.attention += n
            for start in range(0, n, grid.engines):
                width = min(n-start, grid.engines)
                times.attention += max(11, width) * length + 34 + width
        else:
            times.attention += max(ceil(n / grid.engines) * (11 * length + 32),
                                   startup + ceil(traffic / bw))
        times.vector += n * (model.q_dim // act_width)
        projections([(128, n, False, 0)])
        times.vector += n * (47 + norm() + 36)  # residual, norm, router
        counts = [[0] * 32 for _ in range(grid.clusters)]
        for stream in range(batch):
            for e in rng.sample(range(32), 4):
                counts[stream % grid.clusters][e] += 1
        jobs = []
        # Both DMAs must be ready. Bill the busier cluster for every expert.
        for count in map(max, zip(*counts)):
            if count:
                # Rewind the expert after gate and up. Keep gate outputs
                # locally. Stream SwiGLU into the second activation bank.
                jobs.extend([(90, count, False, 0),
                             (90, count, False, count * (model.d_ff // act_width) + 6),
                             (90, count, True, 0)])
        projections(jobs)
        times.vector += n * 47 + 32  # residual, bucket scan
    times.vector += n * norm()
    projections([(90, n, False, 0)] * ceil(model.vocab_size / 3072))
    return times


def rate(batch: int, context: int, grid: Grid, seed: int = 87):
    result = schedule(batch, context, grid, seed)
    return batch * grid.ghz * 1e9 / result.cycles, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--ghz", type=float, default=1.5)
    ap.add_argument("--latency-ns", type=float, default=100)
    ap.add_argument("--engines", type=int, default=8)
    ap.add_argument("--compare", action="store_true",
                    help="Compare original HBM, paired writes and all-SRAM configurations")
    ap.add_argument("--pages", type=int, default=16384, help="Total full-attention SRAM pages")
    args = ap.parse_args()
    if args.compare:
        print(f"Projected tok/s | {args.ghz:g} GHz | {args.context} context | "
              f"{args.engines} GQA engines/cluster | INT8 KV")
        print("Design          Tiles   Batch 64   Batch 128   128 per user")
        for name, c, resident, fast in [
            ("HBM baseline", 2, False, False), ("HBM paired", 2, False, True),
            ("SRAM baseline", 2, True, False), ("SRAM paired", 2, True, True),
            ("SRAM paired", 4, True, True),
        ]:
            g = Grid(ghz=args.ghz, latency_ns=args.latency_ns, clusters=c, engines=args.engines,
                     sram=resident, fast_io=fast, pages=args.pages)
            a, b = (rate(n, args.context, g)[0] for n in (64, 128))
            print(f"{name:15} {64*c:5} {a:10.1f} {b:11.1f} {b/128:14.1f}")
        return
    print(f"Projected only | {args.ghz:g} GHz | {args.context} context | "
          f"4.224 TB/s shared | {args.engines} GQA engines/cluster | INT8 KV")
    print("Tiles Batch    tok/s  per user   proj ms  attn ms   vec ms   step ms")
    for c in (1, 2):
        g = Grid(ghz=args.ghz, clusters=c, latency_ns=args.latency_ns, engines=args.engines)
        for b in (64, 128):
            tps, t = rate(b, args.context, g)
            ms = [x / (g.ghz * 1e6) for x in (t.projection, t.attention, t.vector, t.cycles)]
            print(f"{64*c:5} {b:5} {tps:8.1f} {tps/b:9.1f} "
                  f"{ms[0]:9.3f} {ms[1]:8.3f} {ms[2]:8.3f} {ms[3]:9.3f}")


if __name__ == "__main__":
    main()

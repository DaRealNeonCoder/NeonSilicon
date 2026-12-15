#!/usr/bin/env python3
"""GPT-OSS-20B MoE routing & KV access trace generator, analyzer, and replay tool.

Rank 10 modeling tool: generates deterministic JSONL traces capturing per-(step, layer)
Top-k of E MoE expert routing (with configurable Zipf skew) and per-stream KV page
accesses (with configurable temporal/page locality), analyzes architectural bottlenecks
(entropy, Gini imbalance, hot experts, KV bank collision rate, straggler overhead,
replication recommendations), and replays traces against tile & KV bank hardware models.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import json
import math
from pathlib import Path
import random
from typing import Any


DEFAULT_STEPS = 16
DEFAULT_LAYERS = 24
DEFAULT_STREAMS = 64
DEFAULT_EXPERTS = 32
DEFAULT_TOP_K = 4
DEFAULT_KV_PAGES = 256
DEFAULT_EXPERT_SKEW = 0.5
DEFAULT_KV_LOCALITY = 0.3
DEFAULT_SEED = 42
DEFAULT_TILES = 64
DEFAULT_KV_BANKS = 16
REPLICATION_MEAN_MULTIPLIER = 1.5


def _require_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}, got {value!r}")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return fval


def write_trace(records: Iterable[dict[str, Any]], out: str | Path) -> Path:
    """Write trace records to a JSONL file (one JSON object per line)."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
    return out_path


def load_trace(trace_path: str | Path) -> list[dict[str, Any]]:
    """Load and validate trace records from a JSONL file."""
    path = Path(trace_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no} of {path}: {exc}") from exc
            _validate_record(rec, line_no - 1)
            records.append(rec)
    if not records:
        raise ValueError(f"trace file {path} contains no records")
    return records


def _validate_record(rec: Any, idx: int) -> None:
    if not isinstance(rec, dict):
        raise ValueError(f"record {idx} must be a dict, got {type(rec).__name__}")
    required = ("step", "layer", "streams", "expert_ids", "kv_pages")
    missing = [k for k in required if k not in rec]
    if missing:
        raise ValueError(f"record {idx} missing required keys: {missing}")

    _require_int(rec["step"], f"record[{idx}].step", minimum=0)
    _require_int(rec["layer"], f"record[{idx}].layer", minimum=0)
    streams = _require_int(rec["streams"], f"record[{idx}].streams", minimum=1)

    expert_ids = rec["expert_ids"]
    if not isinstance(expert_ids, list) or len(expert_ids) != streams:
        raise ValueError(
            f"record[{idx}].expert_ids must be a list of length {streams}"
        )
    for s, picks in enumerate(expert_ids):
        if not isinstance(picks, list) or not picks:
            raise ValueError(f"record[{idx}].expert_ids[{s}] must be a non-empty list")
        seen: set[int] = set()
        for e in picks:
            eid = _require_int(e, f"record[{idx}].expert_ids[{s}]", minimum=0)
            if eid in seen:
                raise ValueError(
                    f"record[{idx}].expert_ids[{s}] has duplicate expert {eid}"
                )
            seen.add(eid)

    kv_pages = rec["kv_pages"]
    if not isinstance(kv_pages, list) or len(kv_pages) != streams:
        raise ValueError(
            f"record[{idx}].kv_pages must be a list of length {streams}"
        )
    for s, page in enumerate(kv_pages):
        _require_int(page, f"record[{idx}].kv_pages[{s}]", minimum=0)


def generate_trace(
    steps: int,
    layers: int,
    streams: int,
    experts: int = DEFAULT_EXPERTS,
    top_k: int = DEFAULT_TOP_K,
    kv_pages: int = DEFAULT_KV_PAGES,
    expert_skew: float = DEFAULT_EXPERT_SKEW,
    kv_locality: float = DEFAULT_KV_LOCALITY,
    seed: int = DEFAULT_SEED,
    out: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate a deterministic GPT-OSS-20B MoE & KV access trace.

    Produces one JSONL-compatible record per (step, layer) with ``top_k`` distinct
    expert selections per stream (Zipf-skewed via Efraimidis-Spirakis sampling) and
    per-stream KV page accesses exhibiting configurable page locality. If ``out`` is
    provided, writes the JSONL trace to that path.
    """
    steps = _require_int(steps, "steps", minimum=1)
    layers = _require_int(layers, "layers", minimum=1)
    streams = _require_int(streams, "streams", minimum=1)
    experts = _require_int(experts, "experts", minimum=1)
    top_k = _require_int(top_k, "top_k", minimum=1)
    kv_pages = _require_int(kv_pages, "kv_pages", minimum=1)
    if top_k > experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed experts ({experts})")
    expert_skew = _require_float(expert_skew, "expert_skew", minimum=0.0)
    kv_locality = _require_float(kv_locality, "kv_locality", minimum=0.0, maximum=1.0)

    # Independent RNG substreams keep MoE routing invariant to KV settings and vice versa.
    moe_rng = random.Random(f"{seed}:moe")
    kv_rng = random.Random(f"{seed}:kv")

    zipf_weights = [max(1e-12, (e + 1) ** (-expert_skew)) for e in range(experts)]
    stream_pages = [kv_rng.randrange(kv_pages) for _ in range(streams)]

    records: list[dict[str, Any]] = []
    for step in range(steps):
        for layer in range(layers):
            step_experts: list[list[int]] = []
            step_kv: list[int] = []

            for s in range(streams):
                keys = [
                    (math.log(max(1e-12, moe_rng.random())) / w, e)
                    for e, w in enumerate(zipf_weights)
                ]
                keys.sort(reverse=True)
                step_experts.append([e for _, e in keys[:top_k]])

                if kv_rng.random() >= kv_locality:
                    stream_pages[s] = kv_rng.randrange(kv_pages)
                step_kv.append(stream_pages[s])

            records.append(
                {
                    "step": step,
                    "layer": layer,
                    "streams": streams,
                    "expert_ids": step_experts,
                    "kv_pages": step_kv,
                }
            )

    if out is not None:
        write_trace(records, out)
    return records


def _map_experts_to_tiles(
    rec_counts: Counter[int],
    num_experts: int,
    tiles: int,
    extra_tile_map: dict[int, int] | None = None,
) -> list[int]:
    """Map per-record expert token counts onto ``tiles`` compute tiles."""
    tile_work = [0] * tiles
    per_expert_tiles = tiles // num_experts if tiles >= num_experts else 0
    rem = tiles - num_experts * per_expert_tiles if per_expert_tiles > 0 else 0

    for e, count in rec_counts.items():
        if count <= 0:
            continue
        if per_expert_tiles > 0:
            base_tile = (e * per_expert_tiles) % tiles
            n_tiles = per_expert_tiles + (1 if e < rem else 0)
            target_tiles = [(base_tile + offset) % tiles for offset in range(n_tiles)]
        else:
            target_tiles = [e % tiles]

        if extra_tile_map and e in extra_tile_map:
            replica_tile = extra_tile_map[e]
            if replica_tile not in target_tiles:
                target_tiles.append(replica_tile)

        per_tile, extra = divmod(count, len(target_tiles))
        for idx, t in enumerate(target_tiles):
            tile_work[t] += per_tile + (1 if idx < extra else 0)

    return tile_work


def _gini_coefficient(values: list[int]) -> float:
    n = len(values)
    total = sum(values)
    if n <= 1 or total == 0:
        return 0.0
    ordered = sorted(values)
    weighted = sum((2 * i - n + 1) * x for i, x in enumerate(ordered))
    return weighted / (n * total)


def analyze_trace(
    records: Iterable[dict[str, Any]],
    tiles: int = DEFAULT_TILES,
    kv_banks: int = DEFAULT_KV_BANKS,
    experts: int | None = None,
) -> dict[str, Any]:
    """Analyze MoE routing & KV access metrics for a trace."""
    tiles = _require_int(tiles, "tiles", minimum=1)
    kv_banks = _require_int(kv_banks, "kv_banks", minimum=1)
    if experts is not None:
        experts = _require_int(experts, "experts", minimum=1)

    record_list = list(records)
    if not record_list:
        raise ValueError("records must be non-empty")

    total_tokens = 0
    expert_counts: Counter[int] = Counter()
    per_record_counts: list[Counter[int]] = []
    max_expert_id = 0
    total_kv_accesses = 0
    total_kv_collisions = 0

    for idx, rec in enumerate(record_list):
        _validate_record(rec, idx)
        streams = rec["streams"]
        total_tokens += streams

        rec_counts: Counter[int] = Counter()
        for picks in rec["expert_ids"]:
            for e in picks:
                rec_counts[e] += 1
                expert_counts[e] += 1
                if e > max_expert_id:
                    max_expert_id = e
        per_record_counts.append(rec_counts)

        pages = rec["kv_pages"]
        distinct_banks = {p % kv_banks for p in pages}
        total_kv_accesses += streams
        total_kv_collisions += streams - len(distinct_banks)

    if experts is not None:
        if max_expert_id >= experts:
            raise ValueError(
                f"trace contains expert index {max_expert_id} >= experts ({experts})"
            )
        num_experts = experts
    else:
        num_experts = max_expert_id + 1

    loads = [expert_counts[e] for e in range(num_experts)]
    total_activations = sum(loads)
    mean_load = total_activations / num_experts
    max_load = max(loads)

    expert_entropy_bits = -sum(
        (c / total_activations) * math.log2(c / total_activations)
        for c in loads
        if c > 0
    )
    max_to_mean_expert_ratio = max_load / mean_load
    gini_imbalance = _gini_coefficient(loads)

    ranked_experts = sorted(range(num_experts), key=lambda e: (-loads[e], e))
    hot_experts = ranked_experts[: min(4, num_experts)]
    recommended_replicated_experts = [
        e for e in ranked_experts if loads[e] > REPLICATION_MEAN_MULTIPLIER * mean_load
    ]

    kv_bank_collision_rate = total_kv_collisions / total_kv_accesses

    ideal_work_sum = 0.0
    actual_work_sum = 0
    for rec_counts in per_record_counts:
        tile_work = _map_experts_to_tiles(rec_counts, num_experts, tiles)
        ideal_work_sum += sum(tile_work) / tiles
        actual_work_sum += max(tile_work)

    estimated_imbalance_overhead_pct = (
        ((actual_work_sum - ideal_work_sum) / ideal_work_sum) * 100.0
        if ideal_work_sum > 0.0
        else 0.0
    )

    return {
        "total_tokens": total_tokens,
        "num_records": len(record_list),
        "num_experts": num_experts,
        "tiles": tiles,
        "kv_banks": kv_banks,
        "expert_entropy_bits": expert_entropy_bits,
        "max_to_mean_expert_ratio": max_to_mean_expert_ratio,
        "gini_imbalance": gini_imbalance,
        "hot_experts": hot_experts,
        "kv_bank_collision_rate": kv_bank_collision_rate,
        "estimated_imbalance_overhead_pct": estimated_imbalance_overhead_pct,
        "recommended_replicated_experts": recommended_replicated_experts,
    }


def replay_trace(
    records: Iterable[dict[str, Any]],
    tiles: int = DEFAULT_TILES,
    kv_banks: int = DEFAULT_KV_BANKS,
    experts: int | None = None,
    replicate_hot: bool = False,
) -> dict[str, Any]:
    """Replay a trace against tile compute mapping and single-ported KV banks."""
    record_list = list(records)
    analysis = analyze_trace(
        record_list, tiles=tiles, kv_banks=kv_banks, experts=experts
    )
    num_experts = analysis["num_experts"]

    extra_tile_map: dict[int, int] | None = None
    if replicate_hot and analysis["recommended_replicated_experts"]:
        # Place hot expert replicas on the coolest tiles observed in baseline mapping.
        total_tile_work = [0] * tiles
        for rec in record_list:
            rec_counts: Counter[int] = Counter(e for picks in rec["expert_ids"] for e in picks)
            tw = _map_experts_to_tiles(rec_counts, num_experts, tiles)
            for t, w in enumerate(tw):
                total_tile_work[t] += w
        coolest_tiles = sorted(range(tiles), key=lambda t: (total_tile_work[t], t))
        extra_tile_map = {
            e: coolest_tiles[idx % tiles]
            for idx, e in enumerate(analysis["recommended_replicated_experts"])
        }

    ideal_compute_units = 0.0
    straggler_compute_units = 0
    kv_stall_cycles = 0

    for rec in record_list:
        rec_counts = Counter(e for picks in rec["expert_ids"] for e in picks)
        tile_work = _map_experts_to_tiles(
            rec_counts, num_experts, tiles, extra_tile_map=extra_tile_map
        )
        ideal_compute_units += sum(tile_work) / tiles
        straggler_compute_units += max(tile_work)

        # Single-ported synchronous KV bank arbitration across all streams in this record.
        bank_counts: Counter[int] = Counter(p % kv_banks for p in rec["kv_pages"])
        kv_stall_cycles += max(bank_counts.values()) - 1

    imbalance_overhead_pct = (
        ((straggler_compute_units - ideal_compute_units) / ideal_compute_units) * 100.0
        if ideal_compute_units > 0.0
        else 0.0
    )

    return {
        "analysis": analysis,
        "replicate_hot": replicate_hot,
        "replicated_experts": sorted(extra_tile_map) if extra_tile_map else [],
        "ideal_compute_units": ideal_compute_units,
        "straggler_compute_units": straggler_compute_units,
        "replayed_imbalance_overhead_pct": imbalance_overhead_pct,
        "kv_stall_cycles": kv_stall_cycles,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Generate a deterministic JSONL trace")
    gen.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Decode steps")
    gen.add_argument("--layers", type=int, default=DEFAULT_LAYERS, help="Transformer layers")
    gen.add_argument("--streams", type=int, default=DEFAULT_STREAMS, help="Concurrent streams")
    gen.add_argument("--experts", type=int, default=DEFAULT_EXPERTS, help="Total MoE experts")
    gen.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Active experts per token")
    gen.add_argument("--kv-pages", type=int, default=DEFAULT_KV_PAGES, help="KV cache page pool size")
    gen.add_argument(
        "--expert-skew",
        type=float,
        default=DEFAULT_EXPERT_SKEW,
        help="Zipf exponent for MoE expert skew (>= 0)",
    )
    gen.add_argument(
        "--kv-locality",
        type=float,
        default=DEFAULT_KV_LOCALITY,
        help="Probability of reusing a stream's active KV page [0, 1]",
    )
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    gen.add_argument("--out", type=Path, required=True, help="Output JSONL trace path")

    ana = subparsers.add_parser("analyze", help="Analyze a JSONL MoE/KV trace")
    ana.add_argument("--trace", type=Path, required=True, help="Input JSONL trace path")
    ana.add_argument("--tiles", type=int, default=DEFAULT_TILES, help="Compute tile count")
    ana.add_argument("--kv-banks", type=int, default=DEFAULT_KV_BANKS, help="KV SRAM bank count")
    ana.add_argument(
        "--experts",
        type=int,
        default=None,
        help="Optional total expert count (defaults to max observed ID + 1)",
    )
    ana.add_argument("--json", dest="json_path", type=Path, default=None, help="Output JSON metrics path")

    rep = subparsers.add_parser("replay", help="Replay a JSONL trace against hardware tile/KV models")
    rep.add_argument("--trace", type=Path, required=True, help="Input JSONL trace path")
    rep.add_argument("--tiles", type=int, default=DEFAULT_TILES, help="Compute tile count")
    rep.add_argument("--kv-banks", type=int, default=DEFAULT_KV_BANKS, help="KV SRAM bank count")
    rep.add_argument("--experts", type=int, default=None, help="Optional total expert count")
    rep.add_argument(
        "--replicate-hot",
        action="store_true",
        help="Replicate recommended hot experts onto coolest tiles during replay",
    )
    rep.add_argument("--json", dest="json_path", type=Path, default=None, help="Output JSON replay path")

    return parser


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "generate":
        records = generate_trace(
            steps=args.steps,
            layers=args.layers,
            streams=args.streams,
            experts=args.experts,
            top_k=args.top_k,
            kv_pages=args.kv_pages,
            expert_skew=args.expert_skew,
            kv_locality=args.kv_locality,
            seed=args.seed,
            out=args.out,
        )
        print(
            f"Generated {len(records)} records ({args.steps} steps x {args.layers} layers, "
            f"{args.streams} streams) -> {args.out}"
        )
        return 0

    if args.command == "analyze":
        records = load_trace(args.trace)
        metrics = analyze_trace(
            records,
            tiles=args.tiles,
            kv_banks=args.kv_banks,
            experts=args.experts,
        )
        if args.json_path is not None:
            _write_json(args.json_path, metrics)
        print(
            f"neonTrace analyze | tokens={metrics['total_tokens']} | "
            f"entropy={metrics['expert_entropy_bits']:.3f} bits | "
            f"gini={metrics['gini_imbalance']:.4f} | "
            f"max/mean={metrics['max_to_mean_expert_ratio']:.2f}x"
        )
        print(
            f"KV collision={metrics['kv_bank_collision_rate']:.4f} ({args.kv_banks} banks) | "
            f"imbalance overhead={metrics['estimated_imbalance_overhead_pct']:.2f}% ({args.tiles} tiles)"
        )
        print(
            f"Hot experts={metrics['hot_experts']} | "
            f"replicate(>1.5x)={metrics['recommended_replicated_experts']}"
        )
        return 0

    if args.command == "replay":
        records = load_trace(args.trace)
        report = replay_trace(
            records,
            tiles=args.tiles,
            kv_banks=args.kv_banks,
            experts=args.experts,
            replicate_hot=args.replicate_hot,
        )
        if args.json_path is not None:
            _write_json(args.json_path, report)
        print(
            f"neonTrace replay | replicate_hot={report['replicate_hot']} | "
            f"imbalance={report['replayed_imbalance_overhead_pct']:.2f}% | "
            f"kv_stall_cycles={report['kv_stall_cycles']}"
        )
        return 0

    raise AssertionError(f"unexpected command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())

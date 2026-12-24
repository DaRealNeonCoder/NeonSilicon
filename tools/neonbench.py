"""Reproducible all-SRAM decode projections. Run with make benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

if __package__:
    from . import grid_perf, perf_sim
else:
    import grid_perf
    import perf_sim


def sram_grid(clusters, engines=16, *, pages=16384, ghz=perf_sim.NODES["n5"].fmax_ghz):
    return grid_perf.Grid(ghz=ghz, clusters=clusters, engines=engines,
                          fast_io=True, sram=True, pages=pages)


def projections(context):
    if not 1 <= context <= 2048:
        raise ValueError("use 1..2048 tokens for the fixed 128-stream SRAM profile")
    node = perf_sim.NODES["n5"]
    rows = {}

    def record(name, streams, rate, kv):
        rows[name] = dict(context=context, streams=streams, ghz=node.fmax_ghz,
                          memory="SRAM", kv=kv, aggregate_tps=rate, per_stream_tps=rate / streams)

    for lanes in (16, 64):
        result = perf_sim.simulate(perf_sim.ModelConfig(), node, perf_sim.SRAM, context,
                                   all_mxfp4=True, scalar_lanes=lanes, sram_stream=True)
        record(f"neonBolt-{lanes}L", 1, result.total_tok_s, "BF16")
    for clusters in (2, 4):
        grid = sram_grid(clusters)
        for streams in (64, 128):
            rate, _ = grid_perf.rate(streams, context, grid)
            record(f"neonGrid-{clusters*64}T-{streams}S", streams, rate, "INT8")
    return rows


def compare(current, previous):
    if current.keys() != previous.keys():
        raise ValueError("different benchmark profiles")
    changes = {}
    for name, row in current.items():
        old = previous[name]
        for field in ("context", "streams", "ghz", "memory", "kv"):
            if row[field] != old[field]:
                raise ValueError(f"{name} has different {field}")
        changes[name] = 100 * (row["aggregate_tps"] / old["aggregate_tps"] - 1)
    return changes


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=Path("build/neonbench.json"))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("choose a separate output file to preserve the baseline")
    changes = {}
    try:
        rows = projections(args.context)
        if args.baseline:
            old = json.loads(args.baseline.read_text())
            if old["profile"] != "sram-projection-v1":
                parser.error("incompatible report")
            changes = compare(rows, old["results"])
    except (ValueError, KeyError, OSError, ZeroDivisionError) as error:
        parser.error(str(error))
    files = [Path(p) for p in (__file__, grid_perf.__file__, perf_sim.__file__)]
    report = dict(profile="sram-projection-v1", revision=git("rev-parse", "HEAD"),
                  dirty=bool(git("status", "--porcelain")), python=platform.python_version(),
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  results=rows)
    if changes:
        report.update(delta_pct=changes, baseline_revision=old["revision"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"SRAM projections | context {args.context} | {perf_sim.NODES['n5'].fmax_ghz:g} GHz")
    print("Profile                aggregate tok/s   per stream    change")
    for name, row in rows.items():
        delta = f"{changes[name]:+.2f}%" if changes else "-"
        print(f"{name:22} {row['aggregate_tps']:15,.1f} {row['per_stream_tps']:12,.1f} {delta:>9}")
    print(args.output)


if __name__ == "__main__":
    main()

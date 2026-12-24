"""Rank paired SRAM Grid designs under explicit workload and package limits."""
import argparse
from dataclasses import asdict, dataclass
import json
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import mean
import subprocess

if __package__:
    from . import neon_cost, perf_sim
    from .neonbench import grid_perf, sram_grid
else:
    import neon_cost
    import perf_sim
    from neonbench import grid_perf, sram_grid


def mapped_delays(directory):
    """ABC reports delay in ps. Never infer a routed clock from these logs."""
    delays = {}
    for top in ("grid_acc", "mxdot_fma"):
        log = (directory / f"{top}.log").read_text()
        hits = re.findall(r"^ABC: .*?Delay\s*=\s*([\d.]+)\s*ps\b", log, re.M)
        if not hits or f"Chip area for module '\\{top}'" not in log:
            raise ValueError(f"incomplete mapping log for {top}")
        delays[top] = max(map(float, hits))
        if not isfinite(delays[top]) or delays[top] <= 0:
            raise ValueError(f"invalid delay for {top}")
    return delays


def routed_blocks(directory, *, global_only=False):
    """Select a completed routing stage explicitly, without falling back."""
    blocks = {}
    for top in ("grid_acc", "mxdot_fma"):
        folder = directory / top
        log = (folder / ("route.log" if global_only else "sta.log")).read_text()
        stage = "NEON_GLOBAL" if global_only else "NEON_EXTRACTED"
        _, marker, section = log.partition(f"{stage} {top}\n")
        if (not marker or not section.rstrip().endswith("NEON_DONE")
                or "[ERROR " in log or "NEON_EXTRACTED" in section):
            raise ValueError(f"incomplete {stage} timing for {top}")
        if not global_only and ((folder / "drc.rpt").stat().st_size or
                                not (folder / "routed.spef").stat().st_size):
            raise ValueError(f"check routing violations and extraction for {top}")

        def measure(pattern):
            match = re.search(pattern, section)
            if not match or not isfinite(float(match[1])):
                raise ValueError(f"missing timing metric for {top}: {pattern}")
            return float(match[1])

        period = measure(r"core_clk period_min = ([\d.]+)")
        setup = measure(r"worst slack max\s+([-\d.]+)")
        hold = measure(r"worst slack min\s+([-\d.]+)")
        if period <= 0 or hold < 0:
            raise ValueError(f"check period and hold slack for {top}")
        blocks[top] = dict(period_ps=period, setup_slack_ps=setup, hold_slack_ps=hold)
    return blocks


@dataclass(frozen=True)
class Search:
    context: int = 2048
    minimum: float = 0
    max_tiles: int = 256
    ghz: float = sram_grid(2).ghz
    seeds: int = 1
    streams: int | None = None
    dense: bool = False
    resize: bool = False
    scenario: str = "base"
    max_area: float | None = None
    max_sram: float | None = None
    max_usd: float | None = None
    max_watts: float | None = None
    other_watts: float | None = None
    pj_per_byte: float | None = None

    def validate(self):
        if not 1 <= self.context <= 32768 or self.seeds < 1 or self.max_tiles not in (128, 256):
            raise ValueError("expected context 1..32768, positive seed count and 128 or 256 tiles")
        if self.streams is not None and (not 2 <= self.streams <= 128 or self.streams % 2):
            raise ValueError("streams must be even and between 2 and 128")
        for name, value in asdict(self).items():
            if isinstance(value, (float, int)) and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.ghz:
            raise ValueError("clock must be positive")
        if (self.max_watts is not None or self.other_watts is not None or
                self.pj_per_byte is not None) and (self.other_watts is None or not self.pj_per_byte):
            raise ValueError("power scenarios require --other-watts and positive --pj-per-byte")


def power(rate, timing, streams, config):
    if config.other_watts is None:
        return None
    m = perf_sim.ModelConfig()
    macs = m.n_layers * (m.attn_params_per_layer + m.moe_active_params_per_layer) + m.lm_head_params
    traffic = (timing.weight_bytes + timing.kv_bytes) / streams
    pj = macs * perf_sim.NODES["n5"].pj_per_mac + traffic * config.pj_per_byte
    return config.other_watts + rate * pj * 1e-12


def search(config):
    config.validate()
    costs = {"low": neon_cost.LOW, "base": neon_cost.BASE, "high": neon_cost.HIGH}[config.scenario]
    step = 2 if config.dense else 16
    batches = [config.streams] if config.streams else range(step, 129, step)
    rows = []
    for clusters in (2, 4):
        if 64 * clusters > config.max_tiles:
            continue
        for streams in batches:
            needed = streams * ceil(config.context / 16)
            pages = 1 << (max(needed, 2 * clusters) - 1).bit_length() if config.resize else 16384
            if streams % clusters or needed > pages:
                continue
            part = neon_cost.grid_package(clusters, pages)
            area, usd = part.estimate(costs)
            limits = [(config.max_area, area), (config.max_sram, part.sram_gb), (config.max_usd, usd)]
            if any(limit is not None and value > limit for limit, value in limits):
                continue
            for engines in (8, 16):
                grid = sram_grid(clusters, engines, pages=pages, ghz=config.ghz)
                runs = [grid_perf.rate(streams, config.context, grid, seed)
                        for seed in range(87, 87 + config.seeds)]
                rates = [r for r, _ in runs]
                if min(rates) / streams < config.minimum:
                    continue
                watts = None
                if config.other_watts is not None:
                    watts = max(power(r, t, streams, config) for r, t in runs)
                    if config.max_watts is not None and watts > config.max_watts:
                        continue
                avg = mean(rates)
                rtl = dict(C=clusters, ENGINES=engines, WIDTH=256, ALL_SRAM=1,
                           KV_PAGES=pages // clusters)
                rows.append(dict(aggregate_tps=avg, per_stream_tps=avg/streams,
                                 worst_stream_mean=min(rates)/streams, seed_tps=rates,
                                 streams=streams, tiles=64*clusters, rtl=rtl,
                                 sram_gb=part.sram_gb, area_mm2=area, usd=usd,
                                 tps_per_usd=avg/usd, peak_seed_watts=watts))
    return sorted(rows, key=lambda r: (-r["aggregate_tps"], r["usd"], r["rtl"]["ENGINES"]))


def explore(context, minimum, max_tiles):
    """Preserve the original tuple interface."""
    rows = search(Search(context, minimum, max_tiles))
    return sorted([(r["aggregate_tps"], r["per_stream_tps"], r["tiles"],
                    r["rtl"]["ENGINES"], r["streams"]) for r in rows], reverse=True)


def elaborate(rtl):
    command = ["slang", "--timescale", "1ns/1ps", "--top", "neongrid_fabric",
               "-f", "rtl/top/neongrid_fabric.f"]
    for key, value in rtl.items():
        command.extend(["-G", f"{key}={value}"])
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--min-tps", dest="minimum", type=float, default=0,
                        help="minimum mean per stream for every seed")
    parser.add_argument("--max-tiles", type=int, choices=(128, 256), default=256)
    workloads = parser.add_mutually_exclusive_group()
    workloads.add_argument("--streams", type=int, help="fix concurrency instead of sweeping")
    workloads.add_argument("--dense", action="store_true", help="try every balanced concurrency")
    parser.add_argument("--seeds", type=int, default=1, help="routing seeds starting at 87")
    parser.add_argument("--right-size-pages", dest="resize", action="store_true")
    parser.add_argument("--scenario", choices=("low", "base", "high"), default="base")
    parser.add_argument("--max-area", type=float, help="total silicon mm²")
    parser.add_argument("--max-sram", type=float, help="decimal GB")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--max-watts", type=float)
    parser.add_argument("--other-watts", type=float, help="all power outside projection MACs and SRAM traffic")
    parser.add_argument("--pj-per-byte", type=float, help="energy per transferred weight or KV byte")
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument("--ghz", type=float, default=Search.ghz)
    clock.add_argument("--asap7-dir", type=Path, help="use mapped ABC block delays as a sensitivity case")
    clock.add_argument("--routed-dir", type=Path, help="use extracted ASAP7 block timing")
    clock.add_argument("--global-dir", type=Path, help="use global route estimates before detailed routing")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--elaborate", action="store_true", help="check the winning RTL configuration with slang")
    parser.add_argument("--rank", choices=("aggregate_tps", "tps_per_usd"), default="aggregate_tps")
    args = parser.parse_args()
    try:
        delays = mapped_delays(args.asap7_dir) if args.asap7_dir else {}
        routed = routed_blocks(args.routed_dir) if args.routed_dir else {}
        if args.global_dir:
            routed = routed_blocks(args.global_dir, global_only=True)
        if routed:
            args.ghz = 1000 / max(b["period_ps"] for b in routed.values())
        if delays:
            args.ghz = 1000 / max(delays.values())
        config = Search(**{k: v for k, v in vars(args).items() if k in Search.__dataclass_fields__})
        rows = search(config)
        rows.sort(key=lambda r: r[args.rank], reverse=True)
        if args.elaborate and rows:
            elaborate(rows[0]["rtl"])
        if args.output:
            report = dict(kind="SRAM analytical projections", inputs=asdict(config), rank=args.rank,
                          first_seed=87, unplaced_asap7_ps=delays, results=rows,
                          global_asap7=routed if args.global_dir else {},
                          routed_asap7=routed if args.routed_dir else {},
                          winner_elaborated=bool(rows and args.elaborate))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    source = "ASAP7 unplaced block sensitivity" if delays else "assumed clock"
    if routed:
        source = "ASAP7 global routing estimate" if args.global_dir else "ASAP7 extracted block sensitivity"
    print(f"SRAM projections | {config.ghz:.6g} GHz ({source}) | context {config.context} | "
          f"{config.seeds} seed(s) | {config.scenario} costs")
    if not rows:
        parser.exit(1, "No feasible configuration. Check KV capacity and limits.\n")
    print("Total tok/s   Mean/user  Worst mean  Tiles  Eng/C  Streams  SRAM GB   mm²     USD    W")
    for r in rows:
        watts = "-" if r["peak_seed_watts"] is None else f"{r['peak_seed_watts']:.1f}"
        print(f"{r['aggregate_tps']:11,.1f} {r['per_stream_tps']:11,.1f} {r['worst_stream_mean']:11,.1f}"
              f" {r['tiles']:6} {r['rtl']['ENGINES']:6} {r['streams']:8} {r['sram_gb']:8.3f}"
              f" {r['area_mm2']:6.0f} {r['usd']:7.0f} {watts:>6}")


if __name__ == "__main__":
    main()

"""Illustrative USD per production accelerator package. See docs/NEONGRID_SRAM.md.

Assumptions are scenario inputs, not foundry quotes. Decimal GB and Mb.
The expensive custom package and its assembly yield are especially uncertain.
"""
import argparse
from dataclasses import dataclass
from math import ceil, pi


@dataclass(frozen=True)
class Assumptions:
    wafer: float = 17000
    usable: float = 0.84
    die_yield: float = 0.78
    package_yield: float = 0.80
    sram_mbit_mm2: float = 32
    hbm_gb: float = 15
    package_floor: float = 1100
    package_per_mm2: float = 0.45
    logic_scale: float = 1.0


LOW = Assumptions(15000, .87, .88, .92, 34, 12, 850, .30, .70)
BASE = Assumptions()
HIGH = Assumptions(21000, .80, .65, .65, 26, 17, 1450, .75, 1.5)


@dataclass(frozen=True)
class Package:
    name: str
    sram_gb: float
    logic_mm2: float
    hbm_gb: int = 0

    def estimate(self, a):
        area = self.sram_gb * 8000 / a.sram_mbit_mm2 + self.logic_mm2 * a.logic_scale
        die_cost = area * a.wafer / (pi * 150**2 * a.usable * a.die_yield)
        # Charge assembly per good package. Die and stack losses are extra.
        packaging = max(a.package_floor, area * a.package_per_mm2)
        total = (die_cost + self.hbm_gb * a.hbm_gb) / a.package_yield + packaging
        return area, total


def grid_package(clusters, pages, model_gb=13.8):
    """Full KV pages are shared across clusters. Each cluster has 128 local rings."""
    if clusters not in (1, 2, 4) or not 2*clusters <= pages <= 262144 or pages & (pages-1):
        raise ValueError("invalid SRAM cluster or page count")
    kv = (pages + clusters * 128 * 8) * 16 * 12 * 1024 / 1e9
    return Package(f"Grid SRAM {clusters*64}", model_gb + kv + .05*clusters, 150*clusters)


def packages(context=2048, model_gb=13.8):
    if not 1 <= context <= 32768:
        raise ValueError("Context must be between 1 and 32,768")
    # Match the hardware's power-of-two full-page pool, 128 total streams.
    pages = 1 << (128 * ceil(context / 16) - 1).bit_length()
    bolt_kv = 12 * (context + 128) * 2048 / 1e9
    yield Package("Bolt SRAM", model_gb + bolt_kv, 100)
    yield Package("Grid HBM 128", 0.10, 400, 144)
    for clusters in (2, 4):
        # PAGES excludes sliding windows. The RTL reserves rings for all
        # 128 local IDs on each cluster. Allow 50 MB/cluster for local RAM.
        yield grid_package(clusters, pages, model_gb)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--model-gb", type=float, default=13.8, help="Common residency budget")
    args = ap.parse_args()
    if args.model_gb < 11.525419008:
        ap.error("Model budget cannot be smaller than the padded projection store")
    print("Illustrative manufacturing USD per good package, excluding development and board")
    print("Design           SRAM GB    mm^2      low     base     high    vs Bolt")
    for i, part in enumerate(packages(args.context, args.model_gb)):
        area, base = part.estimate(BASE)
        if i == 0:
            bolt = base
        print(f"{part.name:16} {part.sram_gb:7.2f} {area:7.0f} "
              f"{part.estimate(LOW)[1]:8.0f} {base:8.0f} {part.estimate(HIGH)[1]:8.0f}"
              f" {base/bolt:9.2f}x")


if __name__ == "__main__":
    main()

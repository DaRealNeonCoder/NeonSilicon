#!/usr/bin/env python3
"""BOiLS-inspired Yosys/ABC logic synthesis recipe optimizer for NeonSilicon.

Searches sequences of ABC optimization primitives (balance, rewrite, refactor,
resub, fraig, dc2, strash) to find Pareto-optimal (delay_ps, area_um2) recipes
for SystemVerilog RTL blocks targeting ASAP7 or SKY130 standard cell libraries.

Supports two execution modes:
- ``yosys``: invokes ``yosys`` with the generated ABC script and parses
  cell area, LUT/gate count, and ABC delay.
- ``surrogate``: deterministic analytical cost model for fast offline DSE,
  testing, and recipe ranking before launching full Yosys runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

ABC_PRIMITIVES: tuple[str, ...] = (
    "b",       # balance
    "rw",      # rewrite
    "rw -z",   # zero-gain rewrite
    "rf",      # refactor
    "rf -z",   # zero-gain refactor
    "rs",      # resub
    "rs -z",   # zero-gain resub
    "dc2",     # combinational optimization
    "fraig",   # functional reduction
)

SEED_RECIPES: dict[str, tuple[str, ...]] = {
    "resyn": ("b", "rw", "rw -z", "b", "rw -z", "b"),
    "resyn2": ("b", "rw", "rf", "b", "rw", "rw -z", "b", "rf -z", "rw -z", "b"),
    "resyn2a": ("b", "rw", "b", "rw", "rw -z", "b", "rw -z", "b"),
    "compress2": ("b -l", "rw -l", "rwz -l", "b -l", "rwz -l", "b -l"),
    "delay_focus": ("b", "dc2", "b", "rw", "b", "rf", "b"),
    "area_focus": ("rw", "rf", "rs", "rw -z", "rf -z", "rs -z", "dc2"),
}


@dataclass(frozen=True)
class SynthResult:
    recipe_name: str
    ops: tuple[str, ...]
    delay_ps: float
    area_um2: float
    cell_count: int
    mode: str
    abc_script: str
    status: str = "ok"

    @property
    def fmax_mhz(self) -> float:
        return 1_000_000.0 / self.delay_ps if self.delay_ps > 0 else 0.0

    @property
    def adp(self) -> float:
        """Area-Delay Product (um^2 * ns)."""
        return self.area_um2 * (self.delay_ps / 1000.0)


@dataclass
class SynthOptReport:
    top_module: str
    pdk: str
    mode: str
    trials: list[SynthResult] = field(default_factory=list)
    pareto: list[SynthResult] = field(default_factory=list)
    best_delay: SynthResult | None = None
    best_area: SynthResult | None = None
    best_adp: SynthResult | None = None


def format_abc_script(ops: Sequence[str], target_delay_ps: float | None = None) -> str:
    """Build a valid Yosys-ABC script string from primitive operations."""
    parts = ["strash"]
    parts.extend(ops)
    if target_delay_ps is not None:
        parts.append(f"map -D {target_delay_ps:.1f}")
    else:
        parts.append("map")
    parts.append("topo")
    parts.append("stime")
    return "; ".join(parts)


def parse_yosys_abc_output(stdout: str) -> tuple[float, float, int]:
    """Extract (delay_ps, area_um2, cell_count) from Yosys/ABC stime + stat output."""
    delay_ps = 0.0
    area_um2 = 0.0
    cell_count = 0

    m_delay = re.search(r"Delay\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ps", stdout)
    if m_delay:
        delay_ps = float(m_delay.group(1))
    else:
        m_arr = re.search(r"Arrival\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout)
        if m_arr:
            delay_ps = float(m_arr.group(1))

    m_area = re.search(r"Chip area for module[^:]*:\s*([0-9]+(?:\.[0-9]+)?)", stdout)
    if m_area:
        area_um2 = float(m_area.group(1))
    else:
        m_abc_area = re.search(r"Area\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout)
        if m_abc_area:
            area_um2 = float(m_abc_area.group(1))

    m_cells = re.search(r"Number of cells:\s*([0-9]+)", stdout)
    if m_cells:
        cell_count = int(m_cells.group(1))

    return delay_ps, area_um2, cell_count


def evaluate_surrogate(
    top_module: str,
    ops: Sequence[str],
    pdk: str = "asap7",
    recipe_name: str = "candidate",
) -> SynthResult:
    """Deterministic surrogate model for ABC recipe delay/area trade-offs."""
    base_delay = 1800.0 if pdk.lower() == "asap7" else 14500.0
    base_area = 620.0 if pdk.lower() == "asap7" else 8400.0

    # Deterministic module-specific scaling from module name hash
    h = int(hashlib.sha256(top_module.encode()).hexdigest()[:8], 16)
    mod_scale = 0.8 + (h % 40) / 100.0
    delay = base_delay * mod_scale
    area = base_area * mod_scale

    # Model per-primitive effects with diminishing returns
    seen: dict[str, int] = {}
    for op in ops:
        key = op.split()[0]
        count = seen.get(key, 0)
        decay = 0.65 ** count
        seen[key] = count + 1
        if key == "b":
            delay *= 1.0 - 0.055 * decay
            area *= 1.0 + 0.012 * decay
        elif key in ("rw", "rwz"):
            delay *= 1.0 - 0.018 * decay
            area *= 1.0 - 0.045 * decay
        elif key == "rf":
            delay *= 1.0 - 0.022 * decay
            area *= 1.0 - 0.038 * decay
        elif key == "rs":
            delay *= 1.0 + 0.010 * decay
            area *= 1.0 - 0.050 * decay
        elif key == "dc2":
            delay *= 1.0 - 0.035 * decay
            area *= 1.0 - 0.042 * decay
        elif key == "fraig":
            delay *= 1.0 - 0.015 * decay
            area *= 1.0 - 0.030 * decay

    cell_unit = 0.85 if pdk.lower() == "asap7" else 11.5
    cells = max(1, int(round(area / cell_unit)))
    script = format_abc_script(ops)
    return SynthResult(
        recipe_name=recipe_name,
        ops=tuple(ops),
        delay_ps=round(delay, 2),
        area_um2=round(area, 2),
        cell_count=cells,
        mode="surrogate",
        abc_script=script,
    )


def evaluate_yosys(
    rtl_files: Sequence[str],
    top_module: str,
    liberty: str,
    ops: Sequence[str],
    pdk: str = "asap7",
    recipe_name: str = "candidate",
    target_delay_ps: float | None = None,
    timeout_s: int = 120,
) -> SynthResult:
    """Run Yosys + ABC with a specific recipe and parse PPA results."""
    script = format_abc_script(ops, target_delay_ps=target_delay_ps)
    if shutil.which("yosys") is None:
        return SynthResult(
            recipe_name=recipe_name,
            ops=tuple(ops),
            delay_ps=0.0,
            area_um2=0.0,
            cell_count=0,
            mode="yosys",
            abc_script=script,
            status="yosys_not_found",
        )

    read_cmds = " ".join(f"read_verilog -sv {f};" for f in rtl_files)
    yosys_cmd = (
        f"{read_cmds} synth -top {top_module}; "
        f"dfflibmap -liberty {liberty}; "
        f"abc -liberty {liberty} -script '+{script}'; "
        f"stat -liberty {liberty}"
    )
    proc = subprocess.run(
        ["yosys", "-q", "-p", yosys_cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return SynthResult(
            recipe_name=recipe_name,
            ops=tuple(ops),
            delay_ps=0.0,
            area_um2=0.0,
            cell_count=0,
            mode="yosys",
            abc_script=script,
            status=f"error_{proc.returncode}",
        )
    delay_ps, area_um2, cells = parse_yosys_abc_output(proc.stdout)
    return SynthResult(
        recipe_name=recipe_name,
        ops=tuple(ops),
        delay_ps=delay_ps,
        area_um2=area_um2,
        cell_count=cells,
        mode="yosys",
        abc_script=script,
    )


def compute_pareto(results: Iterable[SynthResult]) -> list[SynthResult]:
    """Return non-dominated (delay_ps, area_um2) frontier sorted by delay."""
    valid = [r for r in results if r.status == "ok" and r.delay_ps > 0 and r.area_um2 > 0]
    valid.sort(key=lambda r: (r.delay_ps, r.area_um2))
    frontier: list[SynthResult] = []
    best_area = math.inf
    for r in valid:
        if r.area_um2 < best_area:
            frontier.append(r)
            best_area = r.area_um2
    return frontier


def mutate_recipe(ops: Sequence[str], rng: random.Random, max_len: int = 12) -> tuple[str, ...]:
    """Mutate an ABC recipe by substituting, inserting, or deleting a primitive."""
    seq = list(ops)
    action = rng.choice(["sub", "ins", "del", "swap"])
    if action == "sub" and seq:
        seq[rng.randrange(len(seq))] = rng.choice(ABC_PRIMITIVES)
    elif action == "ins" and len(seq) < max_len:
        seq.insert(rng.randrange(len(seq) + 1), rng.choice(ABC_PRIMITIVES))
    elif action == "del" and len(seq) > 3:
        seq.pop(rng.randrange(len(seq)))
    elif action == "swap" and len(seq) >= 2:
        i, j = rng.sample(range(len(seq)), 2)
        seq[i], seq[j] = seq[j], seq[i]
    return tuple(seq)


def optimize_recipes(
    top_module: str,
    pdk: str = "asap7",
    iterations: int = 20,
    seed: int = 42,
    mode: str = "surrogate",
    rtl_files: Sequence[str] = (),
    liberty: str = "",
) -> SynthOptReport:
    """Run evolutionary / BOiLS-style search over ABC recipes."""
    rng = random.Random(seed)
    trials: list[SynthResult] = []
    seen_ops: set[tuple[str, ...]] = set()

    def _eval(name: str, ops: tuple[str, ...]) -> SynthResult:
        if mode == "yosys":
            return evaluate_yosys(rtl_files, top_module, liberty, ops, pdk=pdk, recipe_name=name)
        return evaluate_surrogate(top_module, ops, pdk=pdk, recipe_name=name)

    for name, ops in SEED_RECIPES.items():
        if ops not in seen_ops:
            seen_ops.add(ops)
            trials.append(_eval(name, ops))

    for idx in range(iterations):
        frontier = compute_pareto(trials)
        parent = rng.choice(frontier) if frontier else trials[-1]
        cand_ops = mutate_recipe(parent.ops, rng)
        if cand_ops in seen_ops:
            cand_ops = tuple(rng.choices(ABC_PRIMITIVES, k=rng.randint(5, 10)))
        seen_ops.add(cand_ops)
        trials.append(_eval(f"mut_{idx:03d}", cand_ops))

    pareto = compute_pareto(trials)
    valid = [t for t in trials if t.status == "ok" and t.delay_ps > 0]
    best_delay = min(valid, key=lambda r: r.delay_ps) if valid else None
    best_area = min(valid, key=lambda r: r.area_um2) if valid else None
    best_adp = min(valid, key=lambda r: r.adp) if valid else None

    return SynthOptReport(
        top_module=top_module,
        pdk=pdk,
        mode=mode,
        trials=trials,
        pareto=pareto,
        best_delay=best_delay,
        best_area=best_area,
        best_adp=best_adp,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BOiLS-style Yosys/ABC synthesis recipe optimizer.")
    parser.add_argument("--top", required=True, help="Top module name")
    parser.add_argument("--pdk", default="asap7", choices=["asap7", "sky130", "gf180"])
    parser.add_argument("--mode", default="surrogate", choices=["surrogate", "yosys"])
    parser.add_argument("--rtl", nargs="*", default=[], help="RTL files (for yosys mode)")
    parser.add_argument("--liberty", default="", help="Liberty file path (for yosys mode)")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)

    report = optimize_recipes(
        top_module=args.top,
        pdk=args.pdk,
        iterations=args.iterations,
        seed=args.seed,
        mode=args.mode,
        rtl_files=args.rtl,
        liberty=args.liberty,
    )
    payload = asdict(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

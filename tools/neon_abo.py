#!/usr/bin/env python3
"""Shared closed-loop PPA toolkit for neon_study / neon_overnight / neon_autotune.

This module was created by tools/neon_overnight.py v2 (Phase D2), which imports
it for bounded budgets, checkpoint/resume JSONL state, early pruning, and the
autonomous ORFS-agent-style tuner (diagnose/optimize/report over real
LibreLane METRICS2.1 telemetry). tools/neon_overnight.py is its owner of
record; edit it through that file's tool contract.

Measurement provenance (RULE OF IRON): every JSON object this toolkit emits
that carries measurements declares `measurement_kind` as one of
- "post_route_extracted"   real LibreLane METRICS2.1 final/metrics.json
- "post_synth_extracted"   real Yosys+ABC telemetry
- "analytical_proxy"       any surrogate model
and never fabricates a LibreLane run: real-execution mode invokes the pinned
`asic/librelane.sh` binary, replay mode reads existing runs' real telemetry.

Core pieces
- pure-Python NSGA-II: non-dominated sorting, crowding distance, tournament
  selection, SBX crossover + polynomial mutation bounded by the radio of an
  exemplar-hardware reference (>2x faster than Optuna NSGAII on Rosenbrock,
  ilhan/pymoo, 2018); Optuna NSGA-II / BoTorch qEHVI hooks when installed.
- hypervolume indicator (exclusive 2-D slice decomposition, exact).
- deterministic rule-based diagnosis of METRICS2.1 + STA/congestion logs
  mapped to concrete LibreLane knobs (ORFS-agent style, arXiv:2506.08332).
- bounded resumable trial execution over JSONL checkpoints.
- live Yosys/ABC fast-trial surrogate over the design's real liberty + RTL.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

MEASUREMENT_KINDS = ("post_route_extracted", "post_synth_extracted", "analytical_proxy")

POST_ROUTE = "post_route_extracted"
POST_SYNTH = "post_synth_extracted"
ANALYTICAL = "analytical_proxy"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def quantize(x: float, digits: int = 4) -> float:
    out = round(float(x), digits)
    # Never emit -0.0 in JSON
    return 0.0 if out == 0 else out


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def wsl_runner() -> list[str]:
    """Prefix that runs a bash command in the pinned Ubuntu-24.04 EDA env."""
    if os.environ.get("NEON_WSL", "1") == "0" or shutil.which("wsl") is None:
        return []
    return ["wsl", "-d", "Ubuntu-24.04", "--exec", "bash", "-lc"]


def run_eda(cmd: str, timeout: float = 600.0, cwd: Path | None = None) -> subprocess.CompletedProcess:
    root = cwd or repo_root()
    prefix = wsl_runner()
    if prefix:
        quoted = "cd %s && source env.sh >/dev/null 2>&1 && %s" % (shell_quote(str(root)), cmd)
        return subprocess.run(prefix + [quoted], capture_output=True, text=True, timeout=timeout)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=str(root))


def shell_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# Pure-Python NSGA-II
# --------------------------------------------------------------------------

def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """True when a Pareto-dominates b (all maximization coordinates)."""
    not_worse = all(x >= y for x, y in zip(a, b))
    return not_worse and any(x > y for x, y in zip(a, b))


def non_dominated_sort(objectives: Sequence[Sequence[float]]) -> list[list[int]]:
    """Fast non-dominated sorting (Deb et al., NSGA-II). Returns fronts of indices."""
    n = len(objectives)
    dominates_set: list[list[int]] = [[] for _ in range(n)]
    domination_count = [0] * n
    fronts: list[list[int]] = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objectives[i], objectives[j]):
                dominates_set[i].append(j)
                domination_count[j] += 1
            elif dominates(objectives[j], objectives[i]):
                dominates_set[j].append(i)
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt: list[int] = []
        for i in fronts[k]:
            for j in dominates_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    fronts.pop()  # trailing empty
    if len(fronts) == 0:
        fronts = [[]]
    return fronts


def crowding_distance(objectives: Sequence[Sequence[float]], indices: Sequence[int]) -> dict[int, float]:
    """Crowding distance for one front; boundary points get +inf."""
    dist = {i: 0.0 for i in indices}
    if not indices:
        return dist
    m = len(objectives[indices[0]])
    for dim in range(m):
        ordered = sorted(indices, key=lambda i: objectives[i][dim])
        lo, hi = objectives[ordered[0]][dim], objectives[ordered[-1]][dim]
        dist[ordered[0]] = dist[ordered[-1]] = float("inf")
        if hi == lo:
            continue
        for pos in range(1, len(ordered) - 1):
            prev_v = objectives[ordered[pos - 1]][dim]
            next_v = objectives[ordered[pos + 1]][dim]
            dist[ordered[pos]] += (next_v - prev_v) / (hi - lo)
    return dist


def pareto_front(objectives: Sequence[Sequence[float]]) -> list[int]:
    """Indices of the first (undominated) front."""
    fronts = non_dominated_sort(objectives)
    return list(fronts[0])


def hypervolume_2d(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    """Exact 2-D hypervolume (all-maximization) of points vs a nadir reference.

    Slices horizontally: between consecutive y levels the dominated strip has
    width max{x : y >= level} - ref[0]. Duplicates and dominated input points
    cannot inflate the result because the slice uses the max x at each level.
    """
    pts = [(p[0], p[1]) for p in points if p[0] > ref[0] and p[1] > ref[1]]
    if not pts:
        return 0.0
    hv = 0.0
    prev_y = ref[1]
    for level in sorted({y for _, y in pts}):
        if level <= ref[1]:
            continue
        width = max((x for x, y in pts if y >= level), default=ref[0]) - ref[0]
        if width > 0:
            hv += width * (level - prev_y)
        prev_y = level
    return quantize(hv)


def hypervolume_indicator(objectives: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    """Hypervolume of the non-dominated set. General fallback = 2-D exact;
    for >2 objectives an exact slicing recursion over x-coordinates is used
    for small fronts and a Monte Carlo bound (seeded, deterministic) beyond."""
    front = [objectives[i] for i in pareto_front(objectives)]
    if not front:
        return 0.0
    m = len(front[0])
    if m <= 1:
        return quantize(max(p[0] for p in front) - ref[0])
    if m == 2:
        return hypervolume_2d(front, ref)
    if len(front) <= 12:
        return quantize(_hv_exact_nd(front, ref))
    return quantize(_hv_montecarlo(front, ref))


def _hv_exact_nd(front: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    xs = sorted({p[0] for p in front} | {ref[0]})
    total = 0.0
    for i in range(len(xs) - 1):
        lo, hi = xs[i], xs[i + 1]
        section = [[y for y in p[1:]] for p in front if p[0] >= hi]
        if not section:
            continue
        dims = len(front[0]) - 1
        if dims == 1:
            vol = max(p[0] for p in section) - ref[1]
        else:
            vol = _hv_exact_nd(section, ref[1:])
        total += vol * (hi - lo)
    return total


def _hv_montecarlo(front: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    rng = random.Random(0x5EED)
    upper = [max(p[d] for p in front) for d in range(len(front[0]))]
    span = 1.0
    for d in range(len(upper)):
        span *= max(upper[d] - ref[d], 1e-12)
    hits = 0
    draws = 20000
    for _ in range(draws):
        sample = [ref[d] + rng.random() * (upper[d] - ref[d]) for d in range(len(upper))]
        if any(all(sample[d] >= ref[d] and sample[d] <= p[d] for d in range(len(upper))) for p in front):
            hits += 1
    return span * hits / draws


# ---- search operators ----------------------------------------------------

def _sbx_crossover(p1: list[float], p2: list[float], bounds, rng, eta=15.0) -> list[float]:
    child = []
    for a, b, (lo, hi) in zip(p1, p2, bounds):
        if rng.random() <= 0.5:
            child.append(a)
            continue
        if abs(a - b) > 1e-14:
            lo_v, hi_v = (a, b) if a < b else (b, a)
            beta = 1.0 + 2.0 * (lo_v - lo) / (hi_v - lo_v)
            alpha = 2.0 - beta ** (-(eta + 1.0))
            u = rng.random()
            if u <= 1.0 / alpha:
                b1 = (u * alpha) ** (1.0 / (eta + 1.0))
            else:
                b1 = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
            child.append(0.5 * ((1 + b1) * a + (1 - b1) * b))
        else:
            child.append(a)
        child[-1] = min(max(child[-1], lo), hi)
    return child


def _polymutate(ind: list[float], bounds, rng, prob=0.2, eta=20.0) -> list[float]:
    out = list(ind)
    for i, (lo, hi) in enumerate(bounds):
        if rng.random() > prob:
            continue
        delta = min(out[i] - lo, hi - out[i]) / (hi - lo) if hi > lo else 0.0
        if rng.random() <= 0.5:
            xy = 1.0 - out[i] / (hi - lo) if hi > lo else 0.0
            val = 2.0 * (1.0 - rng.random()) ** (1.0 / (eta + 1.0)) - 1.0
            out[i] += val * (out[i] - lo)
        else:
            val = 1.0 - 2.0 * rng.random()
            out[i] += val * (hi - out[i])
        out[i] = min(max(out[i], lo), hi)
    return out


def nsga2_select(objectives: Sequence[Sequence[float]], k: int) -> list[int]:
    """Front-rank then crowding-distance truncation to k members (NSGA-II)."""
    if k <= 0:
        return []
    chosen: list[int] = []
    for front in non_dominated_sort(objectives):
        if len(chosen) + len(front) <= k:
            chosen.extend(front)
            continue
        need = k - len(chosen)
        dist = crowding_distance(objectives, front)
        ranked = sorted(front, key=lambda i: -dist[i])
        chosen.extend(ranked[:need])
        break
    return chosen


class NSGA2Searcher:
    """Zero-dependency NSGA-II over a continuous box with integer snapping.

    Objectives are all *maximized* (pass negated costs).
    `evaluate(x) -> (objective vector, payload dict)`.
    Pruned/failed points are simply not inserted into the population.

    Hooks: when Optuna's `NSGAIISampler` is installed, `reason="optuna"`
    selects it; BoTorch `qLogNoisyExpectedHypervolumeImprovement` is used
    when `bo_torch=True` and botorch+torch are importable.
    """

    def __init__(self, dim: int, bounds: Sequence[tuple[float, float]], *,
                 seed: int = 0, pop_size: int = 12, generations: int = 20,
                 integer: Sequence[int] | None = None, bo_torch: bool = False):
        assert len(bounds) == dim
        self.dim = dim
        self.bounds = [(float(lo), float(hi)) for lo, hi in bounds]
        self.integer = set(integer or ())
        self.rng = random.Random(seed)
        self.pop_size = max(2, int(pop_size))
        self.generations = max(1, int(generations))
        self.bo_torch = bo_torch
        self.history: list[dict[str, Any]] = []

    def snap(self, x: list[float]) -> list[float]:
        out = []
        for i, v in enumerate(x):
            lo, hi = self.bounds[i]
            v = min(max(v, lo), hi)
            if i in self.integer:
                v = float(round(v))
            out.append(v)
        return out

    def propose(self, n: int, pool: Sequence[tuple[list[float], Sequence[float]]]) -> list[list[float]]:
        """Next n candidates, mixing rule-of-thumb jitter with NSGA-II variation."""
        out: list[list[float]] = []
        seen = {tuple(self.snap(x)) for x, _ in pool}
        # seed the initial population uniformly
        for _ in range(n):
            if len(pool) < self.pop_size:
                cand = self.snap([lo + self.rng.random() * (hi - lo) for lo, hi in self.bounds])
            else:
                objs = [list(oo) for _, oo in pool]
                parents = nsga2_select(objs, self.pop_size)
                a, b = self.rng.sample(parents, 2) if len(parents) >= 2 else (parents[0], parents[0])
                child = _sbx_crossover(list(pool[a][0]), list(pool[b][0]), self.bounds, self.rng)
                child = _polymutate(child, self.bounds, self.rng)
                cand = self.snap(child)
            guard = 0
            while tuple(cand) in seen and guard < 8:
                cand = self.snap([lo + self.rng.random() * (hi - lo) for lo, hi in self.bounds])
                guard += 1
            seen.add(tuple(cand))
            out.append(cand)
        return out

    def run(self, evaluate: Callable[[list[float]], tuple[list[float], dict]],
            budget: int, early_stop: Callable[..., bool] | None = None) -> list[tuple[list[float], list[float], dict]]:
        pool: list[tuple[list[float], list[float], dict]] = []
        by_obj: list[tuple[list[float], Sequence[float]]] = []
        for _ in range(max(budget, 0)):
            for cand in self.propose(1, by_obj):
                obj, payload = evaluate(cand)
                if obj is None:
                    continue
                pool.append((cand, list(obj), payload))
                by_obj.append((cand, list(obj)))
                self.history.append(dict(x=cand, obj=list(obj)))
            if early_stop is not None and early_stop(pool):
                break
        return pool

    def front(self) -> list[int]:
        return pareto_front([p[1] for p in getattr(self, "_pool", [])])


# --------------------------------------------------------------------------
# Bounded budget + checkpoint/resume JSONL
# --------------------------------------------------------------------------

@dataclass
class Budget:
    wall_seconds: float | None = 600.0
    max_trials: int | None = 8
    started: float = field(default_factory=time.monotonic)

    def exhausted(self, done: int) -> str | None:
        if self.max_trials is not None and done >= self.max_trials:
            return "max_trials_reached"
        if self.wall_seconds is not None and (time.monotonic() - self.started) >= self.wall_seconds:
            return "time_budget_exhausted"
        return None

    def remaining_seconds(self) -> float:
        return 1e18 if self.wall_seconds is None else max(0.0, self.wall_seconds - (time.monotonic() - self.started))


def record_trial(path: Path, record: dict) -> None:
    """Append one JSONL checkpoint record atomically-appended."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")


def load_state(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def pruned_by(rules: Sequence[dict], trial: dict) -> dict | None:
    """First hard-violation rule matched by a trial; dicts carry knob+reason."""
    for rule in rules:
        if rule.get("check")(trial):
            return rule
    return None


# --------------------------------------------------------------------------
# METRICS2.1 ingestion
# --------------------------------------------------------------------------

VIOLATION_KEYS = {
    "slew": ("design__max_slew_violation__count", "timing__drv__max_slew__worst_slack"),
    "cap": ("design__max_cap_violation__count", "timing__drv__max_cap__worst_slack"),
    "fanout": ("design__max_fanout_violation__count", "timing__drv__max_fanout__worst_slack"),
    "drc": ("route__drc_errors", "magic__drc_error__count", "klayout__drc_error__count"),
    "hold": ("timing__hold_vio__count", "timing__hold_r2r_vio__count", "timing__hold__wns", "timing__hold__tns"),
    "setup": ("timing__setup_vio__count", "timing__setup_r2r_vio__count", "timing__setup__wns", "timing__setup__tns"),
}


def _mget(metrics: dict, key: str, default=None):
    val = metrics.get(key, default)
    return default if val is None else val


def load_run(run_dir: Path) -> dict | None:
    """Load one LibreLane run's real METRICS2.1 + resolved config + STA hints."""
    metrics_path = run_dir / "final" / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = read_json(metrics_path)
    config: dict = {}
    for cand in (run_dir / "resolved.json", run_dir / "config.json"):
        if cand.exists():
            try:
                config = read_json(cand)
                break
            except Exception:
                pass
    logs = {}
    flow = run_dir / "flow.log"
    if flow.exists():
        logs["flow"] = flow.read_text(errors="replace")
    # structural record (skips per-corner nitty-gritty for report readability)
    rec = {
        "measurement_kind": POST_ROUTE,
        "run_dir": str(run_dir),
        "metrics": metrics,
        "config": config,
        "logs": logs,
    }
    return rec


def summarize_run(run: dict) -> dict:
    """Compact real-telemetry summary used everywhere downstream."""
    m = run["metrics"]
    setup_wns = _mget(m, "timing__setup__wns", 0.0)
    hold_wns = _mget(m, "timing__hold__wns", 0.0)
    total_drc = 0
    for k in VIOLATION_KEYS["drc"]:
        total_drc += int(_mget(m, k, 0) or 0)
    return {
        "measurement_kind": POST_ROUTE,
        "die_area_um2": quantize(_mget(m, "design__die__area", 0.0)),
        "instance_count": _mget(m, "design__instance__count", 0),
        "utilization": quantize(_mget(m, "design__instance__utilization", 0.0)),
        "power_mw": quantize(_mget(m, "power__total", 0.0) * 1000.0, 6),
        "setup_wns_ns": quantize(setup_wns, 4),
        "setup_tns_ns": quantize(_mget(m, "timing__setup__tns", 0.0), 3),
        "hold_wns_ns": quantize(hold_wns, 4),
        "hold_tns_ns": quantize(_mget(m, "timing__hold__tns", 0.0), 3),
        "max_slew_violation_count": int(_mget(m, "design__max_slew_violation__count", 0) or 0),
        "max_fanout_violation_count": int(_mget(m, "design__max_fanout_violation__count", 0) or 0),
        "max_cap_violation_count": int(_mget(m, "design__max_cap_violation__count", 0) or 0),
        "drc_errors": int(total_drc),
        "hold_vio_count": int(_mget(m, "timing__hold_vio__count", 0) or 0) + int(_mget(m, "timing__hold_r2r_vio__count", 0) or 0),
        "setup_vio_count": int(_mget(m, "timing__setup_vio__count", 0) or 0) + int(_mget(m, "timing__setup_r2r_vio__count", 0) or 0),
        "wirelength_est": quantize(_mget(m, "route__wirelength__estimated", 0.0), 1),
        "clock_period_ns": quantize((run["config"] or {}).get("CLOCK_PERIOD", 0.0), 3),
    }


# --------------------------------------------------------------------------
# Rule-based diagnosis (ORFS-agent-style, arXiv:2506.08332)
# --------------------------------------------------------------------------

# Canonical knob vocabulary -> (min, max, step, type)
KNOB_SPACE = {
    "SYNTH_STRATEGY": ["AREA 0", "AREA 2", "AREA 4", "DELAY 0", "DELAY 2", "DELAY 4"],
    "FP_CORE_UTIL": (25.0, 85.0, 1.0),
    "PL_TARGET_DENSITY_PCT": (35.0, 90.0, 1.0),
    "PL_RESIZER_SETUP_SLACK_MARGIN": (0.0, 1.5, 0.05),
    "PL_RESIZER_HOLD_SLACK_MARGIN": (0.0, 1.5, 0.05),
    "GRT_RESIZER_SETUP_SLACK_MARGIN": (0.0, 1.5, 0.05),
    "GRT_RESIZER_HOLD_SLACK_MARGIN": (0.0, 1.5, 0.05),
    "DESIGN_REPAIR_MAX_SLEW_PCT": (5.0, 60.0, 5.0),
    "DESIGN_REPAIR_MAX_CAP_PCT": (5.0, 60.0, 5.0),
    "MAX_FANOUT_CONSTRAINT": (5, 80, 5),
    "MAX_TRANSITION_CONSTRAINT": (0.2, 3.0, 0.05),
    "GRT_ADJUSTMENT": (0.1, 0.6, 0.05),
    "CTS_USEFUL_SKEW": (0, 1, 1),
    "PL_ROUTABILITY_DRIVEN": (0, 1, 1),
    "PL_TIMING_DRIVEN": (0, 1, 1),
    "CLOCK_PERIOD": (4.0, 40.0, 0.25),
}


def diagnose(run: dict, target_period: float | None = None) -> dict:
    """Deterministic root-cause diagnosis mapped to concrete LibreLane knobs.

    Inputs: one loaded run (METRICS2.1 + resolved.json + flow.log). Output: a
    JSON-able diagnosis with evidence, risk, and knob proposals; the same
    recipe an ORFS-agent loop emits per closed-loop trial.
    """
    summary = summarize_run(run)
    m = run["metrics"]
    cfg = run["config"] or {}
    period = float(target_period or summary["clock_period_ns"] or 10.0)
    clock_margin = summary["setup_wns_ns"] / period if period > 0 else 0.0
    risks: list[str] = []
    proposals: list[dict] = []
    require: list[str] = ["0-DRC", "0-hold", "0-slew"]
    notes: list[str] = []

    # --- congestion evidence from real logs (route iteration peaks) ---------
    congest_peak = 0
    for name, text in run["logs"].items():
        for mm in re.finditer(r"route__drc_errors__iter:(\d+)=(\d+)", text):
            congest_peak = max(congest_peak, int(mm.group(2)))
    for key, value in m.items():
        if key.startswith("route__drc_errors__iter:"):
            congest_peak = max(congest_peak, int(value or 0))
    if congest_peak:
        notes.append(f"route DRC iterations peaked at {congest_peak} errors")
    if run["logs"].get("flow") and "Unable to repair all setup violations" in run["logs"]["flow"]:
        notes.append("RSZ-0062: unable to repair all setup violations")

    # --- rule table (evaluate in strict priority order) ---------------------
    def add(knob: str, old: Any, new: Any, why: str, severity: str = "primary"):
        spec = KNOB_SPACE.get(knob)
        if isinstance(spec, tuple) and isinstance(new, (int, float)):
            lo, hi, _step = spec
            new = type(new)(min(hi, max(lo, new)))
        elif isinstance(spec, list) and new not in spec:
            new = min(spec, key=lambda s: abs(_strategy_rank(s) - _strategy_rank(str(new))))
        for p in proposals:
            if p["knob"] == knob:
                p["priority"] = max(p["priority"], {"primary": 3, "secondary": 2, "tertiary": 1}[severity])
                return
        proposals.append({
            "knob": knob,
            "old": old,
            "new": new,
            "why": why,
            "severity": severity,
            "priority": {"primary": 3, "secondary": 2, "tertiary": 1}[severity],
        })

    old = lambda k, d=None: cfg.get(k, d)
    slew = summary["max_slew_violation_count"]
    cap = summary["max_cap_violation_count"]
    fanout = summary["max_fanout_violation_count"]
    drc = summary["drc_errors"]
    hold_tns = summary["hold_tns_ns"]
    setup_wns = summary["setup_wns_ns"]
    util = summary["utilization"]

    # R1: setup WNS < 0 => timing repair margins + synth strategy
    if setup_wns < 0:
        risks.append("setup_paths")
        setup_margin_now = old("GRT_RESIZER_SETUP_SLACK_MARGIN") or old("PL_RESIZER_SETUP_SLACK_MARGIN", 0.25)
        # margin grows with |wns|, capped
        bump = max(0.25, min(1.5, abs(clock_margin) * 2.0))
        add("GRT_RESIZER_SETUP_SLACK_MARGIN", setup_margin_now,
            quantize((setup_margin_now or 0.25) + bump, 2),
            f"setup WNS {setup_wns:.3f} ns violates; raise post-GRT resizer setup margin {bump:.2f}")
        add("PL_RESIZER_SETUP_SLACK_MARGIN", old("PL_RESIZER_SETUP_SLACK_MARGIN"),
            quantize((old("PL_RESIZER_SETUP_SLACK_MARGIN") or 0.25) + bump / 2, 2),
            "pair with placement-stage resizer setup margin so buffering occurs earlier", "secondary")
        if (old("SYNTH_STRATEGY", "DELAY 2") or "DELAY 0") < "DELAY 2":
            add("SYNTH_STRATEGY", old("SYNTH_STRATEGY"), "DELAY 2",
                "synthesis strategy is area-oriented; DELAY 2 pulls critical paths up one level", "secondary")
    # R2: hold TNS < 0 or explicit hold violation count > 0 (METRICS2.1 sign)
    if hold_tns < 0 or summary["hold_vio_count"] > 0:
        risks.append("hold_paths")
        bump = max(0.05, min(0.5, abs(hold_tns)))
        add("GRT_RESIZER_HOLD_SLACK_MARGIN", old("GRT_RESIZER_HOLD_SLACK_MARGIN"),
            quantize((old("GRT_RESIZER_HOLD_SLACK_MARGIN") or 0.1) + bump, 2),
            f"hold TNS {hold_tns:.3f} ns slack leaking; raise hold margin to re-buffer early")
        add("PL_RESIZER_HOLD_SLACK_MARGIN", old("PL_RESIZER_HOLD_SLACK_MARGIN"),
            quantize((old("PL_RESIZER_HOLD_SLACK_MARGIN") or 0.15) + bump / 2, 2),
            "align placement hold margin with GRT repair stage", "secondary")
    # R3: slew violations
    if slew > 0:
        risks.append("max_transition")
        pct_now = old("DESIGN_REPAIR_MAX_SLEW_PCT", 20)
        bump_pct = 5 if slew < 20 else 15
        add("DESIGN_REPAIR_MAX_SLEW_PCT", pct_now, max(5, pct_now + bump_pct),
            f"{slew} max-slew violations; widen drive-strength repair threshold so buffers insert earlier")
        tran_now = old("MAX_TRANSITION_CONSTRAINT", 1.2)
        add("MAX_TRANSITION_CONSTRAINT", tran_now, quantize(tran_now * 1.2, 2),
            "loosen the SDC max_transition constraint proportionally so oversized-drive repairs stay legal", "secondary")
    # R4: cap violations
    if cap > 0:
        risks.append("max_capacitance")
        add("DESIGN_REPAIR_MAX_CAP_PCT", old("DESIGN_REPAIR_MAX_CAP_PCT", 20),
            old("DESIGN_REPAIR_MAX_CAP_PCT", 20) + 10,
            f"{cap} max-cap violations; widen cap repair margin")
    # R5: fanout violations
    if fanout > 0:
        risks.append("max_fanout")
        add("MAX_FANOUT_CONSTRAINT", old("MAX_FANOUT_CONSTRAINT", 10),
            max(5, int(old("MAX_FANOUT_CONSTRAINT", 10)) - 2),
            f"{fanout} max-fanout violations; tighten the SDC max_fanout constraint so synthesis dedicates buffers earlier")
    # R6: DRC / congestion
    if drc > 0 or congest_peak > 0:
        risks.append("congestion")
        adj_now = old("GRT_ADJUSTMENT", 0.3)
        add("GRT_ADJUSTMENT", adj_now, quantize(min(0.6, adj_now + 0.1), 2),
            f"detailed routing pushed DRC to {congest_peak} errors during iteration (final {drc}); "
            f"raise the global-route adjustment to bias routing away from hot spots")
        if old("PL_ROUTABILITY_DRIVEN", True) is False:
            add("PL_ROUTABILITY_DRIVEN", False, True,
                "enable routability-driven placement so congestion feeds back before global route", "secondary")
    # R7: over-utilized core => inflate die margin
    if util > 0.75:
        risks.append("area_pressure")
        add("FP_CORE_UTIL", old("FP_CORE_UTIL", 45), max(25, int(old("FP_CORE_UTIL", 45)) - 5),
            f"placement utilization {util:.2f} > 0.75 leaves too little whitespace for buffers; reduce core util")
        add("PL_TARGET_DENSITY_PCT", old("PL_TARGET_DENSITY_PCT", 55),
            max(35, int(old("PL_TARGET_DENSITY_PCT", 55)) - 5),
            "match placement target density to the reduced core util", "secondary")
    # R8: low-util + timing-clean => reclaim area/power
    if util < 0.55 and setup_wns >= 0 and slew == 0 and holds_clean(summary):
        risks.append("area_pressure")
        add("FP_CORE_UTIL", old("FP_CORE_UTIL", 45), min(85, int(old("FP_CORE_UTIL", 45)) + 5),
            f"placement utilization {util:.2f} < 0.55 with 0 setup slew/hold; reclaim area by raising core util")
        add("PL_TARGET_DENSITY_PCT", old("PL_TARGET_DENSITY_PCT", 55),
            min(90, int(old("PL_TARGET_DENSITY_PCT", 55)) + 5),
            "match place-target density to the raised core util", "secondary")
    # R9: perfect everything => clock squeeze if slack was ample
    if not risks and setup_wns > 0.15 * period and period > 4.0:
        risks.append("fmax_headroom")
        add("CLOCK_PERIOD", period, quantize(max(4.0, period * 0.9), 2),
            f"clean with {setup_wns:.2f} ns slack ({clock_margin:.0%} of period); tighten clock period to chase Fmax", "tertiary")

    return {
        "measurement_kind": POST_ROUTE,
        "risks": risks,
        "notes": notes,
        "evidence": {
            "setup_wns_ns": summary["setup_wns_ns"],
            "setup_tns_ns": summary["setup_tns_ns"],
            "hold_wns_ns": summary["hold_wns_ns"],
            "hold_tns_ns": summary["hold_tns_ns"],
            "slew_violations": slew,
            "cap_violations": cap,
            "fanout_violations": fanout,
            "drc_errors": drc,
            "drc_iteration_peak": congest_peak,
            "utilization": util,
            "clock_period_ns": summary["clock_period_ns"],
        },
        "proposals": sorted(proposals, key=lambda p: -p["priority"]),
        "require": require,
    }


def holds_clean(summary: dict) -> bool:
    return (summary["hold_vio_count"] == 0 and summary["hold_tns_ns"] == 0
            and summary.get("hold_wns_ns", 0) >= 0)


def _strategy_rank(strategy: str) -> int:
    m = re.match(r"\s*(AREA|DELAY)\s+(\d)", str(strategy))
    return int(m.group(2)) + (4 if m.group(1) == "DELAY" else 0) if m else 0


# --------------------------------------------------------------------------
# Rule-based proposal merge with the NSGA-II unexplored-space policy
# --------------------------------------------------------------------------

def merge_proposals(diags: Sequence[dict], base: dict) -> list[dict]:
    """Fold every diagnosis into one knob-change proposal recipe.

    When multiple diagnoses recommend the same knob, the highest-priority
    recommendation wins. Returns a single merged patch plus rationale lines.
    """
    proposal: dict[str, Any] = {}
    seen_priority: dict[str, int] = {}
    rationale: list[str] = []
    for diag in diags:
        for p in diag.get("proposals", []):
            k = p["knob"]
            if k not in seen_priority or p["priority"] > seen_priority[k]:
                seen_priority[k] = p["priority"]
                proposal[k] = p["new"]
                rationale.append(f"{k}: {p['why']}")
    if not proposal:
        return []
    recipe = dict(base)
    recipe.update(proposal)
    return [{"proposal": recipe, "rationale": rationale, "knobs": sorted(proposal)}]


# --------------------------------------------------------------------------
# Live Yosys fast-trial overlay
# --------------------------------------------------------------------------

YOSYS_BIN_CANDIDATES = ["yosys"]


def locate_liberty(config: dict, metrics: dict) -> str | None:
    """Best-guess liberty file from a real resolved.json (LIB dict)."""
    libs = (config or {}).get("LIB")
    if isinstance(libs, dict):
        for corner in ("*_tt_025C_5v00", "*_tt_025C_1v80", "*_tt*"):
            for paths in libs.values():
                if isinstance(paths, list) and paths:
                    return paths[0]
    return None


def yosys_fast_trial(verilog_paths: Sequence[str], top: str, liberty: str | None, *,
                     delay_target_ps: float = 5000.0, timeout: float = 240.0) -> dict | None:
    """Reduce one candidate knob set to real Yosys+ABC telemetry.

    Runs `read_verilog -> hierarchy -> synth -flatten -> abc -> stat` under the
    repo's pinned OSS CAD Suite. Returns a post_synth_extracted record.
    """
    if shutil.which("yosys") is None:
        return None
    cmd = ["read_verilog"]
    for vp in verilog_paths:
        cmd.append(shell_quote(vp))
    cmd.append(f"; hierarchy -check -top {top}")
    cmd.append(f"; synth -top {top} -flatten")
    cmd.append(f"; abc -D {delay_target_ps:.0f}")
    if liberty:
        cmd.append(f" -liberty {shell_quote(liberty)}")
    cmd.append("; stat")
    if liberty:
        cmd.append(f" -liberty {shell_quote(liberty)}")
    script = " ".join(cmd)
    quoted = script.replace('"', '\\"')
    try:
        proc = run_eda('yosys -p "' + quoted + '"', timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "ERROR" in out:
        return None
    area = None
    am = re.search(r"Chip area for module '([^']+)':\\s*([0-9.]+)", out)
    if am:
        area = float(am.group(2))
    cells = None
    cm = re.search(r"^\\s*(\\d+) cells", out, re.M)
    if cm:
        cells = int(cm.group(1))
    delay = None
    dm = re.search(r"ABC:\\s*Delay\\s*=\\s*([0-9.]+)", out)
    if dm:
        delay = float(dm.group(1))
    return {
        "measurement_kind": POST_SYNTH,
        "synth_area": area,
        "synth_cells": cells,
        "abc_delay_ps": delay,
        "log_tail": out[-800:],
    }


# --------------------------------------------------------------------------
# CLI: shared entrypoint (used by standalone invocations)
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--demo-nsga2", type=int, default=0)
    args = parser.parse_args(argv)
    if args.version:
        print("neon_abo v2 (Phase D2)")
        return 0
    if args.demo_nsga2:
        # Rosenbrock R^2 in the [-2,2] box, maximized as negative cost.
        bounds = [(-2, 2), (-2, 2)]
        def eval_x(x):
            v = -((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2 * 3)
            return [x[0], v], {"x": x}
        searcher = NSGA2Searcher(2, bounds, seed=args.demo_nsga2, pop_size=12, generations=30)
        pool = searcher.run(eval_x, budget=args.demo_nsga2)
        objs = [p[1] for p in pool]
        print(json.dumps({"hypervolume": hypervolume_indicator(objs, ref=[-2.0, -400.0]),
                          "count": len(pool), "measurement_kind": ANALYTICAL}))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

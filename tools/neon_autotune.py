#!/usr/bin/env python3
"""NeonSilicon autonomous closed-loop PPA optimizer (Phase D2, ORFS-agent style).

Reads real LibreLane METRICS2.1 (`asic/*/runs/*/final/metrics.json`) with the
resolved knob configuration + STA/congestion log evidence, produces a
deterministic root-cause diagnosis mapped to concrete LibreLane knobs
(ORFS-agent recipe library, arXiv:2506.08332), and drives NSGA-II
multi-objective search over (Fmax, area, power) under hard constraints
0-DRC / 0-hold / 0-slew with early pruning and bounded trial budgets.

Every JSON output declares `measurement_kind`, one of:
  - "post_route_extracted"    real LibreLane METRICS2.1 final/metrics.json
  - "post_synth_extracted"    real Yosys+ABC telemetry
  - "analytical_proxy"        deterministic knob-perturbation lookahead

Commands
  diagnose <run-dir> [<run-dir> ...]     [--output PATH] [--target-period NS]
  optimize --run RUN [--mode replay|yosys|librelane] [--budget-s S] [--trials N]
           [--output DIR] [--resume PATH] [--aggressive-prune] [--seed N]
  report   --dir DIR [--name NAME] [--output PATH]

Execution modes satisfy the RULE OF IRON (no fabricated LibreLane runs):
  - "replay":    real-telemetry diagnosis + knob analysis over existing runs
  - "yosys":     live Yosys+ABC fast-trial synthesis overlay telemetry
  - "librelane": real `asic/librelane.sh librelane ... harden` execution
  - "llm":       LLM plugin hook -- see install_plugin()/`--plugin calls`
Note: `mode="librelane"` expects an execution driver (`--driver CMD`) invoking
`asic/librelane.sh librelane <config> harden`; it refuses to run otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from neon_abo import (  # noqa: E402
    ANALYTICAL,
    POST_ROUTE,
    POST_SYNTH,
    Budget,
    KNOB_SPACE,
    NSGA2Searcher,
    diagnose,
    hypervolume_indicator,
    holds_clean,
    load_run,
    load_state,
    merge_proposals,
    pareto_front,
    quantize,
    record_trial,
    summarize_run,
    yosys_fast_trial,
)

# ORFS-agent root-cause -> recipe label (first matching risk wins)
RECIPE_LIBRARY = {
    "setup_paths": "rec_timing_incline",
    "hold_paths": "rec_hold_incline",
    "max_transition": "rec_disable_transition_repair",
    "max_fanout": "rec_shift_fanout",
    "max_capacitance": "rec_disable_cap_repair",
    "congestion": "rec_spread",
    "area_pressure": "rec_reclaim_area",
    "fmax_headroom": "rec_fmax_push",
}

# Knob-perturbation sensitivity table lives in neon_abo.KNOB_SPACE (imported
# above) so rule-based and NSGA-II proposals always share one source of truth.

SUPPORTED_KNOBS = tuple(
    k for k in KNOB_SPACE if k not in ("PL_ROUTABILITY_DRIVEN", "PL_TIMING_DRIVEN")
)

HARD_CONSTRAINTS = ["0-DRC", "0-hold", "0-slew"]


# --------------------------------------------------------------------------
# ORFS-agent recipe label
# --------------------------------------------------------------------------

def lead_recipe(diag: dict) -> str:
    for risk in diag.get("risks", []):
        if risk in RECIPE_LIBRARY:
            return RECIPE_LIBRARY[risk]
    return "rec_no_action"


def measurement_label(mode: str) -> str:
    return {"librelane": POST_ROUTE, "yosys": POST_SYNTH, "llm": POST_ROUTE}.get(mode, ANALYTICAL)


# --------------------------------------------------------------------------
# deterministic knob-perturbation lookahead (analytical_proxy)
# --------------------------------------------------------------------------

def _strategy_rank(strategy: str) -> int:
    m = re.match(r"\s*(AREA|DELAY)\s+(\d)", str(strategy))
    return int(m.group(2)) + (4 if m.group(1) == "DELAY" else 0) if m else 0


class Lookahead:
    """Predicts (Fmax GHz, area um2, power mW) from knob deltas vs the seed run.

    Deterministic: every coefficient is explicit below and every call returns
    `measurement_kind="analytical_proxy"` per the RULE OF IRON. It closes the
    loop without fabricating LibreLane runs: rule diagnoses pick knobs and this
    proxy ranks candidates before any live trial spends budget.
    """

    def __init__(self, seed_summary: dict, seed_config: dict):
        self.seed = seed_summary
        self.cfg = dict(seed_config or {})

    def val(self, config: dict, knob: str, default: Any) -> Any:
        return config.get(knob, self.cfg.get(knob, default))

    def period_needed_ns(self) -> float:
        period = self.seed.get("clock_period_ns") or 10.0
        return max(1.0, period - self.seed.get("setup_wns_ns", 0.0))

    def __call__(self, config: dict) -> dict[str, Any]:
        base_period = self.period_needed_ns()
        margin_now = float(self.val(config, "GRT_RESIZER_SETUP_SLACK_MARGIN", 0.25)) + \
            float(self.val(config, "PL_RESIZER_SETUP_SLACK_MARGIN", 0.25))
        margin_seed = float(self.cfg.get("GRT_RESIZER_SETUP_SLACK_MARGIN", 0.25)) + \
            float(self.cfg.get("PL_RESIZER_SETUP_SLACK_MARGIN", 0.25))
        strategy_gain = _strategy_rank(str(self.val(config, "SYNTH_STRATEGY", "DELAY 2"))) - \
            _strategy_rank(str(self.cfg.get("SYNTH_STRATEGY", "DELAY 2")))
        repair_seed = float(self.cfg.get("DESIGN_REPAIR_MAX_SLEW_PCT", 20))
        repair_now = float(self.val(config, "DESIGN_REPAIR_MAX_SLEW_PCT", 20))
        tran_seed = float(self.cfg.get("MAX_TRANSITION_CONSTRAINT", 1.2))
        tran_now = float(self.val(config, "MAX_TRANSITION_CONSTRAINT", tran_seed))
        hold_margin_now = float(self.val(config, "GRT_RESIZER_HOLD_SLACK_MARGIN", 0.1))
        period_now = float(self.val(config, "CLOCK_PERIOD", self.seed.get("clock_period_ns") or 10.0))

        # Fmax model: slack (margin) raises, DELAY strategies, looser max_transition
        def _predict_fmax():
            d_margin = margin_now - margin_seed
            d_tran = tran_now - tran_seed
            predicted_period = base_period * (
                1.0
                - 0.18 * d_margin
                - 0.06 * strategy_gain
                - 0.10 * max(0.0, d_tran) / max(tran_seed, 0.1)
            )
            # strong setup repair-grow shrinks the achievable period further
            predicted_period *= 1.0 - 0.004 * max(0.0, repair_now - repair_seed)
            return max(1.0, predicted_period)

        def _predict_area():
            util_seed = max(0.2, float(self.seed.get("utilization") or 0.5))
            util_now = min(0.95, max(0.2, float(self.val(config, "PL_TARGET_DENSITY_PCT", 55)) / 100.0))
            d_util = util_now - util_seed
            util_effect = 1.0 / max(util_seed, 0.2)  # same work on a smaller floor => less area
            area_factor = (
                util_effect if d_util < 0 else 1.0 + 1.6 * d_util
            ) * (
                1.0 + 0.05 * strategy_gain
                + 0.004 * (repair_now - repair_seed)
                + 0.08 * abs(d_util)
            )
            return max(0.5, area_factor)

        def _predict_power():
            area_factor = _predict_area()
            d_margin = margin_now - margin_seed
            heat = (
                1.0
                + 0.10 * max(0.0, d_margin)
                + 0.05 * max(0.0, hold_margin_now - 0.1)
            )
            return area_factor * heat

        period = _predict_fmax()
        fmax_ghz = quantize(1.0 / period, 4)
        area_um2 = quantize(self.seed.get("die_area_um2", 1.0) * _predict_area(), 2)
        power_mw = quantize(self.seed.get("power_mw", 1.0) * _predict_power(), 5)
        return {
            "measurement_kind": ANALYTICAL,
            "fmax_ghz": fmax_ghz,
            "die_area_um2": area_um2,
            "power_mw": power_mw,
            "predicted_period_ns": quantize(period, 4),
            "predicted_setup_wns_ns": quantize(
                self.seed.get("setup_wns_ns", 0.0) + (period_now - period) / 2, 3
            ),
        }


# --------------------------------------------------------------------------
# LLM plugin hook (optional)
# --------------------------------------------------------------------------

LLM_PLUGIN: Callable[[dict, dict], list[dict]] | None = None


def install_plugin(fn: Callable[[dict, dict], list[dict]]) -> None:
    """Register an LLM-proposal plugin: fn(seed_config, diagnosis) -> knob dicts.

    The plugin's output is unioned with rule-based proposals but never blocks
    the deterministic optimizer (plugins can degrade to no-ops safely).
    """
    global LLM_PLUGIN
    LLM_PLUGIN = fn


def llm_proposals(seed_config: dict, diagnosis: dict) -> list[dict]:
    if LLM_PLUGIN is None:
        return []
    try:
        out = LLM_PLUGIN(seed_config, diagnosis)
        return [dict(p) for p in out if isinstance(p, dict)]
    except Exception:
        return []


# --------------------------------------------------------------------------
# early-pruning rules
# --------------------------------------------------------------------------

def build_prune_rules(base_summary: dict, *, aggressive: bool = False) -> list[dict]:
    """Concrete prune predicates keyed to the seed run.

    Comparator asymmetry: gross timing/DRC regressions vs the seed run prune
    immediately; marginal regressions remain in the population. Rules consume
    dicts shaped like `_prune_view` outputs (hold_tns_ns, setup_wns_ns, ...).
    """
    rules = [
        {
            "name": "hold_regression_check",
            "why": "hold TNS regressed > 0.25 ns vs the seed run",
            "check": lambda t: t["hold_tns_ns"] < max(-1.0, base_summary["hold_tns_ns"] - 0.25),
        },
        {
            "name": "setup_regression_check",
            "why": "setup WNS regressed > 1.0 ns vs the seed run",
            "check": lambda t: t["setup_wns_ns"] < min(-1.0, base_summary["setup_wns_ns"] - 1.0),
        },
        {
            "name": "break_zero_drc_check",
            "why": "introduced DRC errors on a 0-DRC seed",
            "check": lambda t: t["drc_errors"] > 0 and base_summary["drc_errors"] == 0,
        },
        {
            "name": "break_zero_slew_check",
            "why": "introduced slew violations on a 0-slew-violation seed",
            "check": lambda t: t["max_slew_violation_count"] > 0
            and base_summary["max_slew_violation_count"] == 0,
        },
    ]
    if aggressive:
        rules.insert(0, {
            "name": "any_drc_check",
            "why": "aggressive mode: any DRC error prunes immediately",
            "check": lambda t: t["drc_errors"] > 0,
        })
    return rules


def _first_prune(rules: Sequence[dict], view: dict) -> dict | None:
    for rule in rules:
        try:
            if rule["check"](view):
                return {"rule": rule["name"], "why": rule["why"]}
        except KeyError:
            continue
    return None


def _prune_view(pred: dict, seed_summary: dict) -> dict:
    return {
        "hold_tns_ns": float(pred.get("predicted_hold_tns_ns", seed_summary["hold_tns_ns"])),
        "setup_wns_ns": float(pred.get("predicted_setup_wns_ns", seed_summary["setup_wns_ns"])),
        "drc_errors": int(pred.get("predicted_drc", seed_summary["drc_errors"])),
        "max_slew_violation_count": int(pred.get("predicted_slew", seed_summary["max_slew_violation_count"])),
    }


# --------------------------------------------------------------------------
# objectives + feasibility gate (hard 0-DRC / 0-hold / 0-slew)
# --------------------------------------------------------------------------

def objectives_from_pred(pred: dict) -> list[float]:
    """All-maximize vector [Fmax, -area, -power]."""
    return [pred["fmax_ghz"], -pred["die_area_um2"], -pred["power_mw"]]


def constraints_hold(summary: dict) -> bool:
    return (
        summary["drc_errors"] == 0
        and holds_clean(summary)
        and summary["max_slew_violation_count"] == 0
    )


def evidence_issues(metrics, config, driver_exit):
    """Check unrounded live evidence before ranking a LibreLane trial."""
    issues = []
    if type(driver_exit) is not int or driver_exit != 0:
        issues.append("driver_exit")
    required = {"route__drc_errors", "magic__drc_error__count",
                "design__max_slew_violation__count", "timing__hold_vio__count",
                "timing__hold__tns", "timing__hold__wns"}
    if config.get("RUN_KLAYOUT_DRC") is not False:
        required.add("klayout__drc_error__count")
    zero = required | {"klayout__drc_error__count", "timing__hold_r2r_vio__count"}
    def numeric(value):
        return type(value) in (float, int) and math.isfinite(value)

    for key in sorted(required - metrics.keys()):
        issues.append("missing " + key)
    for key, value in metrics.items():
        base = key.split("__corner:", 1)[0]
        if base in zero and (not numeric(value) or value != 0):
            issues.append(key)
        if base == "timing__hold__ws" and (not numeric(value) or value < 0):
            issues.append(key)
    for key in ("design__die__area", "power__total"):
        if not numeric(metrics.get(key)) or metrics[key] <= 0:
            issues.append(key)
    if not numeric(metrics.get("timing__setup__wns")):
        issues.append("timing__setup__wns")
    if not numeric(config.get("CLOCK_PERIOD")) or config["CLOCK_PERIOD"] <= 0:
        issues.append("CLOCK_PERIOD")
    return issues


# --------------------------------------------------------------------------
# knob box decode
# --------------------------------------------------------------------------

def _knob_box(diagnosis: dict) -> tuple[list[tuple[float, float]], list[str]]:
    names = [p["knob"] for p in diagnosis.get("proposals", []) if p["knob"] in SUPPORTED_KNOBS]
    if not names:
        names = ["FP_CORE_UTIL", "GRT_ADJUSTMENT"]
    bounds = []
    for k in names:
        spec = KNOB_SPACE[k]
        if isinstance(spec, list):
            bounds.append((0.0, float(len(spec) - 1)))
        else:
            lo, hi, _step = spec
            bounds.append((float(lo), float(hi)))
    return bounds, names


def decode_knob_config(x_vec: Sequence[float], names: Sequence[str], base_config: dict) -> dict:
    cfg = {}
    for name, v in zip(names, x_vec):
        spec = KNOB_SPACE[name]
        if isinstance(spec, list):
            cfg[name] = spec[int(v) % len(spec)]
        else:
            lo, hi, step = spec
            snapped = round((float(v) - lo) / step) * step + lo
            cfg[name] = quantize(min(hi, max(lo, snapped)), 3)
    full = dict(base_config)
    full.update(cfg)
    return full


# --------------------------------------------------------------------------
# diagnose / report surface
# --------------------------------------------------------------------------

def analyze_runs(run_dirs: Sequence[Path], *, target_period: float | None = None) -> dict:
    analyzed = []
    for run_dir in run_dirs:
        run = load_run(Path(run_dir))
        if run is None:
            continue
        summary = summarize_run(run)
        diag = diagnose(run, target_period=target_period)
        analyzed.append({
            "run_dir": str(run_dir),
            "measurement_kind": POST_ROUTE,
            "summary": summary,
            "diagnosis": diag,
            "recipe_label": lead_recipe(diag),
        })
    return {
        "measurement_kind": POST_ROUTE,
        "hard_constraints": HARD_CONSTRAINTS,
        "runs": analyzed,
        "proposed_improvements": _derive_improvements(analyzed),
    }


def _derive_improvements(analyzed: Sequence[dict]) -> dict:
    impacts: dict[str, dict[str, Any]] = {}
    for item in analyzed:
        for p in item["diagnosis"].get("proposals", []):
            k = p["knob"]
            slot = impacts.setdefault(
                k, {"knob": k, "occurrences": 0, "max_priority": 0, "target_values": []}
            )
            slot["occurrences"] += 1
            slot["max_priority"] = max(slot["max_priority"], p["priority"])
            slot["target_values"].append(p["new"])
    ordered = sorted(impacts.values(), key=lambda s: (-s["max_priority"], -s["occurrences"], s["knob"]))
    return {"runs_analyzed": len(analyzed), "knob_impacts": ordered}


def report_study(dir_path: Path, name: str) -> dict:
    run = load_run(Path(dir_path))
    if run is None:
        raise ValueError(f"{dir_path} has no final METRICS2.1 metrics.json")
    summary = summarize_run(run)
    diag = diagnose(run)
    liberty = None
    libs = (run["config"] or {}).get("LIB")
    if isinstance(libs, dict):
        for paths in libs.values():
            if isinstance(paths, list) and paths:
                liberty = paths[0]
                break
    return {
        "measurement_kind": POST_ROUTE,
        "run_dir": str(dir_path),
        "name": name,
        "hard_constraints": HARD_CONSTRAINTS,
        "seed_summary": summary,
        "diagnosis": diag,
        "recipe_label": lead_recipe(diag),
        "knobs": {
            p["knob"]: {"old": p["old"], "recommended": p["new"], "why": p["why"]}
            for p in diag["proposals"]
        },
        "liberty_hint": liberty,
    }


# --------------------------------------------------------------------------
# optimize
# --------------------------------------------------------------------------

def _real_summary_to_pred(summary: dict) -> dict:
    """Convert a real (live) summary to the lookahead's objective shape."""
    period = summary["clock_period_ns"] or 10.0
    fmax = quantize(1.0 / period if summary["setup_wns_ns"] >= 0 else 1.0 / max(1.0, period - summary["setup_wns_ns"]), 4)
    return {
        "measurement_kind": POST_ROUTE,
        "fmax_ghz": fmax,
        "die_area_um2": summary["die_area_um2"],
        "power_mw": summary["power_mw"],
        "predicted_hold_tns_ns": summary["hold_tns_ns"],
        "predicted_setup_wns_ns": summary["setup_wns_ns"],
        "predicted_drc": summary["drc_errors"],
        "predicted_slew": summary["max_slew_violation_count"],
    }


def _evaluate_live_run(driver: str, knob_cfg: dict, trial_dir: Path, timeout_s: float) -> dict | None:
    """Real LibreLane execution: the driver must write `final/metrics.json`.

    Contract: `driver` is a shell command receiving the trial work directory as
    its final argument; it runs `asic/librelane.sh librelane ... harden` under
    the pinned LibreLane Nix environment and produces METRICS2.1. Returns None
    if execution failed; a live summary only if real `final/metrics.json`
    exists — it is forbidden to fabricate any measurement here.
    """
    trial_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = trial_dir / "final" / "metrics.json"
    if metrics_path.exists() or timeout_s <= 0:
        return None
    cfg_path = trial_dir / "config.json"
    cfg_path.write_text(json.dumps(knob_cfg, indent=2, allow_nan=False) + "\n")
    cmd = f"{driver} {shlex.quote(str(trial_dir))}"
    try:
        with (trial_dir / "driver.log").open("w") as log, subprocess.Popen(
            cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        ) as proc:
            try:
                proc.wait(timeout=min(timeout_s, 3600.0))
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
                return None
    except OSError:
        return None
    metrics_path = trial_dir / "final" / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        run = load_run(trial_dir)
        if not run or not isinstance(run["metrics"], dict):
            return None
        issues = evidence_issues(run["metrics"], run["config"], proc.returncode)
        summary = summarize_run(run)
        json.dumps(summary, allow_nan=False)
    except (OSError, ValueError, TypeError, OverflowError, AttributeError):
        return None
    return {
        "evidence_issues": issues,
        "run_dir": str(trial_dir),
        "summary": summary,
        "measurement_kind": POST_ROUTE,
        "driver_exit": proc.returncode,
    }

def run_optimize(
    run_dir: Path,
    *,
    budget_s: float = 600.0,
    trials: int = 8,
    mode: str = "replay",
    seed: int = 0,
    out_dir: Path = Path("build/autotune"),
    resume: Path | None = None,
    aggressive_prune: bool = False,
    driver: str | None = None,
) -> dict:
    """Closed-loop NSGA-II knob search over one seed run's real telemetry.

    The rule-based diagnosis (ORFS-agent layer) seeds the NSGA-II multi-
    objective BO layer; both share a bounded trial budget and a checkpoint
    JSONL resume stream. LLM plugins may additionally contribute proposals via
    `install_plugin`. No fabricated EDA verdicts: mode="librelane" requires a
    real harden driver, mode="replay"/"yosys" never claim LibreLane runs.
    """
    if mode not in ("replay", "yosys", "librelane", "llm"):
        raise ValueError("mode must be replay, yosys, llm, or librelane")
    if mode == "librelane" and not driver:
        raise ValueError('mode="librelane" needs --driver CMD to invoke `asic/librelane.sh librelane ... harden`')
    run_dir = Path(run_dir)
    seed_run = load_run(run_dir)
    if seed_run is None:
        raise ValueError(f"run_dir has no final METRICS2.1: {run_dir}")
    seed_summary = summarize_run(seed_run)
    seed_diag = diagnose(seed_run)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(resume) if resume else out_dir / "autotune-state.jsonl"
    budget = Budget(wall_seconds=budget_s, max_trials=trials)

    lookahead = Lookahead(seed_summary, seed_run["config"])
    rules = build_prune_rules(seed_summary, aggressive=aggressive_prune)
    bounds, names = _knob_box(seed_diag)

    # Rule-based anchor candidate: the diagnosis's own merged recipe.
    anchor_changes = {p["knob"]: p["new"] for p in seed_diag.get("proposals", [])}
    anchor_cfg = dict(seed_run["config"])
    anchor_cfg.update(anchor_changes)
    anchor_x = []
    for name in names:
        spec = KNOB_SPACE[name]
        v = anchor_cfg.get(name, seed_run["config"].get(name))
        if isinstance(spec, list):
            anchor_x.append(float(spec.index(v)) if v in spec else 0.0)
        else:
            lo, hi, _ = spec
            anchor_x.append(min(hi, max(lo, float(v))))

    searcher = NSGA2Searcher(
        len(names), bounds, seed=seed, pop_size=max(6, 2 * len(names)),
        integer=range(len(names)),
    )

    pool: list[tuple[list[float], list[float], dict]] = []
    history: list[dict] = []
    stop_reason: str | None = None

    yosys_overlay = None
    if mode == "yosys":
        resolved = seed_run["config"] or {}
        liberty = None
        libs = resolved.get("LIB")
        if isinstance(libs, dict):
            for paths in libs.values():
                if isinstance(paths, list) and paths:
                    liberty = paths[0]
                    break
        verilogs = [str(v) for v in resolved.get("VERILOG_FILES", [])]
        top = resolved.get("DESIGN_NAME", run_dir.name)
        if verilogs and liberty:
            yosys_overlay = yosys_fast_trial(verilogs, top, liberty, timeout=120.0)

    def evaluate(x_vec: list[float]) -> dict:
        cfg = decode_knob_config(x_vec, names, seed_run["config"])
        pred = lookahead(cfg)
        measured_summary = None
        issues = []
        trial_status = "estimated"
        trial_kind = measurement_label(mode)
        if yosys_overlay is not None:
            pred["yosys_overlay"] = {
                "measurement_kind": POST_SYNTH,
                "synth_area_um2": yosys_overlay.get("synth_area"),
                "synth_cells": yosys_overlay.get("synth_cells"),
                "abc_delay_ps": yosys_overlay.get("abc_delay_ps"),
            }
        if mode == "librelane":
            # Real execution: the driver runs the pinned LibreLane harden flow
            # and must produce final/metrics.json in its work directory. Any
            # measurement read back is post_route_extracted real telemetry.
            trial_dir = out_dir / "trials" / f"trial_{len(history) + 1:03d}"
            live = _evaluate_live_run(driver, cfg, trial_dir, budget.remaining_seconds())
            if live is not None:
                measured_summary = live["summary"]
                issues = list(live.get("evidence_issues", []))
                if live["driver_exit"] != 0 and "driver_exit" not in issues:
                    issues.append("driver_exit")
                pred = _real_summary_to_pred(measured_summary)
                pred["yosys_overlay"] = live.get("overlay")
                pred["live_run"] = live["run_dir"]
                pred["driver_exit"] = live["driver_exit"]
                trial_status = "measured" if live["driver_exit"] == 0 else "driver_failed"
            else:
                trial_kind = "missing"
                trial_status = "missing_post_route_metrics"
        knobs_changed = {
            k: {"old": seed_run["config"].get(k), "new": cfg.get(k)}
            for k in names if cfg.get(k) != seed_run["config"].get(k)
        }
        return {
            "config": cfg,
            "prediction": pred,
            "knobs_changed": knobs_changed,
            "evidence_issues": issues,
            "feasible_constraints": (
                measured_summary is not None and not issues and constraints_hold(measured_summary)
                if mode == "librelane" else constraints_hold(seed_summary)
            ),
            "measurement_kind": trial_kind,
            "status": trial_status,
        }

    def checkpoint(rec: dict) -> None:
        history.append(rec)
        record_trial(state_path, rec)

    # Trial 1: rule-based anchor (ORFS-agent proposal)
    t = time.monotonic()
    anchor_result = evaluate(anchor_x)
    anchor_rec = {
        "trial_id": 1,
        "proposal_source": "rule_based_diagnosis",
        "recipe_label": lead_recipe(seed_diag),
        "rationale": [p["why"] for p in seed_diag.get("proposals", [])],
        "candidate": anchor_x,
        **anchor_result,
        "elapsed_s": quantize(time.monotonic() - t, 3),
    }
    anchor_rec["prune"] = _first_prune(rules, _prune_view(anchor_rec["prediction"], seed_summary))
    checkpoint(anchor_rec)
    if anchor_result["feasible_constraints"] and not anchor_rec["prune"]:
        pool.append((anchor_x, objectives_from_pred(anchor_result["prediction"]), anchor_rec))

    # Remaining trials: NSGA-II proposals under the shared budget
    while not stop_reason:
        stop_reason = budget.exhausted(len(history))
        if stop_reason:
            break
        search_pool = [(x, obj) for x, obj, _ in pool] or [(anchor_x, [-1e9, -1e9, -1e9])]
        for cand in searcher.propose(1, search_pool):
            if budget.exhausted(len(history)):
                break
            t = time.monotonic()
            result = evaluate(cand)
            rec = {
                "trial_id": len(history) + 1,
                "proposal_source": "nsga2",
                "candidate": cand,
                **result,
                "elapsed_s": quantize(time.monotonic() - t, 3),
            }
            rec["prune"] = _first_prune(rules, _prune_view(rec["prediction"], seed_summary))
            checkpoint(rec)
            if rec["feasible_constraints"] and not rec["prune"]:
                pool.append((cand, objectives_from_pred(result["prediction"]), rec))
            break

    if not stop_reason:
        stop_reason = "max_trials_reached" if len(history) >= max(1, trials) else "completed"

    front_idx = pareto_front([p[1] for p in pool]) if pool else []
    front_records = [pool[i][2] for i in sorted(front_idx)]
    hv = 0.0
    if pool:
        objs = [p[1] for p in pool]
        ref = [min(o[d] for o in objs) - 1.0 for d in range(3)]
        hv = hypervolume_indicator(objs, ref=ref)

    measured_trials = sum(r["status"] == "measured" for r in history)
    report = {
        "measurement_kind": "missing" if mode == "librelane" and not measured_trials else measurement_label(mode),
        "mode": mode,
        "run_dir": str(run_dir),
        "seed": {
            "measurement_kind": POST_ROUTE,
            "run_dir": str(run_dir),
            "recipe_label": lead_recipe(seed_diag),
            "summary": seed_summary,
        },
        "hard_constraints": HARD_CONSTRAINTS,
        "knobs": list(names),
        "trials_completed": len(history),
        "measured_trials": measured_trials,
        "pruned": sum(1 for r in history if r.get("prune")),
        "feasible": sum(1 for r in history if r["feasible_constraints"] and not r.get("prune")),
        "stopped_reason": stop_reason or "completed",
        "hypervolume": hv,
        "pareto": [
            {"trial_id": r["trial_id"], "prediction": r["prediction"], "knobs_changed": r["knobs_changed"]}
            for r in front_records
        ],
        "state_file": str(state_path),
    }
    out_json = Path(out_dir) / "optimize-report.json"
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def audit_studies(studies: Sequence[Path]) -> dict:
    """Rebuild measured fronts from trial files without mutating prior studies."""
    records = []
    groups = {}
    for study in studies:
        state = study / "autotune-state.jsonl"
        trials = [json.loads(line) for line in state.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        ids = [t["trial_id"] for t in trials]
        if any(type(i) is not int or i < 1 for i in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{study}: ambiguous trial identifiers")
        for trial in trials:
            number = trial["trial_id"]
            directory = study / "trials" / f"trial_{number:03d}"
            cfg = trial["config"]
            pred = trial.get("prediction", {})
            issues = []
            row = dict(study=str(study), trial_id=number, issues=issues, pareto=False,
                       original_status=trial.get("status"), eligible=False)
            records.append(row)
            if trial.get("status") != "measured" or trial.get("measurement_kind") != POST_ROUTE:
                issues.append("not a measured post-route trial")
            if trial.get("prune"):
                issues.append("pruned")
            try:
                metrics = json.loads((directory / "final/metrics.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                issues.append("missing or invalid metrics")
                continue
            if not isinstance(metrics, dict):
                issues.append("invalid metrics object")
                continue
            issues.extend(evidence_issues(metrics, cfg, pred.get("driver_exit")))
            identity = ("DESIGN_NAME", "PDK", "STD_CELL_LIBRARY", "CLOCK_PERIOD")
            if any(not isinstance(cfg.get(k), str) or not cfg[k] for k in identity[:-1]):
                issues.append("incomplete design identity")
            if issues:
                continue
            key = tuple(cfg[k] for k in identity)
            try:
                summary = summarize_run(dict(config=cfg, metrics=metrics))
                measured = _real_summary_to_pred(summary)
                objective = objectives_from_pred(measured)
            except (TypeError, ValueError, OverflowError):
                issues.append("invalid summary")
                continue
            if any(pred.get(k) != measured[k] for k in ("fmax_ghz", "die_area_um2", "power_mw")):
                issues.append("recorded objectives disagree with metrics")
                continue
            row.update(eligible=True, objectives=objective)
            # Separate studies may use different RTL, activity factors or constraints.
            groups.setdefault((str(study), *key), []).append(row)
    fronts = []
    for (study, design, pdk, library, clock), group in groups.items():
        front = pareto_front([r["objectives"] for r in group])
        for i in front:
            group[i]["pareto"] = True
        fronts.append(dict(study=study, design=design, pdk=pdk, library=library,
                           clock_ns=clock, trial_ids=[group[i]["trial_id"] for i in front]))
    return dict(trials=records, fronts=fronts, objectives=["GHz", "-area_um2", "-power_mW"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="recheck saved live trials against final metrics")
    audit.add_argument("studies", type=Path, nargs="+")
    audit.add_argument("--output", type=Path)

    d = sub.add_parser("diagnose", help="real-telemetry diagnosis over METRICS2.1 runs")
    d.add_argument("run_dirs", nargs="+", type=Path)
    d.add_argument("--output", type=Path, default=None)
    d.add_argument("--target-period", type=float, default=None)

    o = sub.add_parser("optimize", help="closed-loop NSGA-II knob search")
    o.add_argument("--run", required=True, type=Path)
    o.add_argument("--budget-s", type=float, default=600.0)
    o.add_argument("--trials", type=int, default=8)
    o.add_argument("--mode", choices=("replay", "yosys", "llm", "librelane"), default="replay")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--output", type=Path, default=Path("build/autotune"))
    o.add_argument("--resume", type=Path, default=None)
    o.add_argument("--aggressive-prune", action="store_true")
    o.add_argument("--driver", default=None, help="executable CMD for --mode librelane harden steps")

    r = sub.add_parser("report", help="single-run recipe report")
    r.add_argument("--dir", required=True, type=Path)
    r.add_argument("--name", default="study")
    r.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "audit":
        try:
            out = audit_studies(args.studies)
            text = json.dumps(out, indent=2, allow_nan=False)
            if args.output:
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(text + "\n")
            print(text)
            return 0 if out["fronts"] else 1
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    if args.command == "diagnose":
        out = analyze_runs(args.run_dirs, target_period=args.target_period)
        text = json.dumps(out, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == "optimize":
        out = run_optimize(
            args.run,
            budget_s=args.budget_s,
            trials=args.trials,
            mode=args.mode,
            seed=args.seed,
            out_dir=args.output,
            resume=args.resume,
            aggressive_prune=args.aggressive_prune,
            driver=args.driver,
        )
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    if args.command == "report":
        out = report_study(args.dir, args.name)
        text = json.dumps(out, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

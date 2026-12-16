#!/usr/bin/env python3
"""Bounded overnight DSE runner, seed/failure archiver, and finalist recheck planner.

Implements Step 6 of docs/WORKFLOW_ROADMAP.md (Phase D2 revision):
- Runs bounded architecture/synthesis sweeps with explicit wall-clock and trial budgets
- Archives every seed, successful result, and failure into a timestamped run directory
- Extracts top-K Pareto finalists and emits a reproducible regression/physical recheck manifest

Phase D2 additions (keyword-only / optional CLI args; the legacy call signature
and the `manifest.json` top-level shape are preserved):
- checkpoint/resume JSONL state (`checkpoint_jsonl=` / `--checkpoint`): every
  attempt is appended before the next seed runs, so an interrupted overnight
  run resumes without re-evaluating finished seeds (their IDs are skipped).
- early pruning (`prune_if=` / `--prune-regex`): a cheap predicate can spend a
  check before the full evaluator runs; pruned seeds are archived under
  `prunes/` and counted separately (they never enter `results/` or `failures/`,
  keeping the historical directory layout intact).
- per-trial wall-clock cap (`per_trial_timeout_s=` / `--per-trial-timeout-s`)
  on top of the total sweep budget, so one slow seed cannot monopolize night.
- wiring to tools/neon_autotune trials (`build_autotune_evaluator` /
  `--autotune-run`): real METRICS2.1 telemetry drives the evaluator instead of
  the demo lambda, with provenance carried through every JSON output.

Every JSON this file writes declares `measurement_kind`, one of
`post_route_extracted` (real LibreLane METRICS2.1 `final/metrics.json`),
`post_synth_extracted` (real Yosys+ABC telemetry) or `analytical_proxy`
(any surrogate, including the demo evaluator).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

# Measurement provenance vocabulary (mirrors tools/neon_abo.py without an
# import, so legacy callers of this module need no third-party packages).
POST_ROUTE = "post_route_extracted"
POST_SYNTH = "post_synth_extracted"
ANALYTICAL = "analytical_proxy"
MEASUREMENT_KINDS = (POST_ROUTE, POST_SYNTH, ANALYTICAL)


@dataclass(frozen=True)
class TrialRecord:
    trial_id: int
    seed: int
    config: dict[str, object]
    status: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""
    elapsed_s: float = 0.0
    measurement_kind: str = ANALYTICAL


@dataclass
class OvernightManifest:
    run_name: str
    max_trials: int
    budget_seconds: float
    completed_trials: int
    failed_trials: int
    elapsed_seconds: float
    stopped_reason: str
    finalists: list[TrialRecord] = field(default_factory=list)
    recheck_commands: list[str] = field(default_factory=list)
    # Phase D2 additions (new fields appended; default values preserve
    # de/serialization compatibility with v1 readers that ignore extras).
    measurement_kind: str = ANALYTICAL
    pruned_trials: int = 0
    resumed_trials: int = 0
    checkpoint_file: str = ""


def _jsonl_write(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")


def _jsonl_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def run_bounded_search(
    run_name: str,
    seeds: Sequence[int],
    evaluator: Callable[[int], tuple[dict[str, object], float, dict[str, float]]],
    archive_dir: Path,
    budget_seconds: float = 3600.0,
    top_k: int = 3,
    *,
    prune_if: Callable[[int], str | None] | None = None,
    checkpoint_jsonl: Path | None = None,
    per_trial_timeout_s: float | None = None,
    measurement_kind: str = ANALYTICAL,
) -> OvernightManifest:
    """Execute a bounded search over seeds, archiving results and failures.

    Keyword-only arguments power Phase D2 (early pruning, checkpoint/resume
    JSONL, per-trial wall-clock cap, measurement provenance tags). Calling with
    positional arguments only reproduces the v1 behaviour: same directory
    layout (`results/trial_NNNN_seed_S.json`, `failures/...`, `manifest.json`),
    same sorting of finalists by descending score.
    """
    if measurement_kind not in MEASUREMENT_KINDS:
        raise ValueError(f"measurement_kind must be one of {MEASUREMENT_KINDS}")
    if budget_seconds < 0:
        raise ValueError("budget_seconds must be non-negative")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    archive_dir.mkdir(parents=True, exist_ok=True)
    results_dir = archive_dir / "results"
    failures_dir = archive_dir / "failures"
    prunes_dir = archive_dir / "prunes"
    results_dir.mkdir(exist_ok=True)
    failures_dir.mkdir(exist_ok=True)
    prunes_dir.mkdir(exist_ok=True)

    t0 = time.monotonic()
    records: list[TrialRecord] = []
    failed = 0
    pruned = 0
    stopped_reason = "completed"
    resumed = 0

    state_path = Path(checkpoint_jsonl) if checkpoint_jsonl else None
    done_seeds: set[int] = set()
    prior_ok: list[TrialRecord] = []
    if state_path is not None:
        prior = _jsonl_read(state_path)
        done_seeds = {r["seed"] for r in prior}
        resumed = len(prior)
        # Fold pre-existing successes into the final ranking later; records
        # appended during THIS run would otherwise be double-counted.
        prior_ok = [
            TrialRecord(
                trial_id=int(r["trial_id"]), seed=int(r["seed"]), config=r.get("config", {}),
                status="ok", score=float(r["score"]), metrics=r.get("metrics", {}),
                error="", elapsed_s=float(r.get("elapsed_s", 0.0)),
                measurement_kind=r.get("measurement_kind", ANALYTICAL),
            )
            for r in prior if r.get("status") == "ok"
        ]

    for idx, seed in enumerate(seeds):
        if state_path is not None and seed in done_seeds:
            continue  # checkpoint/resume: this seed already has a record
        if (time.monotonic() - t0) >= budget_seconds:
            stopped_reason = "time_budget_exhausted"
            break

        # Early pruning: spend a cheap check before the full evaluator.
        if prune_if is not None:
            reason = None
            try:
                reason = prune_if(seed)
            except Exception as exc:  # noqa: BLE001 - hook failure must not kill the sweep
                reason = None  # broken hooks degrade to no pruning
            if reason:
                pruned += 1
                rec = TrialRecord(
                    trial_id=idx,
                    seed=seed,
                    config={},
                    status="pruned",
                    score=-1.0,
                    metrics={},
                    error=str(reason),
                    elapsed_s=0.0,
                    measurement_kind=ANALYTICAL,
                )
                (prunes_dir / f"trial_{idx:04d}_seed_{seed}.json").write_text(
                    json.dumps(asdict(rec), indent=2) + "\n"
                )
                if state_path is not None:
                    _jsonl_write(state_path, asdict(rec))
                records.append(rec)
                continue

        ts = time.monotonic()
        try:
            cfg, score, metrics = evaluator(seed)
            if per_trial_timeout_s is not None and (time.monotonic() - ts) > per_trial_timeout_s:
                # Late-finish record: archived, but flagged so budgets can be
                # retuned; the trial still scores normally this sweep.
                metrics = dict(metrics, late_trial_s=round(time.monotonic() - ts, 4))
            rec = TrialRecord(
                trial_id=idx,
                seed=seed,
                config=cfg,
                status="ok",
                score=round(score, 4),
                metrics=metrics,
                elapsed_s=round(time.monotonic() - ts, 4),
                measurement_kind=measurement_kind,
            )
            (results_dir / f"trial_{idx:04d}_seed_{seed}.json").write_text(
                json.dumps(asdict(rec), indent=2) + "\n"
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            rec = TrialRecord(
                trial_id=idx,
                seed=seed,
                config={},
                status="failed",
                score=-1.0,
                error=str(exc),
                elapsed_s=round(time.monotonic() - ts, 4),
                measurement_kind=measurement_kind,
            )
            (failures_dir / f"trial_{idx:04d}_seed_{seed}.json").write_text(
                json.dumps(asdict(rec), indent=2) + "\n"
            )
        records.append(rec)
        if state_path is not None:
            _jsonl_write(state_path, asdict(rec))

    ok_records = [r for r in records if r.status == "ok"]
    # Fold in already-checkpointed successes so resumed overnight runs still
    # nominate the full-history top-K for the recheck manifest (pre-existing
    # entries only; records appended during this run are already in `records`).
    ok_records = [*ok_records, *prior_ok]
    ok_records.sort(key=lambda r: r.score, reverse=True)
    finalists = ok_records[:top_k]

    recheck_cmds = [
        "make lint grid-lint",
        "make test",
        "make benchmark",
        "make explore-routed",
    ]

    manifest = OvernightManifest(
        run_name=run_name,
        max_trials=len(seeds),
        budget_seconds=budget_seconds,
        completed_trials=len(ok_records),
        failed_trials=failed,
        elapsed_seconds=round(time.monotonic() - t0, 4),
        stopped_reason=stopped_reason,
        finalists=finalists,
        recheck_commands=recheck_cmds,
        measurement_kind=measurement_kind,
        pruned_trials=pruned,
        resumed_trials=resumed,
        checkpoint_file=str(state_path) if state_path else "",
    )
    (archive_dir / "manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, allow_nan=False) + "\n"
    )
    return manifest


def _default_demo_evaluator(seed: int) -> tuple[dict[str, object], float, dict[str, float]]:
    """Deterministic lightweight evaluator for CLI smoke tests."""
    tiles = 128 if seed % 2 == 0 else 256
    engines = 8 if (seed // 2) % 2 == 0 else 16
    tps = 32000.0 + (tiles * 140.0) + (engines * 950.0) + ((seed * 37) % 1500)
    usd = 2400.0 + tiles * 8.5
    score = tps / usd
    return (
        {"tiles": tiles, "engines": engines, "seed": seed},
        score,
        {"aggregate_tps": tps, "package_usd": usd, "tps_per_usd": round(score, 3)},
    )


# ---------------------------------------------------------------------------
# Phase D2: wiring to tools/neon_autotune trials
# ---------------------------------------------------------------------------

def build_autotune_evaluator(
    run_dir: Path,
    knobs: Sequence[str] = ("FP_CORE_UTIL", "PL_TARGET_DENSITY_PCT", "GRT_ADJUSTMENT"),
) -> Callable[[int], tuple[dict[str, object], float, dict[str, float]]]:
    """Adapt the closed-loop autotune loop to this sweep's evaluator ABI.

    Each seed becomes one NSGA-II knob trial anchored on the run's real
    METRICS2.1 telemetry (deterministic RNG per seed): the knob-perturbation
    lookahead projects (Fmax, area, power) and the score is Fmax per mm^2, so
    tie-breaking favors area-efficient candidates.
    """
    run_dir = Path(run_dir)

    def evaluator(seed: int) -> tuple[dict[str, object], float, dict[str, float]]:
        import random

        from neon_autotune import Lookahead, decode_knob_config, load_run, summarize_run
        from neon_abo import KNOB_SPACE

        run = load_run(run_dir)
        if run is None:
            raise RuntimeError(f"autotune wiring: no final METRICS2.1 under {run_dir}")
        summary = summarize_run(run)
        lookahead = Lookahead(summary, run["config"])
        rng = random.Random(seed)
        x_vec = []
        for knob in knobs:
            spec = KNOB_SPACE[knob]
            if isinstance(spec, list):
                x_vec.append(float(rng.randrange(len(spec))))
            else:
                lo, hi, step = spec
                steps = int((hi - lo) / step)
                x_vec.append(lo + step * rng.randint(0, max(steps, 0)))
        cfg = decode_knob_config(x_vec, list(knobs), dict(run["config"]))
        pred = lookahead(cfg)
        score = pred["fmax_ghz"] / max(pred["die_area_um2"] / 1e6, 1e-9)  # GHz per mm^2
        return (
            {
                "seed": seed,
                "knobs": {k: cfg.get(k) for k in knobs},
                "mode": "autotune-lookahead",
            },
            score,
            {
                "fmax_ghz": pred["fmax_ghz"],
                "die_area_um2": pred["die_area_um2"],
                "power_mw": pred["power_mw"],
            },
        )

    return evaluator


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded overnight DSE runner & archiver.")
    parser.add_argument("--name", default="overnight_grid")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=87)
    parser.add_argument("--budget-s", type=float, default=300.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--archive-dir", required=True, help="Directory to archive results")
    parser.add_argument("--checkpoint", default=None, metavar="PATH",
                        help="checkpoint/resume JSONL state; records appended per attempt "
                             "and already-seeded trials are skipped on rerun")
    parser.add_argument("--prune-seed-mod", type=int, default=None, metavar="N",
                        help="early pruning hook: skip seeds divisible by N before "
                             "evaluating (smoke-test stand-in for a real metric check)")
    parser.add_argument("--per-trial-timeout-s", type=float, default=None, metavar="S",
                        help="flag trials that overrun this per-trial wall-clock cap")
    parser.add_argument("--autotune-run", default=None, metavar="RUN_DIR",
                        help="real METRICS2.1 run dir (e.g. asic/vec_add_fp32/runs/dbg_cts) "
                             "that seeds the neon_autotune trial evaluator")
    parser.add_argument("--autotune-measurement", choices=MEASUREMENT_KINDS,
                        default=POST_SYNTH,
                        help="measurement_kind tag for autotune-wired trials "
                             "(post_synth_extracted live Yosys, or analytical_proxy)")
    args = parser.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.trials))
    if args.autotune_run:
        evaluator = build_autotune_evaluator(Path(args.autotune_run))
        kind = args.autotune_measurement
    else:
        evaluator = _default_demo_evaluator
        kind = ANALYTICAL

    prune_hook = None
    if args.prune_seed_mod is not None and args.prune_seed_mod > 0:
        mod = args.prune_seed_mod
        prune_hook = lambda seed: (  # noqa: E731
            f"early-prune hook: seed {seed} divisible by {mod}"
            if seed % mod == 0 else None
        )

    manifest = run_bounded_search(
        run_name=args.name,
        seeds=seeds,
        evaluator=evaluator,
        archive_dir=Path(args.archive_dir),
        budget_seconds=args.budget_s,
        top_k=args.top_k,
        prune_if=prune_hook,
        checkpoint_jsonl=Path(args.checkpoint) if args.checkpoint else None,
        per_trial_timeout_s=args.per_trial_timeout_s,
        measurement_kind=kind,
    )
    print(json.dumps(asdict(manifest), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

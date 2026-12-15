#!/usr/bin/env python3
"""Bounded overnight DSE runner, seed/failure archiver, and finalist recheck planner.

Implements Step 6 of docs/WORKFLOW_ROADMAP.md:
- Runs bounded architecture/synthesis sweeps with explicit wall-clock and trial budgets
- Archives every seed, successful result, and failure into a timestamped run directory
- Extracts top-K Pareto finalists and emits a reproducible regression/physical recheck manifest
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence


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


def run_bounded_search(
    run_name: str,
    seeds: Sequence[int],
    evaluator: Callable[[int], tuple[dict[str, object], float, dict[str, float]]],
    archive_dir: Path,
    budget_seconds: float = 3600.0,
    top_k: int = 3,
) -> OvernightManifest:
    """Execute a bounded search over seeds, archiving results and failures."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    results_dir = archive_dir / "results"
    failures_dir = archive_dir / "failures"
    results_dir.mkdir(exist_ok=True)
    failures_dir.mkdir(exist_ok=True)

    t0 = time.monotonic()
    records: list[TrialRecord] = []
    failed = 0
    stopped_reason = "completed"

    for idx, seed in enumerate(seeds):
        if (time.monotonic() - t0) >= budget_seconds:
            stopped_reason = "time_budget_exhausted"
            break

        ts = time.monotonic()
        try:
            cfg, score, metrics = evaluator(seed)
            rec = TrialRecord(
                trial_id=idx,
                seed=seed,
                config=cfg,
                status="ok",
                score=round(score, 4),
                metrics=metrics,
                elapsed_s=round(time.monotonic() - ts, 4),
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
            )
            (failures_dir / f"trial_{idx:04d}_seed_{seed}.json").write_text(
                json.dumps(asdict(rec), indent=2) + "\n"
            )
        records.append(rec)

    ok_records = [r for r in records if r.status == "ok"]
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
    )
    (archive_dir / "manifest.json").write_text(json.dumps(asdict(manifest), indent=2) + "\n")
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded overnight DSE runner & archiver.")
    parser.add_argument("--name", default="overnight_grid")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=87)
    parser.add_argument("--budget-s", type=float, default=300.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--archive-dir", required=True, help="Directory to archive results")
    args = parser.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.trials))
    manifest = run_bounded_search(
        run_name=args.name,
        seeds=seeds,
        evaluator=_default_demo_evaluator,
        archive_dir=Path(args.archive_dir),
        budget_seconds=args.budget_s,
        top_k=args.top_k,
    )
    print(json.dumps(asdict(manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

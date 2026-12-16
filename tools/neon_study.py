"""Run a bounded, resumable Linux/WSL Optuna sweep and export all attempts.

Phase D2 additions (all opt-in; the historical `grid` behaviour is unchanged):
- ``--sampler pure-nsga2``: zero-dependency pure-Python NSGA-II driving
  ``study.ask()/tell()`` over the same ``design`` categorical space using
  non-dominated sorting + crowding distance (tools/neon_abo.py); honours
  ``--early-stop-freeze`` (stop after N consecutive non-improving attempts).
- ``--sampler nsga2``/``motpe``/``qehvi``: Optuna-native multi-objective
  samplers (NSGA-II / MOTPE / BoTorch qEHVI) when installed; error otherwise.
- Every emitted JSON document declares ``measurement_kind``. Study rows are
  Grid-model projections, so they carry ``"analytical_proxy"``; real METRICS2.1
  telemetry is tagged ``"post_route_extracted"`` by ``neon_autotune``.
- Reports carry a pure-Python hypervolume indicator and Pareto-front marks.

Optuna remains required for SQLite study storage, unchanged from v1.
"""
import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import optuna
from optuna.trial import TrialState

if __package__:
    from .study_grid import FIRST_SEED, Config, candidates, evaluate
    from .neon_abo import (ANALYTICAL, crowding_distance, hypervolume_indicator,
                           non_dominated_sort, pareto_front)
else:
    from study_grid import FIRST_SEED, Config, candidates, evaluate
    from neon_abo import (ANALYTICAL, crowding_distance, hypervolume_indicator,
                          non_dominated_sort, pareto_front)


class EvaluationError(Exception):
    """Record an evaluator failure without swallowing storage failures."""


SAMPLER_CHOICES = ("grid", "pure-nsga2", "nsga2", "motpe", "qehvi")
MEASUREMENT_KIND = ANALYTICAL  # Grid-model rows are projections, not silicon.


def _identity(config, seed, space):
    sources = ("neon_study.py", "study_grid.py", "grid_perf.py", "neon_cost.py", "perf_sim.py")
    hashes = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in sources}
    # SQLite user attributes round-trip tuples as JSON arrays.
    return json.loads(json.dumps(dict(config=asdict(config), seed=seed, space=space,
                                     optuna_version=optuna.__version__, source_sha256=hashes),
                                 allow_nan=False))


def _open_study(db, name, identity, sampler):
    storage = f"sqlite:///{db}"
    try:
        study = optuna.create_study(storage=storage, study_name=name, sampler=sampler,
                                    directions=["maximize", "minimize"])
        study.set_user_attr("identity", identity)
    except optuna.exceptions.DuplicatedStudyError:
        # Recover using a plain sampler. GridSampler stops an optimization on
        # its final trial, which is invalid outside Study.optimize().
        saved = optuna.load_study(storage=storage, study_name=name)
        if saved.user_attrs.get("identity") != identity:
            raise ValueError("resume mismatch in configuration, seed, source or Optuna version")
        for trial in saved.get_trials(states=(TrialState.RUNNING,)):
            saved.tell(trial.number, state=TrialState.FAIL)
        study = optuna.load_study(storage=storage, study_name=name, sampler=sampler)
    return study


def _annotate_pareto(rows):
    """Pure-Python NSGA-II bookkeeping over (aggregate_tps max, usd min)."""
    if not rows:
        return []
    objectives = [(float(r["aggregate_tps"]), -float(r["usd"])) for r in rows]
    front = pareto_front(objectives)
    for index, row in enumerate(rows):
        row["pareto"] = index in front
        row["measurement_kind"] = MEASUREMENT_KIND
    return front


def _report(study, identity, hv_ref=None):
    space = identity["space"]
    rows, history = [], []
    for trial in study.trials:
        index = trial.params.get("design")
        error = trial.user_attrs.get("error")
        if trial.state == TrialState.COMPLETE:
            rows.append(trial.user_attrs["result"])
        elif trial.state == TrialState.FAIL and not error:
            error = "interrupted"
        history.append(dict(number=trial.number, state=trial.state.name, error=error,
                            candidate=space[index] if index is not None else None))
    rows.sort(key=lambda row: (-row["aggregate_tps"], row["usd"], row["rtl"]["ENGINES"]))
    inputs = dict(identity["config"])
    streams = inputs["streams"]
    inputs.update(streams=streams[0] if len(streams) == 1 else None, stream_counts=streams)
    exhausted = len(history) == len(space)
    front = _annotate_pareto(rows)
    hypervolume = 0.0
    crowd = {}
    if rows:
        objectives = [(float(r["aggregate_tps"]), -float(r["usd"])) for r in rows]
        if hv_ref is not None:
            reference = [float(hv_ref[0]), -float(hv_ref[1])]
        else:
            # Nadir reference strictly below every observed point (usd > 0).
            reference = [0.0, -(max(r["usd"] for r in rows) + 1.0)]
        hypervolume = hypervolume_indicator(objectives, ref=reference)
        raw_crowd = crowding_distance([objectives[i] for i in front], list(range(len(front))))
        # Boundary points carry infinite crowding distance; export them as a
        # large finite sentinel so allow_nan=False output stays valid JSON.
        crowd = {str(k): (v if v != float("inf") else 1e30) for k, v in raw_crowd.items()}
    metadata = dict(name=study.study_name, seed=identity["seed"], space_size=len(space),
                    optuna_version=identity["optuna_version"], source_sha256=identity["source_sha256"],
                    attempted=len(history), completed=len(rows), history=history,
                    filtered=sum(h["state"] == "PRUNED" for h in history),
                    failed=sum(h["state"] == "FAIL" for h in history),
                    exhausted=exhausted, partial=not exhausted,
                    measurement_kind=MEASUREMENT_KIND,
                    hypervolume=hypervolume, pareto_size=len(front),
                    crowding={str(k): v for k, v in crowd.items()})
    return dict(kind="SRAM analytical projections", inputs=inputs, rank="aggregate_tps",
                first_seed=FIRST_SEED, winner_elaborated=False, measurement_kind=MEASUREMENT_KIND,
                results=rows, study=metadata)


def _make_sampler(args, space):
    indices = list(range(len(space))) if space else []
    if args.sampler == "grid":
        # A single categorical parameter enumerates legal tuples only. A Cartesian
        # product of the three dimensions would include unbalanced designs.
        return optuna.samplers.GridSampler({"design": indices}, seed=args.seed) if indices else None
    if args.sampler == "pure-nsga2":
        # ask()/tell() driver: GridSampler forbids manual tell() outside
        # optimize(); RandomSampler simply honours the single-choice
        # suggest_categorical() the driver passes, so proposal control stays
        # entirely with the pure-Python NSGA-II proposer below.
        return optuna.samplers.RandomSampler(seed=args.seed)
    if args.sampler == "nsga2":
        return optuna.samplers.NSGAIISampler(seed=args.seed)
    if args.sampler == "motpe":
        return optuna.samplers.MOTPESampler(seed=args.seed)
    if args.sampler == "qehvi":
        try:
            import botorch  # noqa: F401
        except ImportError:
            raise ValueError("qehvi sampler needs BoTorch: pip install botorch") from None
        return optuna.integration.BoTorchSampler(seed=args.seed)
    raise ValueError(f"unsupported sampler {args.sampler!r}")


def _objective(config, space, indices):
    def objective(trial):
        index = trial.suggest_categorical("design", indices)
        try:
            row = evaluate(config, space[index])
            if row is not None:
                json.dumps(row, allow_nan=False)
                values = row["aggregate_tps"], row["usd"]
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise EvaluationError from exc
        if row is None:
            raise optuna.TrialPruned()
        trial.set_user_attr("result", row)
        return values
    return objective


def _run_pure_nsga2(study, args, config, space, indices):
    """Drive additional trials through the pure-Python NSGA-II proposer.

    Zero third-party search dependencies: non-dominated sorting + crowding
    distance (tools/neon_abo.py) choose the next legal design tuple, which is
    recorded through ``optuna.trial.create_trial + study.add_trial`` with the
    *full* constant ``design`` distribution (keeping the distribution
    fingerprint static across trials), so ``_report`` and resume semantics of
    the grid path are untouched. Pruned (filtered) evaluations consume budget
    exactly as in v1.
    """
    distribution = optuna.distributions.CategoricalDistribution(tuple(indices))
    tried = {t.params["design"] for t in study.trials if "design" in t.params}
    remaining = [i for i in indices if i not in tried]
    quota = min(args.trials, len(remaining))
    objectives = [(t.user_attrs["result"]["aggregate_tps"], -t.user_attrs["result"]["usd"])
                  for t in study.trials
                  if t.state == TrialState.COMPLETE and "result" in t.user_attrs]
    stale = 0
    best_hv = 0.0

    def record(state, chosen, values, result=None, error=None):
        user_attrs = {}
        if result is not None:
            user_attrs["result"] = result
        if error is not None:
            user_attrs["error"] = error
        study.add_trial(optuna.trial.create_trial(
            values=values, params={"design": chosen},
            distributions={"design": distribution}, state=state,
            user_attrs=user_attrs,
        ))

    while quota > 0 and remaining:
        chosen = remaining[0]
        if objectives:
            fronts = non_dominated_sort(objectives)
            front = fronts[0]
            pts = [objectives[i] for i in front]
            crowd = crowding_distance(pts, list(range(len(pts))))
            # Crowding-distance exemplar: propose the untried design nearest
            # the least crowded front member to extend search into sparse
            # regions of the objective space (exploration tie-break).
            exemplar = min(range(len(pts)), key=lambda i: crowd[i])
            nearest = min(remaining, key=lambda i: abs(i - front[exemplar]))
            chosen = nearest
        remaining.remove(chosen)
        try:
            row = evaluate(config, space[chosen])
            if row is None:
                record(TrialState.PRUNED, chosen, values=None)
                quota -= 1
                continue
            json.dumps(row, allow_nan=False)
            record(TrialState.COMPLETE, chosen, values=(row["aggregate_tps"], row["usd"]),
                   result=row)
            objectives.append((row["aggregate_tps"], -row["usd"]))
        except Exception as exc:
            record(TrialState.FAIL, chosen, values=None,
                   error=f"{type(exc).__name__}: {exc}")
            quota -= 1
            continue
        quota -= 1
        if args.early_stop_freeze is not None and objectives:
            # Hypervolume progress monitor: stop after N stale attempts.
            hv = hypervolume_indicator(
                objectives, ref=[0.0, -max(-o[1] for o in objectives) - 1.0])
            if hv > best_hv:
                best_hv = hv
                stale = 0
            else:
                stale += 1
            if stale >= args.early_stop_freeze:
                break


def _run(args, config):
    space = candidates(config)
    identity = _identity(config, args.seed, space)
    indices = list(range(len(space)))
    sampler = _make_sampler(args, space)
    study = _open_study(args.db, args.name, identity, sampler)
    objective = _objective(config, space, indices)

    # A restarted GridSampler can repeat a point if asked past exhaustion.
    previous = len(study.trials)
    remaining = len(space) - previous
    try:
        if remaining > 0 and args.sampler == "pure-nsga2":
            _run_pure_nsga2(study, args, config, space, indices)
        elif remaining > 0:
            study.optimize(objective, n_trials=min(args.trials, remaining), catch=(EvaluationError,))
    finally:
        report = _report(study, identity,
                         hv_ref=(args.hv_ref_tps, args.hv_ref_usd)
                         if args.hv_ref_tps is not None else None)
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", dir=args.output.parent, encoding="utf-8", delete=False) as f:
                tmp = Path(f.name)
                json.dump(report, f, indent=2, allow_nan=False)
                f.write("\n")
            tmp.replace(args.output)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    summary = report["study"]
    return summary, any(h["state"] == "FAIL" for h in summary["history"][previous:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="SQLite study database")
    parser.add_argument("--output", type=Path, required=True, help="cumulative neonExplore JSON")
    parser.add_argument("--name", default="neon-grid")
    parser.add_argument("--trials", type=int, default=8, help="additional attempts this run")
    parser.add_argument("--seed", type=int, default=87, help="GridSampler shuffle seed")
    parser.add_argument("--context", type=int, default=Config.context)
    parser.add_argument("--ghz", type=float, default=Config.ghz)
    parser.add_argument("--seeds", type=int, default=Config.seeds)
    parser.add_argument("--streams", type=int, nargs="+", default=Config.streams)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--max-area", type=float)
    parser.add_argument("--min-tps", type=float, default=0.0)
    parser.add_argument("--scenario", choices=("low", "base", "high"), default="base")
    parser.add_argument("--sampler", choices=SAMPLER_CHOICES, default="grid",
                        help="grid (default, unchanged), pure-nsga2, or Optuna nsga2/motpe/qehvi")
    parser.add_argument("--early-stop-freeze", type=int, default=None, metavar="N",
                        help="pure-nsga2: stop after N consecutive non-improving attempts")
    parser.add_argument("--hv-ref-tps", type=float, default=None,
                        help="hypervolume reference point, throughput dimension")
    parser.add_argument("--hv-ref-usd", type=float, default=None,
                        help="hypervolume reference point, cost dimension")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        if args.trials < 1 or not 0 <= args.seed < 2**32 or not args.name.strip():
            raise ValueError("expected positive trials, unsigned 32-bit seed and nonempty name")
        if args.early_stop_freeze is not None and args.early_stop_freeze < 1:
            raise ValueError("early-stop-freeze must be a positive integer")
        if (args.hv_ref_tps is None) != (args.hv_ref_usd is None):
            raise ValueError("hv-ref-tps and hv-ref-usd must be given together")
        config = Config(context=args.context, ghz=args.ghz, seeds=args.seeds,
                        streams=tuple(args.streams), max_usd=args.max_usd, max_area=args.max_area,
                        minimum=args.min_tps, scenario=args.scenario)
        args.db, args.output = args.db.resolve(), args.output.resolve()
        if "?" in str(args.db):
            raise ValueError("SQLite path cannot contain '?'")
        for suffix in ("", "-journal", "-wal", "-shm", ".lock"):
            reserved = Path(str(args.db) + suffix)
            if args.output == reserved or (reserved.exists() and args.output.exists()
                                           and args.output.samefile(reserved)):
                raise ValueError("output must be distinct from the database and its sidecars")
        if args.output.is_dir():
            raise ValueError("output must be a file")
        args.db.parent.mkdir(parents=True, exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # A separate lock avoids conflicting with SQLite byte-range locks
        # on WSL-mounted Windows drives. Keep the inode between runs.
        with Path(str(args.db) + ".lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("study database is locked by another writer") from None
            summary, new_failures = _run(args, config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Resume with the same study configuration.\n")
    print("{name}: {attempted}/{space_size} attempted, {completed} completed, "
          "{filtered} filtered, {failed} failed".format(**summary))
    if new_failures:
        parser.exit(1, f"Evaluation failed. See trial history in {args.output}.\n")


if __name__ == "__main__":
    main()

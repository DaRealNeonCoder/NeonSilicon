"""Run a bounded, resumable Linux/WSL Optuna sweep and export all attempts."""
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
else:
    from study_grid import FIRST_SEED, Config, candidates, evaluate


class EvaluationError(Exception):
    """Record an evaluator failure without swallowing storage failures."""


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


def _report(study, identity):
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
    metadata = dict(name=study.study_name, seed=identity["seed"], space_size=len(space),
                    optuna_version=identity["optuna_version"], source_sha256=identity["source_sha256"],
                    attempted=len(history), completed=len(rows), history=history,
                    filtered=sum(h["state"] == "PRUNED" for h in history),
                    failed=sum(h["state"] == "FAIL" for h in history),
                    exhausted=exhausted, partial=not exhausted)
    return dict(kind="SRAM analytical projections", inputs=inputs, rank="aggregate_tps",
                first_seed=FIRST_SEED, winner_elaborated=False, results=rows, study=metadata)


def _run(args, config):
    space = candidates(config)
    identity = _identity(config, args.seed, space)
    # A single categorical parameter enumerates legal tuples only. A Cartesian
    # product of the three dimensions would include unbalanced designs.
    indices = list(range(len(space)))
    sampler = optuna.samplers.GridSampler({"design": indices}, seed=args.seed) if indices else None
    study = _open_study(args.db, args.name, identity, sampler)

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

    # A restarted GridSampler can repeat a point if asked past exhaustion.
    previous = len(study.trials)
    remaining = len(space) - previous
    try:
        if remaining > 0:
            study.optimize(objective, n_trials=min(args.trials, remaining), catch=(EvaluationError,))
    finally:
        report = _report(study, identity)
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
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        if args.trials < 1 or not 0 <= args.seed < 2**32 or not args.name.strip():
            raise ValueError("expected positive trials, unsigned 32-bit seed and nonempty name")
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

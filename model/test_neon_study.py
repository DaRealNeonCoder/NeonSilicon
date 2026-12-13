"""Exercise persisted Optuna studies against the standalone Grid models."""
import json
from statistics import mean
import subprocess
import sys

import pytest

optuna = pytest.importorskip("optuna")
fcntl = pytest.importorskip("fcntl")
from tools import grid_perf, neon_cost, neon_study
from tools.neon_frontier import analyze
from tools.study_grid import Config, candidates, evaluate


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Use real SQLite storage, invoking a fresh interpreter at resume boundaries."""
    def invoke(trials, *args, name="grid", fresh=False, exit_code=0):
        out = tmp_path / f"{name}.json"
        argv = [neon_study.__file__, "--db", str(tmp_path / "study.db"),
                "--name", name, "--output", str(out), "--trials", str(trials), *args]
        if fresh:
            subprocess.run([sys.executable, *argv], check=True, cwd=tmp_path)
        else:
            monkeypatch.setattr(sys, "argv", argv)
            if exit_code:
                with pytest.raises(SystemExit) as exc:
                    neon_study.main()
                assert exc.value.code == exit_code
                if exit_code == 2:
                    return
            else:
                neon_study.main()
        return json.loads(out.read_text(encoding="utf-8"))
    return invoke


def test_resume_exhaustion_and_frontier(run):
    args = ("--seed", "42", "--streams", "16", "32", "--seeds", "2")
    first = run(2, *args, fresh=True)
    assert first["study"]["attempted"] == len(first["results"]) == 2
    assert first["study"]["partial"] and not first["study"]["exhausted"]
    whole = run(20, *args, fresh=True)
    study = whole["study"]
    assert study["history"][:2] == first["study"]["history"]
    assert study["seed"] == 42 and whole["first_seed"] == 87
    assert study["completed"] == study["attempted"] == study["space_size"] == 8
    assert study["exhausted"] and not study["partial"]
    assert len(whole["results"]) == 8
    assert {(r["streams"], r["rtl"]["C"], r["rtl"]["ENGINES"]) for r in whole["results"]} == {
        (n, c, e) for n in (16, 32) for c in (2, 4) for e in (8, 16)
    }
    assert all(len(r["seed_tps"]) == 2 for r in whole["results"])
    assert run(1, *args)["study"]["history"] == study["history"]
    repeat = run(8, *args, name="independent")
    assert repeat["study"]["history"] == study["history"]
    annotated = analyze(whole, quiet=True)
    assert {r["streams"] for r in annotated["results"] if r["pareto"]} == {16, 32}


def test_resume_rejects_incompatible_inputs_and_path_collision(run, tmp_path):
    first = run(1)
    old_report = (tmp_path / "grid.json").read_bytes()
    for args in [("--ghz", "1.25"), ("--seed", "12"), ("--streams", "16"),
                 ("--max-usd", "5000"), ("--output", str(tmp_path / "study.db"))]:
        run(1, *args, exit_code=2)
        assert (tmp_path / "grid.json").read_bytes() == old_report
    resumed = run(1)["study"]
    assert resumed["history"][:1] == first["study"]["history"]
    assert resumed["attempted"] == 2


def test_interrupted_trial_recovery_respects_writer_lock(run, tmp_path):
    args = ("--streams", "16")
    run(1, *args)
    db = tmp_path / "study.db"
    designs = list(range(4))
    study = optuna.load_study(
        study_name="grid", storage=f"sqlite:///{db}",
        sampler=optuna.samplers.GridSampler({"design": designs}, seed=87),
    )
    # Simulate a worker that dies after selecting a design but before tell().
    study.ask().suggest_categorical("design", designs)
    with db.with_suffix(".db.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(1, *args, exit_code=2)
        assert study.trials[-1].state == optuna.trial.TrialState.RUNNING
    resumed = run(2, *args)["study"]
    assert resumed["failed"] == 1 and resumed["completed"] == 3
    assert resumed["history"][1]["state"] == "FAIL"
    assert resumed["history"][1]["error"] == "interrupted"
    assert len({tuple(t["candidate"]) for t in resumed["history"]}) == 4


def test_filtered_trials_use_budget_and_stay_excluded(run):
    args = ("--streams", "16", "--max-usd", "1")
    partial = run(2, *args)
    assert partial["results"] == [] and partial["study"]["filtered"] == 2
    whole = run(4, *args)
    assert whole["study"]["exhausted"] and whole["study"]["filtered"] == 4
    assert {t["state"] for t in whole["study"]["history"]} == {"PRUNED"}
    assert analyze(whole)["results"] == []


def test_failed_evaluation_is_recorded_and_resume_skips_it(run, monkeypatch):
    def fail(config, candidate):
        raise RuntimeError("injected failure")

    args = ("--streams", "16")
    with monkeypatch.context() as patch:
        patch.setattr(neon_study, "evaluate", fail)
        report = run(1, *args, exit_code=1)
    assert report["results"] == []
    resumed = run(4, *args)
    study = resumed["study"]
    assert study["failed"] == 1 and study["completed"] == 3
    assert study["history"][0]["state"] == "FAIL"
    assert "injected failure" in study["history"][0]["error"]
    assert len({tuple(t["candidate"]) for t in study["history"]}) == 4


def test_capacity_and_balanced_clusters():
    assert len(candidates(Config())) == 32
    assert set(candidates(Config(context=4096, streams=(62, 64, 66)))) == {
        (62, 2, 8), (62, 2, 16), (64, 2, 8), (64, 2, 16), (64, 4, 8), (64, 4, 16)
    }
    assert candidates(Config(context=4097, streams=(64,))) == []


def test_seed_rates_package_and_inclusive_limits():
    grid = grid_perf.Grid(ghz=1.25, clusters=4, engines=16, sram=True, fast_io=True)
    rates = [64 * 1.25e9 / grid_perf.schedule(64, 1024, grid, seed).cycles
             for seed in (87, 88, 89)]
    package = next(p for p in neon_cost.packages() if p.name == "Grid SRAM 256")
    area, cost = package.estimate(neon_cost.HIGH)
    limits = dict(context=1024, ghz=1.25, seeds=3, streams=(64,), scenario="high",
                  max_usd=cost, max_area=area, minimum=min(rates)/64)
    candidate = (64, 4, 16)
    row = evaluate(Config(**limits), candidate)
    assert row["seed_tps"] == pytest.approx(rates)
    assert row["aggregate_tps"] == pytest.approx(mean(rates))
    assert row["per_stream_tps"] == pytest.approx(mean(rates)/64)
    assert row["worst_stream_mean"] == pytest.approx(min(rates)/64)
    assert row["usd"] == cost and row["area_mm2"] == area
    assert row["peak_seed_watts"] is None
    assert row["rtl"] == dict(C=4, ENGINES=16, WIDTH=256, ALL_SRAM=1, KV_PAGES=4096)
    for change in [dict(max_area=area-1), dict(max_usd=cost-1), dict(minimum=mean(rates)/64)]:
        assert evaluate(Config(**(limits | change)), candidate) is None


@pytest.mark.parametrize("args", [
    ("--trials", "0"), ("--seeds", "0"), ("--ghz", "nan"), ("--streams", "3"),
    ("--streams", "16", "16"), ("--max-area", "inf"), ("--context", "32769"),
    ("--min-tps", "-1"), ("--max-usd", "-1"), ("--scenario", "invalid"),
])
def test_bad_cli_inputs(run, args):
    run(1, *args, exit_code=2)

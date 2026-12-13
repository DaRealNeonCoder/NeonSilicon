"""Regression checks using archived JSON and the dependency-free CLIs."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

import pytest

from tools.neon_compare import compare


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "docs/frontier-example.json"


@pytest.fixture
def sweep():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def set_rates(row, rates):
    row.update(seed_tps=rates, aggregate_tps=mean(rates),
               per_stream_tps=mean(rates)/row["streams"],
               worst_stream_mean=min(rates)/row["streams"],
               tps_per_usd=mean(rates)/row["usd"])


def test_archive_matches_by_hardware_and_concurrency(sweep):
    current = deepcopy(sweep)
    current["results"].reverse()
    result = compare(sweep, current)
    assert current["results"] == sweep["results"][::-1]
    assert result["passed"] and result["regressions"] == 0
    assert len(result["results"]) == 8
    for row in result["results"]:
        assert row["context"] == 2048 and row["ghz"] == 1.5
        assert row["baseline"] == row["current"]
        assert row["seed_delta_pct"] == [0] * 5
        assert row["delta_pct"] == row["usd_delta"] == 0


def test_seed_drop_hidden_by_improved_average(sweep):
    set_rates(sweep["results"][0], [100] * 5)
    current = deepcopy(sweep)
    current["results"][0]["usd"] += 50
    set_rates(current["results"][0], [100, 90, 120, 100, 100])
    report = compare(sweep, current, max_drop_pct=9.999)
    assert not report["passed"] and report["regressions"] == 1
    failure, = [r for r in report["results"] if r["regressed"]]
    assert failure["delta_pct"] == pytest.approx(2)
    assert failure["usd_delta"] == pytest.approx(50)
    assert failure["seed_delta_pct"] == pytest.approx([0, -10, 20, 0, 0])
    assert failure["regressed_seeds"] == [88]
    assert compare(sweep, current, max_drop_pct=10)["passed"]


@pytest.mark.parametrize("change", [
    lambda d: d["inputs"].update(context=1024),
    lambda d: d["inputs"].update(ghz=2),
    lambda d: d["inputs"].update(scenario="high"),
    lambda d: d.update(first_seed=88),
    lambda d: d.update(unplaced_asap7_ps={"grid_acc": 1000}),
    lambda d: d["results"].pop(),
    lambda d: d["results"][0]["rtl"].update(KV_PAGES=8192),
])
def test_rejects_mixed_workloads_and_designs(sweep, change):
    current = deepcopy(sweep)
    change(current)
    with pytest.raises(ValueError):
        compare(sweep, current)


@pytest.mark.parametrize("change", [
    lambda d: d["results"].append(deepcopy(d["results"][0])),
    lambda d: d["results"].clear(),
    lambda d: d["results"][0].update(streams=True),
    lambda d: d["results"][0].update(usd=float("nan")),
    lambda d: d["results"][0].update(per_stream_tps=42),
    lambda d: d["results"][0].update(worst_stream_mean=42),
    lambda d: d["results"][0].update(tps_per_usd=42),
    lambda d: d["results"][0].pop("seed_tps"),
    lambda d: d["results"][0]["seed_tps"].pop(),
    lambda d: d["results"][0].update(seed_tps=[0]*5),
    lambda d: d["results"][0]["rtl"].pop("ENGINES"),
])
def test_malformed_even_when_identical(sweep, change):
    change(sweep)
    with pytest.raises(ValueError):
        compare(sweep, sweep)


@pytest.mark.parametrize("limit", [-1, 101, float("nan"), float("inf")])
def test_invalid_threshold(sweep, limit):
    with pytest.raises(ValueError):
        compare(sweep, sweep, limit)


def test_benchmark_profiles():
    bolt = dict(context=2048, streams=1, ghz=1.5, memory="SRAM", kv="BF16",
                aggregate_tps=1000, per_stream_tps=1000)
    grid = dict(bolt, streams=64, kv="INT8", aggregate_tps=64000)
    bench = dict(profile="sram-projection-v1", revision="a"*40, dirty=False,
                 python="3.12", sha256={"grid_perf.py": "1"*64},
                 results={"neonBolt-16L": bolt, "neonGrid-128T-64S": grid})
    current = deepcopy(bench)
    current.update(revision="b"*40, dirty=True)
    changed = current["results"]["neonGrid-128T-64S"]
    changed.update(aggregate_tps=63936, per_stream_tps=999)
    result = compare(bench, current, max_drop_pct=0.1)
    assert result["passed"] and result["current"]["dirty"]
    assert result["baseline"]["revision"] == bench["revision"]
    assert compare(bench, current)["regressions"] == 1
    changed["kv"] = "BF16"
    with pytest.raises(ValueError):
        compare(bench, current)


@pytest.fixture
def study(sweep):
    history = [dict(number=i, state="COMPLETE", error=None,
                    candidate=[r["streams"], r["rtl"]["C"], r["rtl"]["ENGINES"]])
               for i, r in enumerate(sweep["results"])]
    sweep["inputs"]["stream_counts"] = [16, 128]
    sweep["study"] = dict(name="study", seed=42, attempted=8, completed=8,
                          failed=0, filtered=0, partial=False, exhausted=True,
                          history=history, space_size=8, optuna_version="4.8.0",
                          source_sha256={"grid_perf.py": "2"*64})
    return sweep


def test_study_requires_complete_successful_history(study):
    assert compare(study, study)["passed"]
    for change in [dict(partial=True, exhausted=False, space_size=12),
                   dict(failed=1, completed=7)]:
        invalid = deepcopy(study)
        invalid["study"].update(change)
        if change.get("failed"):
            invalid["study"]["history"][-1].update(state="FAIL", error="interrupted")
            invalid["results"].pop()
        with pytest.raises(ValueError):
            compare(invalid, invalid)


def test_filtered_study_checks_all_attempted_designs(study):
    history = study["study"]["history"]
    history[-1]["state"] = "PRUNED"
    study["study"].update(filtered=1, completed=7)
    study["results"].pop()
    assert compare(study, study)["passed"]
    different = deepcopy(study)
    different["study"]["history"][-1]["candidate"] = [32, 2, 16]
    with pytest.raises(ValueError):
        compare(study, different)
    history[-1]["candidate"] = history[0]["candidate"]
    with pytest.raises(ValueError):
        compare(study, study)


def run(script, *args, code=0):
    proc = subprocess.run([sys.executable, ROOT / "tools" / script, *args],
                          capture_output=True, text=True)
    assert proc.returncode == code, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr


def test_snapshot_cli_and_regression_exit_codes(tmp_path, sweep):
    snapshot = tmp_path / "out/grid.json"
    run("grid_snapshot.py", "--output", snapshot)
    current = json.loads(snapshot.read_text(encoding="utf-8"))
    assert current["python"] and {"revision", "dirty"} <= current.keys()
    assert current["sha256"]
    for path, digest in current["sha256"].items():
        assert digest == sha256((ROOT / "tools" / path).read_bytes()).hexdigest()
    assert len(current["results"]) == 8
    assert len(compare(sweep, current)["results"]) == 8
    output = tmp_path / "comparison.json"
    run("neon_compare.py", snapshot, snapshot, "--output", output)
    assert json.loads(output.read_text())["passed"]
    slower = tmp_path / "slow.json"
    set_rates(current["results"][0], [1] * 5)
    slower.write_text(json.dumps(current))
    run("neon_compare.py", snapshot, slower, "--output", output, code=1)
    assert json.loads(output.read_text())["regressions"] == 1
    old = output.read_bytes()
    run("neon_compare.py", snapshot, slower, "--max-drop-pct", "101", "--output", output, code=2)
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_bytes(b'{"results": [],' + snapshot.read_bytes().lstrip()[1:])
    run("neon_compare.py", snapshot, duplicate, "--output", output, code=2)
    assert output.read_bytes() == old
    for source in (snapshot, slower):
        raw = source.read_bytes()
        run("neon_compare.py", snapshot, slower, "--output", source, code=2)
        assert source.read_bytes() == raw


def test_snapshot_protects_checked_in_reference(tmp_path):
    # Test against a disposable checkout, keeping the real baseline read-only.
    for name in ["grid_snapshot", "grid_perf", "neon_cost", "perf_sim", "study_grid"]:
        dest = tmp_path / "tools" / f"{name}.py"
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "tools" / dest.name, dest)
    baseline = tmp_path / "docs/frontier-example.json"
    baseline.parent.mkdir()
    shutil.copyfile(EXAMPLE, baseline)
    run(tmp_path / "tools/grid_snapshot.py", "--output", baseline, code=2)
    assert baseline.read_bytes() == EXAMPLE.read_bytes()

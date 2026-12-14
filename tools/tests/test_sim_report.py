"""Offline simulation report tests. No compiler or simulator required."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.sim_report import prepare


CLI = Path(__file__).resolve().parents[1] / "sim_report.py"


@pytest.fixture
def report():
    def run(stage, seconds, hits, misses):
        return dict(stage=stage, wall_s=seconds, hits=hits, misses=misses,
                    bypasses=1, unique_keys=1, cache_bytes=8192,
                    summary=f"8 passed, 1 skipped in {seconds - 0.5}s")

    return dict(
        test="make test SIM=verilator", versions={"verilator": "5.055", "python": "3.11"},
        runs=[run("cold", 20, 0, 1), run("warm", 5, 1, 0)], warm_speedup=4,
        timings=[
            dict(module="tb.test_a", top="a", key="a" * 64, calls=1, bypass_reason=None,
                 cold_s=12, warm_s=2, saved_s=10),
            dict(module="tb.test_b", top="b", key=None, calls=1, bypass_reason="dependencies",
                 cold_s=1, warm_s=1.5, saved_s=-0.5),
        ],
    )


def invoke(directory, *args, code=0):
    result = subprocess.run([sys.executable, CLI, *args], cwd=directory,
                            capture_output=True, text=True)
    assert result.returncode == code, result.stderr
    assert "Traceback" not in result.stderr


def test_legacy_baseline_and_escaped_payload(tmp_path, report):
    unsafe = "</script><script>alert(123)</script>&"
    report["versions"]["verilator"] = unsafe
    report["timings"][0]["module"] = unsafe
    old = deepcopy(report)
    old.pop("timings")
    old["runs"][1].update(wall_s=10, summary="8 passed, 1 skipped in 9.5s")
    old["warm_speedup"] = 2
    source, baseline = tmp_path / "suite.json", tmp_path / "old.json"
    source.write_text(json.dumps(report))
    baseline.write_text(json.dumps(old))
    dest = tmp_path / "nested" / "review.html"
    invoke(tmp_path, source, "--baseline", baseline, "--output", dest)
    page = dest.read_text(encoding="utf-8")
    assert unsafe not in page
    payload = page.split('<script type="application/json" id="report">', 1)[1].split("</script>", 1)[0]
    assert not any(char in payload for char in "<>&")
    decoded = json.loads(payload)
    assert decoded["current"] == report and decoded["baseline"] == old
    assert decoded["warm_delta_pct"] == -50
    assert prepare(old)["warm_delta_pct"] is None


@pytest.mark.parametrize("change", ["tools", "keys", "skipped"])
def test_incompatible_baseline_hides_change(report, change):
    old = deepcopy(report)
    if change == "tools":
        old["versions"]["python"] = "3.12"
    elif change == "keys":
        old["timings"][0]["key"] = "b" * 64
    else:
        for run in old["runs"]:
            run["summary"] = "8 passed"
    data = prepare(report, old)
    assert data["warnings"] and data["warm_delta_pct"] is None


@pytest.mark.parametrize("change", [
    lambda d: d.update(test="single smoke test"),
    lambda d: d["runs"].pop(),
    lambda d: d["runs"][0].update(stage="warm"),
    lambda d: d["runs"][0].update(wall_s=float("nan")),
    lambda d: d["runs"][1].update(wall_s=0),
    lambda d: d["runs"][1].update(hits=True),
    lambda d: d["runs"][1].update(cache_bytes=-1),
    lambda d: d["runs"][1].update(summary="7 passed, 1 skipped"),
    lambda d: d.update(timings=[d["timings"][0]] * 2),
    lambda d: d["timings"][0].update(calls=2),
    lambda d: d["timings"][0].update(saved_s=11),
    lambda d: d["timings"][0].update(warm_s=-1),
])
def test_rejects_malformed_suite(report, change):
    change(report)
    with pytest.raises(ValueError):
        prepare(report)


@pytest.mark.parametrize("summary", ["1 failed, 8 passed", "8 passed, 1 error"])
def test_rejects_failed_runs_even_when_both_counts_match(report, summary):
    for run in report["runs"]:
        run["summary"] = summary
    with pytest.raises(ValueError):
        prepare(report)


def test_changed_legacy_coverage_hides_change(report):
    old = deepcopy(report)
    old.pop("timings")
    for run in old["runs"]:
        run["bypasses"] += 1
    data = prepare(report, old)
    assert data["warnings"] and data["warm_delta_pct"] is None


def test_cli_preserves_input_baseline_and_prior_output(tmp_path, report):
    # Give both inputs an allowed output extension to exercise the same-file guard.
    source, baseline = tmp_path / "current.html", tmp_path / "prior.html"
    raw = json.dumps(report).encode()
    for path in (source, baseline):
        path.write_bytes(raw)
    for path in (source, baseline, tmp_path / "bad.txt"):
        invoke(tmp_path, source, "--baseline", baseline, "--output", path, code=2)
    assert source.read_bytes() == baseline.read_bytes() == raw
    assert not (tmp_path / "bad.txt").exists()
    bad = tmp_path / "broken.json"
    bad.write_text("{")
    invoke(tmp_path, bad, "--output", source, code=2)
    assert source.read_bytes() == raw

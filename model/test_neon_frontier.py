"""Check frontier reports without running a hardware projection sweep."""

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("optuna")
from tools.neon_frontier import analyze


@pytest.fixture
def report():
    def row(streams, rate, cost, engines=8):
        return dict(streams=streams, aggregate_tps=rate, per_stream_tps=rate / streams,
                    usd=cost, seed_tps=[rate], peak_seed_watts=None, tiles=128,
                    rtl=dict(C=2, ENGINES=engines, WIDTH=256, ALL_SRAM=1, KV_PAGES=8192))

    return dict(kind="SRAM analytical projections", first_seed=87, rank="aggregate_tps",
                inputs=dict(context=2048, ghz=1.5, scenario="base", seeds=1),
                winner_elaborated=False, results=[
                    row(64, 9000, 800),       # Would dominate every 32-stream design.
                    row(32, 8000, 1400),      # Faster and more expensive.
                    row(32, 7000, 1100),      # Same throughput, higher cost.
                    row(32, 7000, 1000),
                    row(32, 7000, 1000, 16),  # Both tied designs survive.
                    row(32, 6500, 1000),      # Same cost, lower throughput.
                    row(32, 6000, 1200),      # Strictly dominated.
                ])


def test_frontiers_preserve_rank_metadata_and_ties(report):
    original = deepcopy(report)
    result = analyze(report)
    assert report == original
    flags = [True, True, False, True, True, False, False]
    for row, flag in zip(result["results"], flags, strict=True):
        assert row["pareto"] is flag
    assert result == dict(original, results=[
        dict(row, pareto=flag) for row, flag in zip(original["results"], flags)
    ])


def test_no_feasible_designs(report):
    report["results"] = []
    assert analyze(report) == report


@pytest.mark.parametrize("change", [
    {"kind": "RTL measurements"}, {"results": {}}, {"results": [None]},
    {"inputs": {}}, {"inputs": {"context": 2048, "ghz": 0}},
    {"inputs": {"context": 1.5, "ghz": 1.5}},
    {"inputs": {"context": 2048, "ghz": 1.5, "streams": 64}},
])
def test_malformed_report(report, change):
    with pytest.raises(ValueError):
        analyze(dict(report, **change))


@pytest.mark.parametrize("key,value", [
    ("streams", True), ("streams", 0), ("streams", 1.5),
    ("aggregate_tps", float("nan")), ("aggregate_tps", -1), ("aggregate_tps", "8000"),
    ("usd", float("inf")), ("usd", None), ("usd", 0),
])
def test_invalid_candidate(report, key, value):
    report["results"][-1][key] = value
    with pytest.raises(ValueError):
        analyze(report)


def test_cli_provenance_and_safe_html(tmp_path, report):
    report["note"] = "</script><script>alert(1)</script> & <tag>"
    source = tmp_path / "explore.json"
    raw = (json.dumps(report, indent=2) + "\n").encode()
    source.write_bytes(raw)
    output = tmp_path / "frontier.json"
    html = tmp_path / "frontier.html"
    script = Path(__file__).resolve().parents[1] / "tools" / "neon_frontier.py"
    subprocess.run([sys.executable, script, source, "--output", output, "--html", html],
                   check=True)
    assert source.read_bytes() == raw
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result == dict(analyze(report), source_sha256=hashlib.sha256(raw).hexdigest())
    page = html.read_text(encoding="utf-8")
    assert report["note"] not in page
    embedded = page.split('<script type="application/json" id="report">', 1)[1]
    assert json.loads(embedded.split("</script>", 1)[0]) == result


def test_cli_rejects_source_as_output(tmp_path, report):
    source = tmp_path / "explore.json"
    raw = json.dumps(report).encode()
    source.write_bytes(raw)
    script = Path(__file__).resolve().parents[1] / "tools" / "neon_frontier.py"
    result = subprocess.run([sys.executable, script, source, "--output", source],
                            capture_output=True, text=True)
    assert result.returncode == 2 and "distinct" in result.stderr
    assert source.read_bytes() == raw

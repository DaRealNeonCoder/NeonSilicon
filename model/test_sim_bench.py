"""Exercise suite accounting without compiling any RTL."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import bench_sim_cache as bench


def event(key, seconds, status="miss", **extra):
    return dict(top="tile", key=key, elapsed_s=seconds, status=status, **extra)


def simulate(tmp_path, monkeypatch, cold, warm, warm_summary="4 passed, 1 skipped"):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "_versions", lambda *args: {})
    runs = iter([(cold, "4 passed, 1 skipped"), (warm, warm_summary)])

    def fake_make(cmd, *, env, stdout, **kwargs):
        events, counts = next(runs)
        Path(env["NEON_CACHE_TRACE"]).write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        print(f"{counts} in 0.01s", file=stdout)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", fake_make)
    return bench.measure_suite(tmp_path)


def test_suite_repeated_keys_and_bypasses(tmp_path, monkeypatch, capsys):
    bypass = event(None, 4, "bypass", bypass_reason="unsupported flags", module="tb.test_tile")
    cold = [event("a", 10), event("a", 1, "hit"), event("b", 3), bypass]
    warm = [bypass, event("b", 1, "hit"), event("a", 1, "hit"), event("a", 0.5, "hit")]
    report = simulate(tmp_path, monkeypatch, cold, warm)
    rows = report["timings"]
    assert [row["key"] for row in rows] == [None, "a", "b"]
    assert rows[0]["bypass_reason"] == "unsupported flags"
    assert rows[1]["calls"] == 2 and rows[1]["saved_s"] == 9.5
    assert rows[1]["warm_s"] == 1.5
    assert report["runs"][0]["unique_keys"] == 2
    assert report["runs"][1]["simulations"] == warm
    assert report["runs"][1]["pytest_counts"] == {"passed": 4, "skipped": 1}
    output = capsys.readouterr().out
    assert output.index("unsupported flags") < output.index("tile [a]")
    assert "Most time saved\n  tile [a]" in output


@pytest.mark.parametrize("summary", ["4 passed", "3 passed, 1 skipped"])
def test_suite_different_counts(tmp_path, monkeypatch, summary):
    with pytest.raises(RuntimeError, match="pytest counts"):
        simulate(tmp_path, monkeypatch, [event("a", 1)], [event("a", 1, "hit")], summary)


@pytest.mark.parametrize("change", [
    [event("a", 1, "hit")],
    [event("a", 1, "hit"), event(None, 1, "bypass", module="other")],
    [event("b", 1, "hit"), event(None, 1, "bypass")],
    [event("a", 1, "hit"), event("a", 1, "hit"), event(None, 1, "bypass")],
])
def test_suite_different_coverage(change):
    cold = bench._profile([event("a", 1), event(None, 1, "bypass")], "cold")
    with pytest.raises(RuntimeError, match="coverage"):
        bench._timings(cold, bench._profile(change, "warm"))


@pytest.mark.parametrize("events,stage", [
    ([event("a", 1), event("a", 2), event("b", 3, "hit")], "cold"),
    ([event("a", 1)], "warm"),
    ([event(None, 1, "bypass")], "cold"),
    ([event("a", float("nan"))], "cold"),
    ([event("a", -1)], "cold"),
])
def test_suite_rejects_bad_trace(events, stage):
    with pytest.raises(RuntimeError):
        bench._profile(events, stage)

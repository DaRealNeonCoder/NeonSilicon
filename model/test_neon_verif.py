"""Unit and integration tests for the Phase B4 coverage closure pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tb import grid_sim
from tools import neon_verif
from tools.sim_report import prepare


SAMPLE_INFO = """\
TN:verilator_coverage
SF:/repo/rtl/alpha.sv
DA:10,5
DA:11,0
DA:12,0
DA:13,0
DA:15,2
DA:20,0
BRDA:10,0,sig_a:0->1,5
BRDA:10,0,sig_a:1->0,0
BRDA:15,0,if,2
BRDA:15,0,else,-
BRDA:20,0,user:cp_overflow,0
BRDA:21,0,user:cp_underflow,4
LF:6
LH:2
end_of_record
SF:/repo/rtl/beta.sv
DA:4,100
DA:5,50
BRDA:4,0,clk:0->1,100
BRDA:4,0,clk:1->0,100
LF:2
LH:2
end_of_record
"""


def test_compress_line_ranges():
    assert neon_verif.compress_line_ranges([]) == []
    assert neon_verif.compress_line_ranges([7]) == ["7"]
    assert neon_verif.compress_line_ranges([11, 12, 13, 20, 12, 5, 6]) == ["5-6", "11-13", "20"]


def test_parse_lcov_info_and_hole_detection():
    records = neon_verif.parse_lcov_info(SAMPLE_INFO, repo_root=Path("/repo"))
    assert len(records) == 2
    summary = neon_verif.build_coverage_summary(records, inputs=["a.dat", "b.dat"])

    assert summary["measurement_kind"] == "rtl_coverage"
    assert summary["totals"]["line"] == {"hit": 4, "total": 8, "pct": 50.0}
    assert summary["totals"]["branch"] == {"hit": 1, "total": 2, "pct": 50.0}
    assert summary["totals"]["toggle"] == {"hit": 3, "total": 4, "pct": 75.0}
    assert summary["totals"]["user"] == {"hit": 1, "total": 2, "pct": 50.0}

    alpha = next(m for m in summary["modules"] if m["module"] == "alpha")
    assert alpha["file"] == "rtl/alpha.sv"
    assert alpha["uncovered_lines"] == [11, 12, 13, 20]
    assert alpha["uncovered_line_ranges"] == ["11-13", "20"]
    assert alpha["uncovered_toggles"] == [{"line": 10, "signal": "sig_a:1->0"}]
    assert alpha["uncovered_branches"] == [{"line": 15, "label": "else"}]
    assert alpha["uncovered_user"] == [{"line": 20, "label": "user:cp_overflow"}]
    assert alpha["line_hits"] == {"10": 5, "11": 0, "12": 0, "13": 0, "15": 2, "20": 0}

    # Lowest coverage module must be ranked first.
    lowest = summary["holes"]["lowest_coverage_modules"]
    assert [m["module"] for m in lowest] == ["alpha", "beta"]
    assert summary["holes"]["uncovered_lines"][0]["ranges"] == ["11-13", "20"]
    assert summary["holes"]["uncovered_toggles"] == [
        {"module": "alpha", "file": "rtl/alpha.sv", "line": 10, "signal": "sig_a:1->0"}
    ]
    assert summary["holes"]["uncovered_branches"] == [
        {"module": "alpha", "file": "rtl/alpha.sv", "line": 15, "label": "else"}
    ]
    assert summary["holes"]["uncovered_user"] == [
        {"module": "alpha", "file": "rtl/alpha.sv", "line": 20, "label": "user:cp_overflow"}
    ]
    assert summary["gates"]["status"] == "NOT_CONFIGURED"


def test_parse_verilator_dat_enriches_module_and_user_coverpoints():
    dat_text = "\n".join([
        "# SystemC::Coverage-3",
        "C '\x01f\x02/repo/rtl/alpha.sv\x01l\x0225\x01t\x02user\x01page\x02v_user/my_alpha\x01o\x02cp_full\x01h\x02top.my_alpha' 3",
        "C '\x01f\x02/repo/rtl/alpha.sv\x01l\x0226\x01t\x02user\x01page\x02v_user/my_alpha\x01o\x02cp_err\x01h\x02top.my_alpha' 0",
    ])
    dat_map = neon_verif.parse_verilator_dat(dat_text, repo_root=Path("/repo"))
    assert "rtl/alpha.sv" in dat_map
    assert dat_map["rtl/alpha.sv"]["module"] == "my_alpha"
    assert len(dat_map["rtl/alpha.sv"]["users"]) == 2

    info_no_user = "SF:/repo/rtl/alpha.sv\nDA:10,5\nend_of_record\n"
    lcov = neon_verif.parse_lcov_info(info_no_user, repo_root=Path("/repo"))
    summary = neon_verif.build_coverage_summary(lcov, dat_records=dat_map)
    assert summary["modules"][0]["module"] == "my_alpha"
    assert summary["totals"]["user"] == {"hit": 1, "total": 2, "pct": 50.0}
    assert summary["holes"]["uncovered_user"] == [
        {"module": "my_alpha", "file": "rtl/alpha.sv", "line": 26, "label": "cp_err"}
    ]


def test_coverage_gates_pass_fail_and_zero_points():
    records = neon_verif.parse_lcov_info(SAMPLE_INFO, repo_root=Path("/repo"))

    passed = neon_verif.build_coverage_summary(records, min_line_pct=50.0, min_toggle_pct=70.0)
    assert passed["gates"]["status"] == "PASS"
    assert passed["gates"]["failures"] == []

    failed = neon_verif.build_coverage_summary(records, min_line_pct=80.0, min_toggle_pct=90.0)
    assert failed["gates"]["status"] == "FAIL"
    assert len(failed["gates"]["failures"]) == 2

    # Gate on a metric with 0 points must FAIL (never falsely PASS on missing evidence).
    no_branch = neon_verif.parse_lcov_info("SF:/repo/rtl/b.sv\nDA:1,5\nend_of_record\n", repo_root=Path("/repo"))
    missing = neon_verif.build_coverage_summary(no_branch, min_branch_pct=50.0)
    assert missing["gates"]["status"] == "FAIL"
    assert "0 points" in missing["gates"]["failures"][0]


def test_merge_coverage_invokes_verilator_coverage(tmp_path, monkeypatch):
    d1, d2 = tmp_path / "one.dat", tmp_path / "two.dat"
    d1.write_text("# SystemC::Coverage-3\n")
    d2.write_text("# SystemC::Coverage-3\n")
    merged_dat = tmp_path / "out" / "merged.dat"
    merged_info = tmp_path / "out" / "merged.info"
    seen = []

    def fake_run(cmd, capture_output, text):
        seen.append(cmd)
        merged_dat.write_text("# SystemC::Coverage-3\n")
        merged_info.write_text(SAMPLE_INFO)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(neon_verif.subprocess, "run", fake_run)
    got_dat, got_info = neon_verif.merge_coverage([d1, d2], merged_dat, merged_info)
    assert got_dat == merged_dat and got_info == merged_info
    assert seen[0][:5] == ["verilator_coverage", "--write", str(merged_dat), "--write-info", str(merged_info)]
    assert seen[0][5:] == [str(d1), str(d2)]

    with pytest.raises(ValueError):
        neon_verif.merge_coverage([], merged_dat, merged_info)
    with pytest.raises(FileNotFoundError):
        neon_verif.merge_coverage([tmp_path / "missing.dat"], merged_dat, merged_info)


def test_neon_verif_cli_info_mode_and_gate_exit_code(tmp_path):
    info_path = tmp_path / "merged.info"
    info_path.write_text(SAMPLE_INFO, encoding="utf-8")
    out_json = tmp_path / "coverage_summary.json"

    rc = neon_verif.main([
        "--info", str(info_path),
        "--repo-root", "/repo",
        "--output", str(out_json),
        "--min-line-pct", "50",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["measurement_kind"] == "rtl_coverage"
    assert payload["gates"]["status"] == "PASS"

    rc_fail = neon_verif.main([
        "--info", str(info_path),
        "--repo-root", "/repo",
        "--output", str(out_json),
        "--min-line-pct", "95",
    ])
    assert rc_fail == 1
    payload_fail = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload_fail["gates"]["status"] == "FAIL"


def _sample_timing_report():
    def run(stage, seconds, hits, misses):
        return dict(stage=stage, wall_s=seconds, hits=hits, misses=misses,
                    bypasses=0, unique_keys=1, cache_bytes=4096,
                    summary=f"2 passed in {seconds - 0.1}s")

    return dict(
        test="make test SIM=verilator",
        versions={"verilator": "5.055", "python": "3.11"},
        runs=[run("cold", 10.0, 0, 1), run("warm", 2.0, 1, 0)],
        warm_speedup=5.0,
        timings=[
            dict(module="tb.test_a", top="a", key="a" * 64, calls=1, bypass_reason=None,
                 cold_s=9.0, warm_s=1.0, saved_s=8.0),
        ],
    )


def test_sim_report_coverage_integration(tmp_path):
    records = neon_verif.parse_lcov_info(SAMPLE_INFO, repo_root=Path("/repo"))
    cov = neon_verif.build_coverage_summary(records, min_line_pct=50.0)
    timing = _sample_timing_report()

    # Combined timing + coverage via prepare()
    combined = prepare(timing, coverage=cov)
    assert combined["coverage"]["measurement_kind"] == "rtl_coverage"
    assert combined["current"] == timing

    # Coverage-only via prepare()
    cov_only = prepare(None, coverage=cov)
    assert cov_only["current"] is None
    assert cov_only["coverage"]["totals"]["line"]["pct"] == 50.0

    # Reject wrong measurement_kind
    bad_cov = dict(cov, measurement_kind="analytical_proxy")
    with pytest.raises(ValueError, match="rtl_coverage"):
        prepare(timing, coverage=bad_cov)

    # CLI renders both combined and coverage-only HTML reports cleanly
    cli = Path(__file__).resolve().parents[1] / "tools" / "sim_report.py"
    suite_json = tmp_path / "sim-suite.json"
    cov_json = tmp_path / "coverage_summary.json"
    suite_json.write_text(json.dumps(timing), encoding="utf-8")
    cov_json.write_text(json.dumps(cov), encoding="utf-8")

    out_combined = tmp_path / "combined.html"
    res = subprocess.run(
        [sys.executable, str(cli), str(suite_json), "--coverage", str(cov_json), "--output", str(out_combined)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    html = out_combined.read_text(encoding="utf-8")
    payload = json.loads(html.split('<script type="application/json" id="report">', 1)[1].split("</script>", 1)[0])
    assert payload["coverage"]["measurement_kind"] == "rtl_coverage"
    assert "coverage-root" in html and "heatmap" in html

    out_cov_only = tmp_path / "cov_only.html"
    res2 = subprocess.run(
        [sys.executable, str(cli), "--coverage", str(cov_json), "--output", str(out_cov_only)],
        capture_output=True, text=True,
    )
    assert res2.returncode == 0, res2.stderr
    html2 = out_cov_only.read_text(encoding="utf-8")
    payload2 = json.loads(html2.split('<script type="application/json" id="report">', 1)[1].split("</script>", 1)[0])
    assert payload2["current"] is None
    assert payload2["coverage"]["totals"]["toggle"]["pct"] == 75.0


def test_grid_sim_coverage_env_cache_key_and_collection(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    trace = tmp_path / "trace.jsonl"
    cov_dir = tmp_path / "cov_raw"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("NEON_CACHE_TRACE", str(trace))
    monkeypatch.setenv("NEON_CACHE", "1")
    monkeypatch.setenv("NEON_COVERAGE_DIR", str(cov_dir))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("COVERAGE", raising=False)

    monkeypatch.setattr(
        grid_sim.subprocess,
        "check_output",
        lambda argv, **kw: "Verilator v5" if argv == ["verilator", "--version"] else b"",
    )
    source = tmp_path / "unit.sv"
    source.write_text("module unit; endmodule\n")
    work = tmp_path / "work"
    work.mkdir()

    builds = []
    seen_test_env_cov = []

    def build(*, sources, build_dir, hdl_toplevel, **kwargs):
        builds.append(kwargs)
        binary = build_dir / hdl_toplevel
        binary.write_text(f"bin-{len(builds)}")
        binary.chmod(0o755)

    def test(*, build_dir, hdl_toplevel, **kwargs):
        seen_test_env_cov.append(os.getenv("COVERAGE"))
        if any("--coverage-line" in b.get("build_args", ()) for b in builds):
            (build_dir / "coverage.dat").write_text("# SystemC::Coverage-3\n")

    monkeypatch.setattr(grid_sim, "get_runner", lambda name: SimpleNamespace(build=build, test=test))

    # 1. Baseline non-coverage build
    grid_sim.run_sim(work, "tb.test_unit", "unit", [source])
    # 2. Coverage enabled via COVERAGE=1 env -> distinct cache key, flags added, COVERAGE suppressed in child
    monkeypatch.setenv("COVERAGE", "1")
    grid_sim.run_sim(work, "tb.test_unit", "unit", [source])
    assert os.getenv("COVERAGE") == "1"  # restored after runner.test
    # 3. Repeated coverage run via kwarg (env unset) -> cache HIT on instrumented binary!
    monkeypatch.delenv("COVERAGE", raising=False)
    grid_sim.run_sim(work, "tb.test_unit", "unit", [source], coverage=True)

    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [e["status"] for e in events] == ["miss", "miss", "hit"]
    assert events[0]["key"] != events[1]["key"]
    assert events[1]["key"] == events[2]["key"]
    assert len(builds) == 2
    assert "--coverage-line" not in builds[0].get("build_args", ())
    for flag in ("--coverage-line", "--coverage-toggle", "--coverage-user"):
        assert flag in builds[1]["build_args"]
    # Child test env must never see COVERAGE=1 (avoids cocotb python coverage.py crash)
    assert seen_test_env_cov == [None, None, None]
    # Both coverage runs collected distinct .dat files in NEON_COVERAGE_DIR
    collected = sorted(cov_dir.glob("*.dat"))
    assert len(collected) == 2
    assert all(p.name.startswith("unit__tb.test_unit__run-") for p in collected)

import os
from tools.neon_flow_log import inspect_log


def test_nested_failure(tmp_path):
    log = tmp_path / "gemm.log"
    log.write_bytes(b"x" * 5000 + b"\nABC: Killed\nERROR: ABC: execution of script "
                    b'"abc.script" failed:\nreturn code 137 (errno=38).\n')
    marker = log.with_suffix(".exit")
    marker.write_text("2\n")
    row = inspect_log(log, 256)
    assert row["truncated"]
    assert (row["state"], row["driver_exit"]) == ("failed", 2)
    assert (row["diagnostic"], row["abc_exit"]) == ("abc_killed", 137)
    marker.write_text("0")
    assert inspect_log(log)["state"] == "conflicting_evidence"
    os.utime(marker, (1, 1))
    assert inspect_log(log)["state"] == "unknown"


def test_no_false_failure(tmp_path):
    log = tmp_path / "gemm.log"
    log.write_text("ABC: Error: The network is combinational.\n")
    assert inspect_log(log)["state"] == "unknown"
    log.with_suffix(".exit").write_text("0")
    assert inspect_log(log)["diagnostic"] is None
    assert inspect_log(log)["state"] == "exited_zero"


def test_stage_snapshot_partial_write_and_numeric_order(tmp_path):
    from tools.neon_flow_log import stage_snapshot
    for name in ("9-synthesis", "10-floorplan", "11-placement", "12-cts", "final"):
        (tmp_path / name).mkdir()
    (tmp_path / "9-synthesis/state_out.json").write_text(
        '{"metrics":{"design__instance__count":19}}')
    (tmp_path / "10-floorplan/state_out.json").write_text(
        '{"metrics":{"timing__hold__ws":-0.11,"design__max_slew_violation__count":0}}')
    (tmp_path / "11-placement/state_out.json").write_text('{"metrics":')
    report = stage_snapshot(tmp_path)
    assert report["latest_step"] == "12-cts"
    assert report["last_completed"] == "10-floorplan"
    assert report["unreadable"] == ["11-placement"]
    assert report["metrics"] == {"timing__hold__ws": -0.11, "design__max_slew_violation__count": 0}
    assert not report["benchmark_verified"]


def test_stage_snapshot_no_state(tmp_path):
    from tools.neon_flow_log import stage_snapshot
    (tmp_path / "01-start").mkdir()
    report = stage_snapshot(tmp_path)
    assert report["last_completed"] is None
    assert report["metrics"] == {}

def test_buffer_progress_is_local_to_one_table(tmp_path):
    log = tmp_path / "gemm.log"
    header = ("Iter | Area | Removed | Inserted | Pins\n"
              "     |      | Buffers | Buffers | Remaining\n-------\n")
    log.write_text(header + "0 | +0.0% | 0 | 0 | 799182\n"
                   "559300 | +13.6% | 1520 | 152791 | 239882\n"
                   "639200 | +15.1% | 1520 | 169834 | 15")
    assert inspect_log(log)["last_buffer_progress"] == dict(
        iteration=559300, area_change_pct=13.6, removed=1520,
        inserted=152791, pins_initial=799182, pins_remaining=239882,
        pins_processed_pct=69.98)
    log.write_text(log.read_text() + "\n" + header)
    assert inspect_log(log)["last_buffer_progress"] is None
    log.write_text(header + "0 | +0.0% | 0 | 0 | 82\n82 | -0.1% | 3 | 1 | 0\n")
    assert inspect_log(log)["last_buffer_progress"]["pins_remaining"] == 0


def test_odb_milestone_is_not_cumulative(tmp_path):
    log = tmp_path / "gemm.log"
    log.write_text("[INFO ODB-0094] Created 1000000 Insts\n"
                   "[INFO ODB-0097] Created 300000 Nets\n"
                   "[INFO ODB-0094] Created 100000 Insts\n"
                   "[INFO ODB-0097] Created 200000 Nets")
    assert inspect_log(log)["last_odb_progress"] == dict(
        message="ODB-0094", count=100000, objects="instances")

def test_placement_latest_step_only(tmp_path):
    from tools.neon_flow_log import stage_snapshot
    step = tmp_path / "28-openroad-globalplacement"
    step.mkdir()
    (step / "openroad-globalplacement.log").write_text(
        "[INFO GPL-0101] Iter: 425, overflow: 0.634, keep resizer changes at: 1, HPWL: 86255672602\n"
        "[INFO GPL-0101] Iter: 426, overflow: 0.62, HPWL: 86")
    row = stage_snapshot(tmp_path)["placement"]
    assert (row["iteration"], row["overflow"], row["hpwl"]) == (425, 0.634, 86255672602)
    (tmp_path / "29-next").mkdir()
    assert "placement" not in stage_snapshot(tmp_path)

def test_comparison_preserves_retry_and_filters_age():
    import pytest
    from tools.neon_flow_log import compare_snapshots
    before = [{"run": "a", "metrics": {"slack": 0}, "placement": {"log_age_s": 1}},
              {"log": "old"}]
    after = [{"log": "retry"}, {"run": "a", "metrics": {"slack": -1},
                                "placement": {"log_age_s": 5}}]
    assert compare_snapshots(before, after) == dict(
        added=["retry"], removed=["old"], changes={"a": {"metrics.slack": [0, -1]}})
    with pytest.raises(ValueError):
        compare_snapshots(before, after + after)


def test_memory_error_without_kernel_kill(tmp_path):
    log = tmp_path / "gemm.log"
    log.write_text("Error: out of memory.Signal 6 received\nLibreLane will now quit")
    assert inspect_log(log)["diagnostic"] == "out_of_memory"

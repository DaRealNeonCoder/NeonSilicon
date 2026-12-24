"""ASIC view resolution, fixed-SPEF screening and output coverage checks."""
import json
import shutil

import pytest

from tools import neon_lec as lec
from tools import neon_pdk as pdk
from tools import neon_sizing as sizing
from tools import neon_trial_report as dashboard


def test_missing_views_are_explicit(tmp_path):
    data = pdk.resolve("gf180mcuD", tmp_path)
    assert len(data["problems"]) == 4
    assert data["verification_files"] == {"magic": None, "klayout": None}
    assert data["liberty"]["ss_125C_4v50"][0].endswith("__ss_125C_4v50.lib")


def test_ambiguous_pdk(tmp_path, monkeypatch):
    monkeypatch.setenv("PDK_ROOT", str(tmp_path))
    for rev in ("new", "old"):
        (tmp_path / "ciel/sky130/versions" / rev / "sky130A").mkdir(parents=True)
    with pytest.raises(ValueError, match="2 versions"):
        pdk.resolve("sky130A")


def test_asap_cache_without_decks(tmp_path):
    data = pdk.resolve("asap7", tmp_path)
    assert all(len(v) == 15 for v in data["liberty"].values())
    assert data["verification_files"]["klayout"] is None
    assert data["problems"]


def test_resize_only_requested_family_and_pin():
    buf = "sky130_fd_sc_hd__buf_"
    text = f" {buf}1 u1 (.X(a));\n {buf}1 u10 (.X(b));\n"
    rows = {"slew": [dict(outputs=["u1/X"]), dict(outputs=["u1/X", "u10/X"])]}
    cells = {buf + n for n in ["1", "2", "10"]} | {"sky130_fd_sc_hd__bufinv_4"}
    changed, edits, skipped = sizing.resize(text, rows, cells, "slew", 1)
    assert changed == text.replace("buf_1 u1 ", "buf_2 u1 ")
    assert list(edits) == ["u1"] and not skipped
    with pytest.raises(ValueError):
        sizing.resize(text, rows, cells, "slew", 1, ["missing"])


def test_restore_load_requires_rounding_match():
    cfg = {"DESIGN_NAME": "top", "OUTPUT_CAP_LOAD": 33.442}
    text = "set_load -pin_load 0.0334 [get_ports {y[23]}]\n"
    assert "0.033442 " in sizing.recover_load(text, cfg, "top")
    with pytest.raises(ValueError):
        sizing.recover_load(text.replace("0334", "0300"), cfg, "top")
    with pytest.raises(ValueError):
        sizing.recover_load(text, dict(cfg, SIGNOFF_SDC_FILE="custom.sdc"), "top")


def test_sta_baseline_validation():
    log = """worst slack max 0.2
worst slack min -0.02
max fanout
u/X 8 9 (VIOLATED)
NEON_STA_DONE"""
    row = sizing.parse_sta(log)
    assert row["fanout"] == 1 and row["hold_ns"] == -0.02
    metrics = {v + "__corner:ss": row[k] for k, v in sizing.CORNER.items()}
    sizing.validate(row, metrics, "ss")
    with pytest.raises(ValueError):
        sizing.validate(dict(row, fanout=0), metrics, "ss")
    for bad in ["Error: failure\n", "Warning: unknown pin\n"]:
        with pytest.raises(ValueError):
            sizing.parse_sta(bad + log)


def test_coverage_rejects_missing_and_unknown_outputs():
    ports = {"y": {"direction": "output", "bits": [10, 11], "offset": 3}}
    checked = dict(ports=ports, cells={"eq": dict(type="$equiv",
                   connections={"A": [2], "B": [2], "Y": [10]})})
    report = lec.output_coverage(ports, ports, checked, 0)
    assert report["bits"] == {"y[3]": "proven", "y[4]": "unknown"}
    assert not report["passed"]
    assert not lec.output_coverage(ports, {}, checked, 0)["ports_match"]
    assert lec.output_coverage(ports, ports, checked, 124)["unknown"] == 2


@pytest.mark.skipif(not shutil.which("yosys"), reason="requires Yosys")
@pytest.mark.parametrize("changed", [False, True])
def test_equiv_real_gate(tmp_path, changed):
    def script(op):
        return (f"read_verilog <<EOF\nmodule m(input [1:0] a, b, output [1:0] y); "
                f"assign y = a {op} b; endmodule\nEOF\nprep -top m\n")
    result = lec.run_equiv(tmp_path, "m", script("&"), script("|" if changed else "&"),
                           15, shutil.which("yosys"))
    assert (result == 0) == (not changed)
    assert (tmp_path / "coverage.json").is_file()


def test_dashboard_requires_all_corners(tmp_path):
    path = tmp_path / "trial.json"
    row = dict(setup_ns=1, hold_ns=0.1, slew=5, cap=0, fanout=1)
    data = dict(top="test<edit>", measurement="fixed_spef_estimate", physical_checks="not_run",
                edits={}, corners={c: dict(before=row, after=dict(row, slew=0))
                                   for c in dashboard.EXPECTED})
    path.write_text(json.dumps(data))
    html = dashboard.card(path)
    assert "test&lt;edit&gt;" in html and html.count("<tr>") == 11
    del data["corners"]["min_ff_n40C_1v95"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        dashboard.card(path)


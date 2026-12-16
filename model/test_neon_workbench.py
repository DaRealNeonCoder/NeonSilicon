"""Tests for the NeonSilicon Interactive Debug Workbench (Phase D4).

Covers tools/neon_workbench.py (netlist/DEF/IR/STA/thermal ingestion, Rule of
Iron measurement_kind enforcement, offline HTML emission) and the hardened
NVIDIA GEM dispatch in tb/grid_sim.py (never-faked GPU simulation).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tools import neon_workbench as wk
from tb import grid_sim


# ---------------------------------------------------------------------------
# Rule of Iron: measurement_kind contract.
# ---------------------------------------------------------------------------
def test_validate_measurement_kind_accepts_sanctioned_kinds():
    for kind in wk.MEASUREMENT_KINDS:
        assert wk.validate_measurement_kind(kind) == kind


def test_validate_measurement_kind_rejects_unsanctioned_kinds():
    for bad in ("", "estimated", "Post_Route_Extracted", "simulated", None):
        with pytest.raises(ValueError, match="invalid measurement_kind"):
            wk.validate_measurement_kind(bad)


def test_required_kind_map_is_sanctioned():
    for layer_id, kind in wk.REQUIRED_KIND_MAP.items():
        assert kind in wk.MEASUREMENT_KINDS, layer_id


# ---------------------------------------------------------------------------
# Netlist parsing (Yosys JSON + gate-level .nl.v).
# ---------------------------------------------------------------------------
_YOSYS = {
    "modules": {
        "top": {
            "attributes": {"top": "00000000000000000000000000000001", "src": "top.sv:1"},
            "ports": {
                "clk": {"direction": "input", "bits": [2]},
                "q": {"direction": "output", "bits": [4]},
            },
            "cells": {
                "u0": {
                    "type": "NAND2",
                    "connections": {"A": [2], "B": [3], "Y": [4]},
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                },
                "u1": {
                    "type": "blackbox_mod",
                    "connections": {"I": [4], "O": [5]},
                    "port_directions": {"I": "input", "O": "output"},
                },
            },
            "netnames": {
                "clk": {"bits": [2]},
                "mid": {"bits": [3]},
                "q": {"bits": [4]},
                "raw": {"bits": [5]},
            },
        },
        "NAND2": {
            "attributes": {},
            "ports": {
                "A": {"direction": "input", "bits": [2]},
                "B": {"direction": "input", "bits": [3]},
                "Y": {"direction": "output", "bits": [4]},
            },
            "cells": {
                "g0": {
                    "type": "nand",
                    "connections": {"A": [2], "B": [3], "Y": [4]},
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                }
            },
            "netnames": {
                "A": {"bits": [2]},
                "B": {"bits": [3]},
                "Y": {"bits": [4]},
            },
        },
        "blackbox_mod": {
            "attributes": {"blackbox": "1"},
            "ports": {"I": {"direction": "input", "bits": [2]},
                      "O": {"direction": "output", "bits": [3]}},
            "cells": {},
            "netnames": {},
        },
    }
}


def test_parse_yosys_json_model():
    model = wk.parse_yosys_json(_YOSYS)
    assert model["top"] == "top"
    assert model["stats"]["cells"] == 2
    top_mod = model["modules"]["top"]
    assert {c["name"] for c in top_mod["cells"]} == {"u0", "u1"}
    # drivers/loads are decoded (Rule: nets must round-trip).
    nets = top_mod["nets"]
    assert nets["q"]["drivers"] and nets["q"]["drivers"][0]["inst"] == "u0"
    assert any(f["inst"] == "u0" for f in nets["clk"]["loads"])
    # non-blackbox child module with cells IS a hierarchy entry.
    assert [h["inst"] for h in model["hierarchy"]] == ["u0"]


def test_parse_yosys_json_explicit_top_and_errors():
    assert wk.parse_yosys_json(_YOSYS, top="NAND2")["top"] == "NAND2"
    with pytest.raises(ValueError, match="no modules"):
        wk.parse_yosys_json({"modules": {}})
    with pytest.raises(ValueError, match="not present"):
        wk.parse_yosys_json(_YOSYS, top="nope")


_NL_V = """
module top (
  input clk,
  input [7:0] a_in,
  output [3:0] q
);
  wire n1;
  gf180mcu_fd_sc_mcu7t5v0__inv_1 _0_ (.I(clk), .ZN(n1));
  gf180mcu_fd_sc_mcu7t5v0__dffq_1 _1_ (.D(a_in[0]), .CK(n1), .Q(q[0]));
  gf180mcu_fd_sc_mcu7t5v0__buf_1 out_u (.I(a_in[1]), .Z(q[1]));
endmodule
"""


def test_parse_netlist_verilog_multiline_instances():
    model = wk.parse_netlist_verilog(_NL_V)  # shares code path with the
    assert model["format"] == "verilog_netlist"
    top_mod = model["modules"]["top"]
    assert len(top_mod["cells"]) == 3
    names = {c["name"] for c in top_mod["cells"]}
    assert names == {"_0_", "_1_", "out_u"}
    # escaped-id normalization helper
    assert wk._normalize_net_name("\\a_q[0] ") == "a_q[0]"
    # net direction decode: _0_.ZN drives n1; _1_.CK loads n1
    n1 = top_mod["nets"]["n1"]
    assert {"inst": "_0_", "pin": "ZN"} in n1["drivers"]
    assert {"inst": "_1_", "pin": "CK"} in n1["loads"]


def test_parse_netlist_verilog_single_line_and_errors():
    model = wk.parse_netlist_verilog("module m(a, b); input a; output b; "
                                     "inv i0 (.I(a), .Z(b)); endmodule")
    assert model["modules"]["m"]["cells"][0]["connections"] == {"I": "a", "Z": "b"}
    with pytest.raises(ValueError, match="no module declarations"):
        wk.parse_netlist_verilog("wire x;")
    with pytest.raises(ValueError, match="not present"):
        wk.parse_netlist_verilog(_NL_V, top="ghost")


def test_load_netlist_prefers_yosys_json(tmp_path):
    jp = tmp_path / "net.json"
    jp.write_text(json.dumps(_YOSYS), encoding="utf-8")
    vp = tmp_path / "net.nl.v"
    vp.write_text(_NL_V, encoding="utf-8")
    assert wk.load_netlist(yosys_json=jp, verilog=vp)["format"] == "yosys_json"
    assert wk.load_netlist(verilog=vp)["format"] == "verilog_netlist"
    with pytest.raises(FileNotFoundError):
        wk.load_netlist()


# ---------------------------------------------------------------------------
# Physical geometry + analysis layers.
# ---------------------------------------------------------------------------
_DEF = """
VERSION 5.8 ;
DESIGN top ;
UNITS DISTANCE MICRONS 2000 ;
DIEAREA ( 0 0 ) ( 200000 240000 ) ;
ROW ROW_0 core 0 0 N DO 100 BY 1 STEP 1120 2000 ;
COMPONENTS 3 ;
- _0_ gf180mcu_fd_sc_mcu7t5v0__inv_1 + PLACED ( 2000 4000 ) N ;
- _1_ gf180mcu_fd_sc_mcu7t5v0__dffq_1 + PLACED ( 10000 6000 ) FS ;
- ram0 sram_64x8 + FIXED ( 120000 100000 ) N ;
END COMPONENTS
"""


def test_parse_def_geometry():
    geo = wk.parse_def_geometry(_DEF)
    assert geo["units_per_micron"] == 2000
    assert geo["die_area_um"] == [0.0, 0.0, 100.0, 120.0]
    assert len(geo["cells"]) == 3
    by_name = {c["name"]: c for c in geo["cells"]}
    assert by_name["_0_"]["x_um"] == 1.0
    assert by_name["ram0"]["is_macro"] is True
    assert by_name["_1_"]["status"] == "PLACED"
    assert geo["rows"] and geo["rows"][0]["step_x_um"] == 0.56


_STA = """
Startpoint: _1_ (rising edge-triggered flip-flop clocked by clk)
Endpoint: q[0] (output port clocked by clk)
Path Group: clk
Path Type: max
  Delay    Time   Description
  0.033823  0.111789  ^ clk (in)
  0.896076  0.033823  ^ _1_/Q (gf180mcu_fd_sc_mcu7t5v0__dffq_1)
  1.200000  0.896076  ^ out_u/Z (gf180mcu_fd_sc_mcu7t5v0__buf_1)
  1.500000   data arrival time
 -1.000000   slack (MET)
"""


def test_parse_critical_path():
    cp = wk.parse_critical_path(_STA)
    assert cp["startpoint"] == "_1_"
    assert cp["endpoint"] == "q[0]"
    assert cp["slack_ns"] == -1.0
    assert cp["n_paths"] == 1
    insts = [h["inst"] for h in cp["cells"]]
    assert "_1_" in insts and "out_u" in insts
    assert wk.parse_critical_path("no timing here") is None


_IRCSV = """Instance,Terminal,Layer,X location,Y location,Voltage
_0_,VDD,Metal1,1.0,4.0,4.999923
_1_,VDD,Metal1,5.0,3.0,4.998000
ram0,VDD,Metal1,60.0,50.0,4.990000
"""


def test_parse_irdrop_csv():
    ir = wk.parse_irdrop_csv(_IRCSV, supply_v=5.0)
    assert len(ir["points"]) == 3
    assert ir["supply_v"] == 5.0
    assert ir["supply_source"] == "parametric"
    assert ir["worst_drop_v"] == pytest.approx(0.01)
    assert ir["points"][0]["instance"] == "_0_"
    assert 0.0 < ir["percentage_drop"] < 1.0
    # A foreign/contradictory parametric supply (below measured domain) can
    # never zero the drop map — fall back to the CSV's own measured domain.
    bad = wk.parse_irdrop_csv(_IRCSV, supply_v=1.8)
    assert bad["supply_v"] == pytest.approx(4.999923)
    assert bad["supply_source"].startswith("measured_peak")
    assert bad["worst_drop_v"] > 0
    # No supply param -> measured domain.
    auto = wk.parse_irdrop_csv(_IRCSV)
    assert auto["supply_v"] == pytest.approx(4.999923)
    assert auto["worst_drop_v"] == pytest.approx(0.009923)
    with pytest.raises(ValueError, match="no measurement rows"):
        wk.parse_irdrop_csv("Instance,Terminal,Layer,X,Y,V\nbogus,row,layer,text,x,y")
    with pytest.raises(ValueError, match="empty"):
        wk.parse_irdrop_csv("")


_IRRPT = """
Net : VDD
################################################################################################
Worstcase IR drop: 9.68e-04 V
Average IR drop: 2.0e-04 V
Percentage drop : 0.02 %
"""


def test_parse_irdrop_report():
    parsed = wk.parse_irdrop_report(_IRRPT)
    assert parsed["nets"][0]["net"] == "VDD"
    assert parsed["nets"][0]["worst_drop_v"] == pytest.approx(9.68e-4)


def test_build_rudy_analytical():
    cells = [
        {"name": "a", "x_um": 0.0, "y_um": 0.0},
        {"name": "b", "x_um": 10.0, "y_um": 0.0},
        {"name": "c", "x_um": 10.0, "y_um": 10.0},
    ]
    nets = {
        "n1": {"drivers": [{"inst": "a", "pin": "Y"}],
               "loads": [{"inst": "b", "pin": "A"}, {"inst": "c", "pin": "A"}]},
        "n2": {"drivers": [{"inst": "b", "pin": "Y"}],
               "loads": [{"inst": "c", "pin": "B"}]},
    }
    rudy_cells, meta = wk.build_rudy(cells, nets)
    assert meta["nets_considered"] == 2
    assert {c["instance"] for c in rudy_cells} == {"a", "b", "c"}
    assert meta["max_rudy"] > 0
    assert all(c["rudy"] > 0 for c in rudy_cells)


# ---------------------------------------------------------------------------
# Signoff + coverage strips.
# ---------------------------------------------------------------------------
def test_build_signoff_strip_fixes_14_gates_and_misses_missing():
    scorecard = {
        "gates": [
            {"id": "rtl_lint", "name": "RTL Lint", "status": "PASS",
             "reason": "verilator lint clean", "measurement_kind": "post_route_extracted"},
            {"id": "mcmm_timing", "name": "STA", "status": "FAIL",
             "reason": "setup WS < 0", "measurement_kind": "post_route_extracted"},
        ],
        "summary": {"overall": "FAIL", "pass": 1, "fail": 1,
                    "skipped": 0, "missing": 12},
    }
    metrics = {"design__instance__count": 505}
    strip = wk.build_signoff_strip(scorecard, metrics, None)
    assert len(strip["gates"]) == 14
    assert [g["number"] for g in strip["gates"]] == list(range(1, 15))
    by_id = {g["id"]: g for g in strip["gates"]}
    assert by_id["rtl_lint"]["status"] == "PASS"
    assert by_id["mcmm_timing"]["status"] == "FAIL"
    assert by_id["physical_drc"]["status"] == "MISSING"  # never fabricated
    assert by_id["physical_drc"]["measurement_kind"] is None
    assert strip["summary"]["total_gates"] == 14
    assert strip["summary"]["overall"] == "FAIL"
    assert strip["metrics_spotlight"]["instance_count"] == 505


def test_build_signoff_strip_missing_scorecard_derives_incomplete():
    strip = wk.build_signoff_strip(None, None, None)
    assert len(strip["gates"]) == 14
    assert all(g["status"] == "MISSING" for g in strip["gates"])
    assert strip["summary"]["overall"] == "INCOMPLETE"
    assert strip["summary"]["missing"] == 14


def test_build_coverage_strip_requires_rtl_coverage_kind():
    good = {"measurement_kind": "rtl_coverage",
            "totals": {"line": {"hit": 47, "total": 47, "pct": 100.0}}}
    strip = wk.build_coverage_strip(good)
    assert strip["available"] is True
    assert strip["measurement_kind"] == "rtl_coverage"
    assert strip["totals"]["line"]["hit"] == 47
    assert wk.build_coverage_strip(None)["available"] is False
    with pytest.raises(ValueError, match="rtl_coverage"):
        wk.build_coverage_strip({"measurement_kind": "analytical_proxy"})


# ---------------------------------------------------------------------------
# Thermal extraction + manifest + offline HTML.
# ---------------------------------------------------------------------------
_POWERSIGN = {
    "measurement_kind": "post_route_extracted",
    "overall_status": "PASS",
    "pdnsim": {"worstcase_ir_drop_v": 2.4e-4, "percentage_drop": 0.01,
               "supply_voltage_v": 1.8, "result_kind": "post_route_extracted"},
    "thermal": {"thermal_model_kind": "neon_chiplet_2d_rc_hotspot",
                "peak_temp_c": 35.1, "ambient_c": 25.0,
                "temp_grid_c": [[25.0, 30.0], [28.0, 35.1]]},
}


def test_extract_thermal_grid_is_ml_surrogate_by_rule():
    thermal = wk.extract_thermal_grid(_POWERSIGN)
    assert thermal is not None
    assert thermal["rows"] == 2 and thermal["cols"] == 2
    # closed-loop HotSpot RC model = ml_surrogate even when the surrounding
    # document claims post_route_extracted at top level.
    assert thermal["measurement_kind"] == "ml_surrogate"
    # ...unless the thermal subtree itself declares an extraction kind.
    strong = json.loads(json.dumps(_POWERSIGN))
    strong["thermal"]["measurement_kind"] = "post_route_extracted"
    assert wk.extract_thermal_grid(strong)["measurement_kind"] == "post_route_extracted"
    fake = dict(_POWERSIGN, measurement_kind="analytical_proxy")
    assert wk.extract_thermal_grid(fake)["measurement_kind"] == "ml_surrogate"
    assert wk.extract_thermal_grid({}) is None


def test_layer_helper_rejects_unsanctioned_kind():
    lyr = wk._layer("rudy", "RUDY", "analytical_proxy", {"cells": []},
                   {"type": "heatmap", "colors": [], "scale_label": "",
                    "min": 0, "max": 1})
    assert lyr["measurement_kind"] == "analytical_proxy"
    with pytest.raises(ValueError, match="invalid measurement_kind"):
        wk._layer("bad", "Bad", "guessed", {}, {})


def test_build_manifest_has_kind_per_layer():
    data = wk.build_workbench(design="demo")
    manifest = wk.build_workbench_manifest(data)
    assert manifest["tool"] == "neon_workbench"
    assert set(manifest["layers"]) >= {"signoff", "coverage"}
    for layer_id, entry in manifest["layers"].items():
        assert entry["measurement_kind"] in wk.MEASUREMENT_KINDS, layer_id
        assert entry["expected_kind"] == wk.REQUIRED_KIND_MAP[layer_id]


_HTML_ANCHORS = [
    "netlist-search", "netlist-tree", "schematic", "layout-canvas", "overlay-bar",
    "signoff-strip", "workbench-data", "workbench-manifest",
]


def test_render_workbench_html_offline_and_badged(tmp_path):
    data = wk.build_workbench(design="demo", yosys_json=None)
    data["layers"] = {
        "rudy": wk._layer("rudy", "RUDY Congestion", "analytical_proxy",
                         {"cells": [], "max_rudy": 1.0, "nets_considered": 0,
                          "instances_scored": 0},
                         {"type": "heatmap", "colors": ["#000", "#fff"],
                          "scale_label": "RUDY", "min": 0.0, "max": 1.0}),
    }
    manifest = wk.build_workbench_manifest(data)
    html = wk.render_workbench_html(data, manifest)
    # zero-CDN: no network fetches; the only http:// reference is the static
    # SVG XML namespace constant in inline JS.
    external = [u for u in re.findall(r"https?://[^\s'\"<>)]+", html)
                if u != "http://www.w3.org/2000/svg"]
    assert external == [], external
    assert "Content-Security-Policy" in html
    assert "default-src 'none'" in html
    for anchor in _HTML_ANCHORS:
        assert anchor in html, anchor
    # Rule of Iron: each layer's measurement_kind appears as a badge.
    assert "analytical_proxy" in html
    assert "measurement_kind" in html
    assert "kind-badge" in html
    assert re.search(r"kind-badge analytical_proxy", html)


_KNOWN_KINDS_HTML = ["post_route_extracted", "pre_route_estimate",
                     "analytical_proxy", "ml_surrogate", "rtl_coverage"]


def test_html_embeds_all_five_sanity_check():
    data = wk.build_workbench(design="demo")
    manifest = wk.build_workbench_manifest(data)
    html = wk.render_workbench_html(data, manifest)
    for kind in _KNOWN_KINDS_HTML:
        assert f"kind-badge {kind}" in html


def test_build_workbench_assembles_real_inputs(tmp_path):
    net = tmp_path / "net.nl.v"
    net.write_text(_NL_V, encoding="utf-8")
    defp = tmp_path / "top.def"
    defp.write_text(
        "VERSION 5.8 ;\nDESIGN top ;\nUNITS DISTANCE MICRONS 2000 ;\n"
        "DIEAREA ( 0 0 ) ( 200000 240000 ) ;\n"
        "ROW ROW_0 core 0 0 N DO 100 BY 1 STEP 1120 2000 ;\n"
        "COMPONENTS 4 ;\n"
        "- _0_ inv_1 + PLACED ( 2000 4000 ) N ;\n"
        "- _1_ dffq_1 + PLACED ( 10000 6000 ) FS ;\n"
        "- out_u buf_1 + PLACED ( 120000 100000 ) N ;\n"
        "- ram0 sram_64x8 + FIXED ( 140000 100000 ) N ;\n"
        "END COMPONENTS\n",
        encoding="utf-8",
    )
    sta = tmp_path / "max.rpt"
    sta.write_text(_STA, encoding="utf-8")
    irdrop = tmp_path / "net-VDD.csv"
    irdrop.write_text(_IRCSV, encoding="utf-8")
    ps = tmp_path / "power_signoff.json"
    ps.write_text(json.dumps(_POWERSIGN), encoding="utf-8")
    cov = tmp_path / "coverage_summary.json"
    cov.write_text(json.dumps({"measurement_kind": "rtl_coverage",
                               "totals": {"line": {"hit": 5, "total": 5, "pct": 100.0}}}),
                   encoding="utf-8")
    scorecard = tmp_path / "signoff_scorecard.json"
    scorecard.write_text(json.dumps({"gates": [], "summary": {}}), encoding="utf-8")

    data = wk.build_workbench(
        design="demo", verilog=net, def_path=defp, sta_report=sta,
        irdrop_csv=irdrop, power_signoff=ps, scorecard=scorecard, coverage=cov,
    )
    assert data["netlist"]["top"] == "top"
    assert data["layout"]["die_area_um"] == [0.0, 0.0, 100.0, 120.0]
    assert "critical_path" in data["layers"]
    assert "ir_drop" in data["layers"]
    assert "rudy" in data["layers"]
    assert "thermal" in data["layers"]
    kinds = {lid: lyr["measurement_kind"] for lid, lyr in data["layers"].items()}
    assert kinds["critical_path"] == "post_route_extracted"
    assert kinds["ir_drop"] == "post_route_extracted"
    assert kinds["rudy"] == "analytical_proxy"
    assert kinds["thermal"] == "ml_surrogate"
    assert data["coverage"]["measurement_kind"] == "rtl_coverage"
    assert data["signoff"]["summary"]["total_gates"] == 14


def test_cli_emits_workbench_html_and_manifest(tmp_path, capsys):
    yosys = tmp_path / "net.json"
    yosys.write_text(json.dumps(_YOSYS), encoding="utf-8")
    out_dir = tmp_path / "workbench"
    rc = wk.main(["--design", "demo", "--yosys-json", str(yosys),
                  "--out-dir", str(out_dir)])
    assert rc == 0
    html_path = out_dir / "workbench.html"
    manifest_path = out_dir / "workbench_manifest.json"
    assert html_path.is_file() and html_path.stat().st_size > 5000
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["files"] == ["workbench.html", "workbench_manifest.json"]
    out = capsys.readouterr().out
    assert "workbench:" in out and "layers" in out


# ---------------------------------------------------------------------------
# NVIDIA GEM dispatch (tb/grid_sim.py): never faked GPU simulation.
# ---------------------------------------------------------------------------
def test_probe_gem_backend_returns_structured_status():
    probe = grid_sim.probe_gem_backend(gem_bin=None, check_cuda=True)
    assert probe["backend"] == "gem"
    assert probe["status"] in ("available", "unavailable")
    assert "reason" in probe or probe["status"] == "available"
    assert probe["measurement_kind"] == "gpu_rtl_simulation"
    if probe["status"] == "unavailable":
        assert probe["reason"]


def test_probe_gem_backend_rejects_missing_explicit_bin(tmp_path):
    probe = grid_sim.probe_gem_backend(gem_bin=str(tmp_path / "no-such-gem"))
    assert probe["status"] == "unavailable"


def test_build_gem_command_validates_inputs(tmp_path):
    src = tmp_path / "top.sv"
    src.write_text("module top; endmodule", encoding="utf-8")
    cmd = grid_sim.build_gem_command("top", [src], build_dir=tmp_path)
    assert cmd[0].endswith("gem") or "gem" in cmd[0]
    assert "top" in cmd
    with pytest.raises(ValueError, match="non-empty top"):
        grid_sim.build_gem_command("", [src], build_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        grid_sim.build_gem_command("top", [tmp_path / "ghost.sv"], build_dir=tmp_path)


def test_run_gem_sim_raises_when_gem_unavailable(tmp_path):
    with pytest.raises(RuntimeError, match="unavailable"):
        grid_sim._run_gem_sim(tmp_path, "unit", "top", [], gem_bin=None)


def test_run_gem_sim_rejects_bad_num_cycles(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        grid_sim._run_gem_sim(tmp_path, "unit", "top", [], num_cycles=0)


def test_run_sim_dispatches_gem_backend(monkeypatch, tmp_path):
    """run_sim(sim='gem') must reach the GEM dispatch, never the CPU backends."""
    called = {}
    monkeypatch.setattr(
        grid_sim, "_run_gem_sim",
        lambda *a, **k: called.setdefault("gem", (a, k)) and None or
        {"backend": "gem", "measurement_kind": "gpu_rtl_simulation"},
    )
    result = grid_sim.run_sim(tmp_path, "unit", "top", [], sim="gem")
    assert "gem" in called
    assert result["backend"] == "gem"
    assert result["measurement_kind"] == "gpu_rtl_simulation"


def test_generate_gem_wrapper_emits_manifest(tmp_path):
    src = tmp_path / "top.sv"
    src.write_text("module top; endmodule", encoding="utf-8")
    wrapper, manifest_path = grid_sim.generate_gem_wrapper(
        tmp_path, "top", [src], module="unit", parameters={"W": 8},
    )
    assert Path(wrapper).is_file()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert manifest["backend"] == "gem"
    assert manifest["top"] == "top"
    assert manifest["num_cycles"] is None
    assert manifest["measurement_kind"] == "gpu_rtl_simulation"

"""Unit and integration tests for Phase B2: tools/neon_sdf_gls.py and tools/run_routed_gls.sh."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.neon_sdf_gls import (
    BLOCK_SPECS,
    REPO_ROOT,
    PortDecl,
    build_opensta_write_sdf_tcl,
    build_signoff_report,
    discover_run_artifacts,
    generate_cocotb_clock_wrapper,
    generate_sdf,
    generate_sdf_wrapper,
    get_block_spec,
    infer_corner_from_sdf_path,
    normalize_corner,
    omit_icarus_static_alias_arcs,
    parse_cocotb_results_xml,
    parse_icarus_timing_log,
    parse_netlist_ports,
    parse_sdc_timing,
    parse_sdf_metadata,
    prepare_iverilog_cell_lib,
    prepare_iverilog_sdf,
    resolve_rtl_sources,
    run_verilator_xprop,
)
from tools.neon_signoff import _eval_sdf_gls
from tools import neon_sdf_gls


# ---------------------------------------------------------------------------
# Unit tests: corner normalization, block specs, artifact discovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ff", "ff"),
        ("min", "ff"),
        ("fast", "ff"),
        ("ss", "ss"),
        ("max", "ss"),
        ("slow", "ss"),
        ("tt", "tt"),
        ("nom", "tt"),
        ("typ", "tt"),
        ("max_ss_100C_1v60", "ss"),
        ("min_ff_n40C_1v95", "ff"),
    ],
)
def test_normalize_corner(raw: str, expected: str) -> None:
    assert normalize_corner(raw) == expected


def test_normalize_corner_invalid() -> None:
    with pytest.raises(ValueError, match="Unsupported corner"):
        normalize_corner("bogus_corner")


def test_infer_corner_from_sdf_path() -> None:
    assert infer_corner_from_sdf_path("vec_add_fp32__min_ff_n40C_1v95.sdf") == "ff"
    assert infer_corner_from_sdf_path("vec_add_fp32__max_ss_100C_1v60.sdf") == "ss"
    assert infer_corner_from_sdf_path("vec_add_fp32__nom_tt_025C_1v80.sdf") == "tt"
    assert infer_corner_from_sdf_path("unknown.sdf") == "ss"


def test_block_registry_covers_phase_b2_blocks() -> None:
    required = {
        "tt_um_neon_mxdot",
        "vec_add_fp32",
        "rmsnorm_lut",
        "gpt_oss_top",
        "sdram_ctrl",
        "weight_dma",
        "layer_sequencer",
        "kv_cache_ring",
        "swiglu_pwl64",
        "router_top4",
        "rope_yarn",
        "online_softmax_sink",
    }
    assert required.issubset(set(BLOCK_SPECS.keys()))
    for blk in required:
        spec = get_block_spec(blk)
        assert spec.test_module.startswith("test_")


def test_resolve_rtl_sources_for_real_blocks() -> None:
    for blk in ("vec_add_fp32", "rmsnorm_lut", "tt_um_neon_mxdot", "sdram_ctrl"):
        srcs = resolve_rtl_sources(blk)
        assert len(srcs) >= 1
        assert all(p.is_file() for p in srcs)


def test_discover_run_artifacts_synthetic(tmp_path: Path) -> None:
    final = tmp_path / "final"
    (final / "nl").mkdir(parents=True)
    (final / "sdc").mkdir(parents=True)
    (final / "spef" / "min").mkdir(parents=True)
    (final / "spef" / "max").mkdir(parents=True)
    (final / "nl" / "demo.nl.v").write_text("module demo(clk); input clk; endmodule\n")
    (final / "sdc" / "demo.sdc").write_text("create_clock -name clk -period 20.0 [get_ports {clk}]\n")
    (final / "spef" / "min" / "demo.min.spef").write_text("*SPEF\n")
    (final / "spef" / "max" / "demo.max.spef").write_text("*SPEF\n")

    a_min = discover_run_artifacts(tmp_path, block="demo", corner="ff")
    assert a_min["netlist"] == (final / "nl" / "demo.nl.v").resolve()
    assert a_min["spef"] == (final / "spef" / "min" / "demo.min.spef").resolve()
    assert a_min["sdc"] == (final / "sdc" / "demo.sdc").resolve()

    a_max = discover_run_artifacts(tmp_path, block="demo", corner="ss")
    assert a_max["spef"] == (final / "spef" / "max" / "demo.max.spef").resolve()


def test_parse_sdc_timing(tmp_path: Path) -> None:
    sdc = tmp_path / "block.sdc"
    sdc.write_text(
        "create_clock -name clk -period 25.0000 [get_ports {core_clk}]\n"
        "set_input_delay 5.0000 -clock [get_clocks {clk}] [get_ports {a[0]}]\n"
    )
    clk_ns, in_ns, clk_port = parse_sdc_timing(sdc)
    assert clk_ns == pytest.approx(25.0)
    assert in_ns == pytest.approx(5.0)
    assert clk_port == "core_clk"


# ---------------------------------------------------------------------------
# Unit tests: OpenSTA Tcl, netlist port parser, wrapper & cell-lib sanitizer
# ---------------------------------------------------------------------------


def test_build_opensta_write_sdf_tcl(tmp_path: Path) -> None:
    tcl = build_opensta_write_sdf_tcl(
        lib_path=tmp_path / "ss.lib",
        netlist_path=tmp_path / "blk.nl.v",
        top_module="blk",
        spef_path=tmp_path / "blk.max.spef",
        sdc_path=tmp_path / "blk.sdc",
        out_sdf_path=tmp_path / "blk_ss.sdf",
    )
    assert "read_liberty" in tcl
    assert "read_verilog" in tcl
    assert "link_design blk" in tcl
    assert "read_spef" in tcl
    assert "read_sdc" in tcl
    assert "write_sdf -divider . -include_typ" in tcl
    assert tcl.strip().endswith("exit")


def test_parse_netlist_ports_non_ansi_and_ansi(tmp_path: Path) -> None:
    non_ansi = tmp_path / "non_ansi.nl.v"
    non_ansi.write_text(
        "module vec_add (clk,\n    rst_n,\n    a,\n    y);\n"
        " input clk;\n"
        " input rst_n;\n"
        " input [31:0] a;\n"
        " output [31:0] y;\n"
        " wire _0000_;\n"
        "endmodule\n"
    )
    ports = parse_netlist_ports(non_ansi, "vec_add")
    assert [(p.direction, p.name, p.msb, p.lsb) for p in ports] == [
        ("input", "clk", None, None),
        ("input", "rst_n", None, None),
        ("input", "a", 31, 0),
        ("output", "y", 31, 0),
    ]

    ansi = tmp_path / "ansi.nl.v"
    ansi.write_text(
        "module tiny (input wire clk, input [7:0] d, output wire [7:0] q);\n"
        "endmodule\n"
    )
    aports = parse_netlist_ports(ansi, "tiny")
    assert [(p.direction, p.name, p.msb, p.lsb) for p in aports] == [
        ("input", "clk", None, None),
        ("input", "d", 7, 0),
        ("output", "q", 7, 0),
    ]


def test_generate_sdf_wrapper(tmp_path: Path) -> None:
    ports = [
        PortDecl("input", "clk"),
        PortDecl("input", "rst_n"),
        PortDecl("input", "a", 31, 0),
        PortDecl("output", "y", 31, 0),
    ]
    sdf = tmp_path / "dut_ss.sdf"
    sdf.write_text("(DELAYFILE)\n")
    wrap_name, wrap_path = generate_sdf_wrapper(
        module_name="dut",
        ports=ports,
        sdf_path=sdf,
        out_path=tmp_path / "dut_sdf_wrap.v",
        clock_port="clk",
        input_delay_ns=4.0,
    )
    assert wrap_name == "dut_sdf_wrap"
    content = wrap_path.read_text()
    assert "$sdf_annotate(" in content
    assert "dut u_dut" in content
    assert ".clk(clk)" in content
    assert "assign #4.000 _sdf_d_rst_n = rst_n;" in content
    assert "assign #4.000 _sdf_d_a = a;" in content
    assert ".y(y)" in content


def test_prepare_iverilog_cell_lib_and_sdf_clamping(tmp_path: Path) -> None:
    fake_lib = tmp_path / "sky130_fd_sc_hd.v"
    fake_lib.write_text(
        "module sky130_fd_sc_hd__dfxtp_1 (Q, CLK, D);\n"
        "    wire D_delayed;\n"
        "    wire CLK_delayed;\n"
        "    wire SCE_gate_delayed;\n"
        "specify\n"
        "( posedge CLK => ( Q : CLK ) ) = ( 0:0:0 , 0:0:0 ) ;\n"
        "$setuphold ( posedge CLK , posedge D , 0:0:0 , 0:0:0 , notifier , awake , awake , CLK_delayed , D_delayed ) ;\n"
        "$recrem ( posedge RESET_B , posedge CLK , 0:0:0 , 0:0:0 , notifier , awake , awake , RESET_B_delayed , CLK_delayed ) ;\n"
        "endspecify\n"
        "endmodule\n"
        "module sky130_fd_sc_hd__lpflow_bleeder_1 (SHORT);\n"
        "    input SHORT;\n"
        "specify\n"
        "(SHORT => VPWR) = (0:0:0,0:0:0,0:0:0,0:0:0,0:0:0,0:0:0);\n"
        "endspecify\n"
        "endmodule\n"
    )
    out_lib, meta = prepare_iverilog_cell_lib(fake_lib, tmp_path / "cells")
    patched = out_lib.read_text()
    assert meta["reduced_timing_checks"] == 2
    assert meta["bleeder_vpwr_omitted"] is True
    assert "assign D_delayed = D;" in patched
    assert "assign CLK_delayed = CLK;" in patched
    assert "assign SCE_gate_delayed" not in patched
    assert "$setuphold ( posedge CLK , posedge D , 0:0:0 , 0:0:0 , notifier ) ;" in patched
    assert "// (SHORT => VPWR) omitted" in patched

    fake_sdf = tmp_path / "raw.sdf"
    fake_sdf.write_text(
        '(DELAYFILE\n (SDFVERSION "3.0")\n (DESIGN "demo")\n (PROGRAM "STA")\n (TIMESCALE 1ns)\n'
        " (CELL (CELLTYPE \"sky130_fd_sc_hd__dfrtp_1\") (INSTANCE u0)\n"
        "  (DELAY (ABSOLUTE (IOPATH CLK Q (0.500:0.500:0.500) (0.600:0.600:0.600))))\n"
        "  (TIMINGCHECK\n"
        "   (HOLD (posedge D) (posedge CLK) (-0.076:-0.076:-0.076))\n"
        "   (SETUP (posedge D) (posedge CLK) (0.137:0.137:0.137))\n"
        "  )\n"
        " )\n)\n"
    )
    smeta = parse_sdf_metadata(fake_sdf)
    assert smeta["sdf_version"] == "3.0"
    assert smeta["design"] == "demo"
    assert smeta["negative_limits_raw"] == 3

    ic_sdf, clamped = prepare_iverilog_sdf(fake_sdf, tmp_path / "ic.sdf")
    assert clamped == 3
    assert "-0.076" not in ic_sdf.read_text()
    assert "(0.000:0.000:0.000)" in ic_sdf.read_text()


def test_icarus_omits_only_zero_delay_private_tie_alias_arcs(tmp_path: Path) -> None:
    netlist = tmp_path / "dut.nl.v"
    netlist.write_text(
        "module dut(input data, output [1:0] y, output z);\n"
        "wire tie_low;\n"
        "wire shared;\n"
        "sky130_fd_sc_hd__conb_1 low (.LO(tie_low));\n"
        "sky130_fd_sc_hd__conb_1 high (.HI(shared));\n"
        "assign y[1] = tie_low;\n"
        "assign y[0] = shared;\n"
        "assign z = shared;\n"
        "endmodule\n"
    )
    sdf = tmp_path / "prepared.sdf"
    lines = (
        "    (INTERCONNECT low.LO y[1] (0.000:0.000:0.000))\n",
        "    (INTERCONNECT low.LO y[1] (0.001:0.000:0.000))\n",
        "    (INTERCONNECT high.HI y[0] (0.000:0.000:0.000))\n",
        "    (INTERCONNECT data u1.A (0.000:0.000:0.000))\n",
    )
    sdf.write_text("".join(lines))
    assert omit_icarus_static_alias_arcs(sdf, netlist, parse_netlist_ports(netlist, "dut")) == [
        "low.LO -> y[1]"
    ]
    assert sdf.read_text() == "".join(lines[1:])


def test_icarus_omits_only_tiny_private_output_buffer_alias_arcs(tmp_path: Path) -> None:
    netlist = tmp_path / "dut.nl.v"
    netlist.write_text(
        "module dut(l_out);\n"
        "output [20:18] l_out;\n"
        "wire net3218;\n"
        "wire net3219;\n"
        "wire net3220;\n"
        "sky130_fd_sc_hd__clkdlybuf4s25_1 output3218 (.A(a), .X(net3218));\n"
        "sky130_fd_sc_hd__clkdlybuf4s25_1 output3219 (.A(b), .X(net3219));\n"
        "sky130_fd_sc_hd__clkdlybuf4s25_1 output3220 (.A(c), .X(net3220));\n"
        "assign l_out[18] = net3218;\n"
        "assign l_out[19] = net3219;\n"
        "assign l_out[20] = net3220;\n"
        "endmodule\n"
    )
    sdf = tmp_path / "prepared.sdf"
    lines = (
        "(INTERCONNECT output3218.X l_out[18] (0.001:0.001:0.001) (0.000:0.000:0.000))\n",
        "(INTERCONNECT output3219.X l_out[19] (0.000:0.000:0.000) (0.000:0.000:0.000))\n",
        "(INTERCONNECT output3220.X l_out[20] (0.002:0.002:0.002) (0.002:0.002:0.002))\n",
    )
    sdf.write_text("".join(lines))
    assert omit_icarus_static_alias_arcs(sdf, netlist, parse_netlist_ports(netlist, "dut")) == [
        "output3218.X -> l_out[18]",
        "output3219.X -> l_out[19]",
    ]
    assert sdf.read_text() == lines[2]


def test_signoff_rejects_non_diode_annotation_errors() -> None:
    report = build_signoff_report(
        "dut",
        {
            "ff": {
                "passed": True,
                "bit_exact": True,
                "timing_violations": 0,
                "sdf_non_diode_errors": 1,
            }
        },
    )
    assert report["bit_exact"] is True
    assert report["passed"] is False
    assert report["sdf_non_diode_errors"] == 1


def test_router_sign_fanout_preserves_delays(tmp_path: Path) -> None:
    src, wrap, sdf = [tmp_path / name for name in ("src.v", "wrap.v", "sim.sdf")]
    src.write_text("module router_top4 (in_logit); input [31:0] in_logit;\n"
                   "buf1 fanout7 (.A(in_logit[31])); buf1 fanout9 (.A(in_logit[31])); endmodule")
    wrap.write_text("router_top4 u_dut (.in_logit(_sdf_d_in_logit));")
    original = ("(INTERCONNECT in_logit[31] fanout7.A (0.216) (0.131))\n"
                "(INTERCONNECT in_logit[31] fanout9.A (0.212) (0.127))\n"
                "(INTERCONNECT in_logit[31] ANTENNA_a.DIODE (0.215) (0.130))")
    sdf.write_text(original)
    copy, sinks = neon_sdf_gls.split_router_sign_fanout(src, wrap, sdf)
    assert sinks == ["fanout7", "fanout9"]
    restored = sdf.read_text()
    for sink in sinks:
        pin = "_sdf_sign_" + sink
        assert f".{pin}(_sdf_d_in_logit[31])" in wrap.read_text()
        assert f"{sink} (.A({pin}))" in copy.read_text()
        assert f"{pin} {sink}.A" in restored
        restored = restored.replace(pin, "in_logit[31]")
    assert restored == original
    assert "_sdf_sign_" not in src.read_text()


def test_swiglu_input_fanout_keeps_buses_distinct(tmp_path: Path) -> None:
    src, wrap, sdf = [tmp_path / name for name in ("src.v", "wrap.v", "sim.sdf")]
    src.write_text("module swiglu_pwl64 (gate, up); input [31:0] gate, up;\n"
                   "buf1 fanout7 (.A(gate[24])); buf1 fanout9 (.A(up[27])); endmodule")
    wrap.write_text("swiglu_pwl64 u_dut (.gate(_sdf_d_gate), .up(up));")
    sdf.write_text("(INTERCONNECT gate[24] fanout7.A (0.216) (0.131))\n"
                   "(INTERCONNECT up[27] fanout9.A (0.212) (0.127))")
    copy, sinks = neon_sdf_gls.split_router_sign_fanout(src, wrap, sdf, "swiglu_pwl64")
    assert sinks == ["fanout7", "fanout9"]
    assert "._sdf_sign_fanout7(_sdf_d_gate[24])" in wrap.read_text()
    assert "._sdf_sign_fanout9(up[27])" in wrap.read_text()
    assert "fanout9 (.A(_sdf_sign_fanout9))" in copy.read_text()
    assert "_sdf_sign_fanout7 fanout7.A (0.216) (0.131)" in sdf.read_text()


def test_only_collapse_dedicated_layer_output(tmp_path: Path) -> None:
    src = tmp_path / "input.v"
    src.write_text("wire net115; buf1 a (.X(net115));\n assign state_out[1] = net115;\n"
                   "wire net116; buf1 b (.X(net116));\n assign state_out[2] = net116;\n"
                   "buf1 c (.A(net116));\n")
    result = neon_sdf_gls.direct_state_outputs(src, tmp_path / "copy.v").read_text()
    assert ".X(state_out[1])" in result and "net115" not in result
    assert "assign state_out[2] = net116;" in result
    assert "net115" in src.read_text()


def test_interleaved_diode_stderr(tmp_path: Path) -> None:
    sdf = tmp_path / "arc.sdf"
    sdf.write_text("(INTERCONNECT x antenna.DIODE (0.01))\n(INTERCONNECT y buf.A (0.03))\n")
    notice = ("VPI error: Could not insert intermodpath!\n"
              "\tport1 = x, port1_has_index = 0, port1_bit_index = 0\n"
              "\tport2 = DIODE, port2_has_index = 0, port2_bit_index = 0\n")
    for line in (1, 2):
        log = f"SDF ERROR: {tmp_path}{notice}/arc.sdf:{line}: Could not find intermodpath!\n"
        info = parse_icarus_timing_log(log, sdf)
        assert info["sdf_non_diode_errors"] == line - 1
        assert info["sdf_diode_intermodpath_notices"] == 1


def test_simulation_timeout_preserves_diagnostics(tmp_path: Path) -> None:
    result = neon_sdf_gls.run_bounded_simulation(
        [sys.executable, "-u", "-c", "import time; print('compile step'); time.sleep(30)"],
        tmp_path, os.environ.copy(), 1,
    )
    assert result.returncode == 124
    assert "compile step" in result.stdout
    assert "timed out" in result.stdout


def test_xprop_only_uses_parameters_from_routed_run(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "resolved.json").write_text(json.dumps({"SYNTH_PARAMETERS": ["PIPE_STAGES=2"]}))
    calls = []

    def fake_xprop(**kwargs):
        calls.append(kwargs)
        return {"passed": True, "status": "PASS", "x_prop_failures": 0}

    monkeypatch.setattr(neon_sdf_gls, "run_verilator_xprop", fake_xprop)
    status = neon_sdf_gls.main([
        "--block", "vec_add_fp32", "--xprop-only", "--run-dir", str(tmp_path),
        "--build-dir", str(tmp_path / "build"),
    ])
    assert status == 0
    assert calls[0]["parameters"] == {"PIPE_STAGES": "2"}


def test_parse_icarus_timing_log_and_results_xml(tmp_path: Path) -> None:
    sdf = tmp_path / "demo.sdf"
    sdf.write_text("(INTERCONNECT a antenna.DIODE (0.1))\n(INTERCONNECT a u0.A (0.1))\n")
    log = (
        "VPI error: Could not insert intermodpath!\n"
        "\tport1 = a, port1_has_index = 1, port1_bit_index = 0\n"
        "\tport2 = DIODE, port2_has_index = 0, port2_bit_index = 0\n"
        f"SDF ERROR: {sdf}:1: Could not find intermodpath!\n"
        f"SDF ERROR: {sdf}:2: Could not find intermodpath!\n"
        "Timing violation: $recrem removal at 41.287 (module units), interval=0.499 limit=0.811, scope=dut._1_\n"
        "Timing violation: $setuphold setup at 120.799 (module units), interval=0.01 limit=0.136, scope=dut._2_\n"
    )
    info = parse_icarus_timing_log(log, sdf)
    assert info["timing_violations"] == 2
    assert info["timing_violations_by_kind"]["$recrem removal"] == 1
    assert info["timing_violations_by_kind"]["$setuphold setup"] == 1
    assert info["sdf_diode_intermodpath_notices"] == 1
    assert info["sdf_non_diode_errors"] == 1

    xml_path = tmp_path / "results.xml"
    xml_path.write_text(
        "<testsuites><testsuite name='all'>"
        "<testcase name='t1'/>"
        "<testcase name='t2'><failure message='mismatch'/></testcase>"
        "</testsuite></testsuites>"
    )
    assert parse_cocotb_results_xml(xml_path) == (2, 1, 1)


# ---------------------------------------------------------------------------
# Gate 10 (tools/neon_signoff.py) compatibility tests
# ---------------------------------------------------------------------------


def test_signoff_gate10_compatibility_pass_and_fail() -> None:
    pass_report = build_signoff_report(
        block="vec_add_fp32",
        corner_results={
            "ff": {
                "measurement_kind": "post_route_extracted",
                "corner": "ff",
                "sdf_path": "/tmp/vec_add_fp32_ff.sdf",
                "passed": True,
                "bit_exact": True,
                "timing_violations": 0,
                "clamped_negative_limits": 12,
                "sdf_diode_intermodpath_notices": 4,
            },
            "ss": {
                "measurement_kind": "post_route_extracted",
                "corner": "ss",
                "sdf_path": "/tmp/vec_add_fp32_ss.sdf",
                "passed": True,
                "bit_exact": True,
                "timing_violations": 0,
                "clamped_negative_limits": 12,
                "sdf_diode_intermodpath_notices": 4,
            },
        },
        xprop_result={
            "measurement_kind": "rtl_xprop",
            "status": "PASS",
            "passed": True,
            "x_prop_failures": 0,
        },
        wall_s=12.5,
    )
    assert pass_report["measurement_kind"] == "post_route_extracted"
    assert pass_report["passed"] is True
    assert pass_report["xprop_status"] == "PASS"

    status, msg, _ = _eval_sdf_gls({"evidence": {"sdf": pass_report}, "scrape": {}})
    assert status == "PASS", msg

    # Timing violation must FAIL Gate 10
    fail_timing = build_signoff_report(
        block="rmsnorm_lut",
        corner_results={
            "ss": {
                "measurement_kind": "post_route_extracted",
                "corner": "ss",
                "sdf_path": "/tmp/rmsnorm_lut_ss.sdf",
                "passed": False,
                "bit_exact": True,
                "timing_violations": 7,
            }
        },
        xprop_result={"measurement_kind": "rtl_xprop", "status": "PASS", "passed": True, "x_prop_failures": 0},
    )
    assert fail_timing["passed"] is False
    status_t, _, _ = _eval_sdf_gls({"evidence": {"sdf": fail_timing}, "scrape": {}})
    assert status_t == "FAIL"

    # X-prop failure must FAIL Gate 10
    fail_xprop = build_signoff_report(
        block="vec_add_fp32",
        corner_results={},
        xprop_result={"measurement_kind": "rtl_xprop", "status": "FAIL", "passed": False, "x_prop_failures": 1},
    )
    assert fail_xprop["measurement_kind"] == "rtl_xprop"
    assert fail_xprop["passed"] is False
    status_x, _, _ = _eval_sdf_gls({"evidence": {"sdf": fail_xprop}, "scrape": {}})
    assert status_x == "FAIL"


def test_run_routed_gls_sh_help_and_syntax() -> None:
    script = REPO_ROOT / "tools" / "run_routed_gls.sh"
    assert script.is_file()
    chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr
    hlp = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert hlp.returncode == 0
    assert "--sdf" in hlp.stdout
    assert "--xprop" in hlp.stdout
    assert "vec_add_fp32" in hlp.stdout
    assert "gpt_oss_top" in hlp.stdout
    assert "sdram_ctrl" in hlp.stdout
    assert "weight_dma" in hlp.stdout
    assert "layer_sequencer" in hlp.stdout
    assert "kv_cache_ring" in hlp.stdout


# ---------------------------------------------------------------------------
# Real EDA Integration Tests (OpenSTA write_sdf + Verilator X-prop)
# ---------------------------------------------------------------------------


def test_integration_opensta_write_sdf_vec_add_fp32() -> None:
    """Exercise real OpenSTA write_sdf on vec_add_fp32 post-route artifacts."""
    run_dir = REPO_ROOT / "asic" / "vec_add_fp32" / "runs" / "pipe2_slew45"
    if not run_dir.is_dir() or not (REPO_ROOT / "asic" / "librelane.sh").is_file():
        pytest.skip("Post-route vec_add_fp32 run or asic/librelane.sh not present")

    out_dir = REPO_ROOT / "build" / "gls_sdf" / "pytest_integration" / "vec_add_fp32"
    res = generate_sdf(
        run_dir=run_dir,
        block="vec_add_fp32",
        corner="ff",
        out_dir=out_dir,
    )
    assert res["measurement_kind"] == "post_route_extracted"
    assert res["corner"] == "ff"
    sdf_file = Path(res["sdf_path"])
    assert sdf_file.is_file() and sdf_file.stat().st_size > 10_000
    assert res["metadata"]["sdf_version"] == "3.0"
    assert res["metadata"]["design"] == "vec_add_fp32"
    assert res["metadata"]["cell_count"] > 100
    assert res["metadata"]["interconnect_count"] > 100


def test_integration_verilator_xprop_vec_add_fp32() -> None:
    """Exercise real Verilator --x-initial unique --x-assign unique on vec_add_fp32 RTL."""
    if shutil.which("verilator") is None:
        pytest.skip("verilator not on PATH")

    out_dir = REPO_ROOT / "build" / "gls_sdf" / "pytest_integration"
    res = run_verilator_xprop(
        block="vec_add_fp32",
        build_root=out_dir,
        seeds=(1,),
    )
    assert res["measurement_kind"] == "rtl_xprop"
    assert res["passed"] is True, json.dumps(res, indent=2)
    assert res["status"] == "PASS"
    assert res["x_prop_failures"] == 0
    assert res["tests_total"] >= 2

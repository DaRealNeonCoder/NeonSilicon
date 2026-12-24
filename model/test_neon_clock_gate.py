"""Unit and real Yosys ICG + formal LEC tests for tools/neon_clock_gate.py."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_clock_gate as ncg
import neon_synth_opt as nso


def _sample_yosys_json() -> dict:
    """Minimal Yosys JSON with one 16-bit $adffe bank, one 4-bit $dffe, and one 8-bit $sdffe."""
    return {
        "modules": {
            "demo_mod": {
                "ports": {
                    "clk": {"direction": "input", "bits": [2]},
                    "en_big": {"direction": "input", "bits": [3]},
                    "en_small": {"direction": "input", "bits": [4]},
                    "srst": {"direction": "input", "bits": [5]},
                    "arst_n": {"direction": "input", "bits": [6]},
                },
                "netnames": {
                    "clk": {"hide_name": 0, "bits": [2]},
                    "en_big": {"hide_name": 0, "bits": [3]},
                    "en_small": {"hide_name": 0, "bits": [4]},
                    "srst": {"hide_name": 0, "bits": [5]},
                    "arst_n": {"hide_name": 0, "bits": [6]},
                },
                "cells": {
                    "$reg_big": {
                        "type": "$adffe",
                        "parameters": {
                            "WIDTH": "00000000000000000000000000010000",
                            "CLK_POLARITY": "1",
                            "EN_POLARITY": "1",
                            "ARST_POLARITY": "0",
                            "ARST_VALUE": "0" * 16,
                        },
                        "port_directions": {
                            "CLK": "input", "EN": "input", "ARST": "input",
                            "D": "input", "Q": "output",
                        },
                        "connections": {
                            "CLK": [2], "EN": [3], "ARST": [6],
                            "D": list(range(10, 26)), "Q": list(range(30, 46)),
                        },
                    },
                    "$reg_small": {
                        "type": "$dffe",
                        "parameters": {
                            "WIDTH": "00000000000000000000000000000100",
                            "CLK_POLARITY": "1",
                            "EN_POLARITY": "1",
                        },
                        "port_directions": {
                            "CLK": "input", "EN": "input", "D": "input", "Q": "output",
                        },
                        "connections": {
                            "CLK": [2], "EN": [4],
                            "D": [50, 51, 52, 53], "Q": [54, 55, 56, 57],
                        },
                    },
                    "$reg_sdffe": {
                        "type": "$sdffe",
                        "parameters": {
                            "WIDTH": "00000000000000000000000000001000",
                            "CLK_POLARITY": "1",
                            "EN_POLARITY": "0",
                            "SRST_POLARITY": "1",
                            "SRST_VALUE": "0" * 8,
                        },
                        "port_directions": {
                            "CLK": "input", "EN": "input", "SRST": "input",
                            "D": "input", "Q": "output",
                        },
                        "connections": {
                            "CLK": [2], "EN": [3], "SRST": [5],
                            "D": list(range(60, 68)), "Q": list(range(70, 78)),
                        },
                    },
                },
            }
        }
    }


def test_transform_yosys_json_icg_threshold_and_sdffe_or():
    out_json, banks, total_ff, en_ff, gated_ff = ncg.transform_yosys_json_icg(
        _sample_yosys_json(),
        top_module="demo_mod",
        min_width=8,
        icg_cell="sky130_fd_sc_hd__dlclkp_1",
    )
    assert total_ff == 28
    assert en_ff == 28
    assert gated_ff == 24  # 16-bit $adffe + 8-bit $sdffe; 4-bit $dffe untouched
    assert sum(1 for b in banks if b.eligible) == 2

    cells = out_json["modules"]["demo_mod"]["cells"]
    assert cells["$reg_big"]["type"] == "$adff"
    assert "EN" not in cells["$reg_big"]["connections"]
    assert cells["$reg_small"]["type"] == "$dffe"  # < 8 bits stays untouched
    assert cells["$reg_sdffe"]["type"] == "$sdff"

    # Two ICG cells inserted + $not for active-low EN + $or for $sdffe (en | srst)
    icg_cells = [c for c in cells.values() if c["type"] == "sky130_fd_sc_hd__dlclkp_1"]
    assert len(icg_cells) == 2
    assert any(c["type"] == "$not" for c in cells.values())
    assert any(c["type"] == "$or" for c in cells.values())


def test_static_rtl_fallback_declares_analytical_proxy(tmp_path):
    sv = tmp_path / "bank.sv"
    sv.write_text(
        "module bank(input logic clk, input logic en, input logic [15:0] d, output logic [15:0] q);\n"
        "  always_ff @(posedge clk) begin\n"
        "    if (en) q <= d;\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep = ncg.analyze_rtl_icg_candidates([str(sv)], min_width=8, pdk="sky130")
    assert rep.measurement_kind == "analytical_proxy"
    assert rep.gated_ff_bits == 16
    assert rep.icg_cells_inserted == 1


@pytest.mark.skipif(
    shutil.which("yosys") is None or not nso.find_liberty("sky130"),
    reason="Requires Yosys and SKY130 Liberty file",
)
def test_real_icg_and_formal_lec_vec_add_fp32(tmp_path):
    rtl = str(ROOT / "rtl" / "norm" / "vec_add_fp32.sv")
    out_dir = tmp_path / "icg_vec_add"
    out_json = tmp_path / "report.json"
    rc = ncg.main([
        "--top", "vec_add_fp32",
        "--pdk", "sky130",
        "--rtl", rtl,
        "--param", "PIPE_STAGES=2",
        "--out-dir", str(out_dir),
        "--output", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["measurement_kind"] == "post_synth_extracted"
    assert data["icg_cells_inserted"] >= 2
    assert data["gated_ff_bits"] >= 64
    assert data["baseline_area_um2"] > 0
    assert data["post_icg_area_um2"] > 0
    assert data["lec_status"] == "PASS"
    assert data["lec_proven_equiv"] > 0
    assert data["lec_unproven_equiv"] == 0
    assert Path(data["transformed_verilog"]).exists()
    assert Path(data["lec_script"]).exists()


@pytest.mark.skipif(
    shutil.which("yosys") is None or not nso.find_liberty("sky130"),
    reason="Requires Yosys and SKY130 Liberty file",
)
def test_real_icg_and_formal_lec_sync_fifo(tmp_path):
    rtl = str(ROOT / "rtl" / "common" / "sync_fifo.sv")
    rep = ncg.run_clock_gating(
        rtl_files=[rtl],
        top_module="sync_fifo",
        pdk="sky130",
        min_width=8,
        params={"DATA_W": 16, "DEPTH": 8},
        lower_memories=True,
        out_dir=tmp_path / "icg_fifo",
        run_lec=True,
    )
    assert rep.measurement_kind == "post_synth_extracted"
    assert rep.icg_cells_inserted == 8
    assert rep.gated_ff_bits == 128
    assert rep.lec_status == "PASS"
    assert rep.lec_unproven_equiv == 0
    assert rep.post_icg_area_um2 < rep.baseline_area_um2


@pytest.mark.parametrize("folder,top", [("mem", "weight_dma"), ("mem", "sdram_ctrl"),
                                        ("norm", "rmsnorm_lut")])
@pytest.mark.skipif(shutil.which("yosys") is None or not nso.find_liberty("sky130"),
                    reason="Requires Yosys and SKY130 Liberty file")
def test_icg_mapping_and_memory_equivalence(tmp_path, folder, top):
    report = ncg.run_clock_gating([str(ROOT / "rtl" / folder / f"{top}.sv")], top,
                                  out_dir=tmp_path, timeout_s=600)
    assert report.baseline_area_um2 > 0 and report.post_icg_area_um2 > 0
    assert report.icg_cells_inserted > 0
    assert report.lec_status == "PASS"
    assert report.lec_proven_equiv > 0 and report.lec_unproven_equiv == 0
    for variant in ("pre_icg", "icg"):
        assert (tmp_path / f"{top}_{variant}_mapped.v").stat().st_size > 0


def test_icg_power_requires_activity_and_excludes_leakage():
    from tools.neon_icg_power import parse_power

    log = "vcd 120\nunannotated 7\nTotal 1.0e-3 2.0e-3 4.0e-3 7.0e-3"
    assert parse_power(log)["dynamic_w"] == pytest.approx(0.003)
    with pytest.raises(ValueError):
        parse_power(log.replace("120", "0"))


def test_full_top_power_matches_opensta_reports():
    from tools.neon_icg_power import parse_power

    evidence = ROOT / "docs/evidence/c1"
    report = json.loads((evidence / "gpt_oss_power.json").read_text())
    for variant, file in (("baseline", "pre_icg.rpt"), ("gated", "icg.rpt")):
        parsed = parse_power((evidence / file).read_text())
        for key, value in parsed.items():
            assert report[variant][key] == pytest.approx(value)
    reduction = 100 * (1 - report["gated"]["dynamic_w"] / report["baseline"]["dynamic_w"])
    assert report["dynamic_reduction_pct"] == pytest.approx(reduction)

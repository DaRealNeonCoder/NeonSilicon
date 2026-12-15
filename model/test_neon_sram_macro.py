"""Unit and CLI tests for tools/neon_sram_macro.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.neon_sram_macro import PDKS, compute_metrics, generate_macro


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_sram_macro.py"

REQUIRED_SUMMARY_KEYS = {
    "macro_name",
    "pdk",
    "model_kind",
    "depth",
    "width",
    "ports",
    "capacity_kib",
    "width_um",
    "height_um",
    "area_um2",
    "access_time_ps",
    "setup_time_ps",
    "hold_time_ps",
    "read_energy_pj",
    "write_energy_pj",
    "leakage_uw",
    "max_freq_ghz",
}


def _assert_multiple(value: float, step: float, tol: float = 1e-9) -> None:
    quotient = value / step
    assert abs(quotient - round(quotient)) < tol, f"{value} is not a multiple of {step}"


@pytest.mark.parametrize(
    "pdk,expected_vdd,expected_bitcell,expected_eff,expected_pitch",
    [
        ("asap7", 0.70, 0.027, 0.68, 0.036),
        ("sky130", 1.80, 2.10, 0.62, 0.34),
    ],
)
def test_pdk_calibrated_proxy_metrics(
    tmp_path: Path,
    pdk: str,
    expected_vdd: float,
    expected_bitcell: float,
    expected_eff: float,
    expected_pitch: float,
) -> None:
    name = f"neongrid_kv_{pdk}"
    summary = generate_macro(
        name=name,
        depth=256,
        width=64,
        pdk=pdk,
        ports=1,
        out_dir=tmp_path,
    )

    assert REQUIRED_SUMMARY_KEYS.issubset(summary.keys())
    assert summary["macro_name"] == name
    assert summary["pdk"] == pdk
    assert summary["model_kind"] == "proxy_fakeram"
    assert summary["depth"] == 256
    assert summary["width"] == 64
    assert summary["ports"] == 1
    assert summary["capacity_kib"] == pytest.approx(2.0)
    assert summary["vdd_v"] == pytest.approx(expected_vdd)
    assert summary["bitcell_area_um2"] == pytest.approx(expected_bitcell)
    assert summary["array_efficiency"] == pytest.approx(expected_eff)
    assert summary["metal_pitch_um"] == pytest.approx(expected_pitch)
    assert summary["area_um2"] == pytest.approx(summary["width_um"] * summary["height_um"])
    assert summary["access_time_ps"] > 0
    assert summary["setup_time_ps"] > 0
    assert summary["hold_time_ps"] > 0
    assert summary["read_energy_pj"] > 0
    assert summary["write_energy_pj"] > summary["read_energy_pj"]
    assert summary["leakage_uw"] > 0
    assert summary["max_freq_ghz"] > 0


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
def test_monotonic_scaling_depth_and_width(pdk: str) -> None:
    depths = [64, 128, 256, 512, 1024]
    by_depth = [compute_metrics("m_d", d, 64, pdk, ports=1) for d in depths]
    for prev, curr in zip(by_depth, by_depth[1:]):
        assert curr.area_um2 > prev.area_um2
        assert curr.access_time_ps > prev.access_time_ps
        assert curr.read_energy_pj > prev.read_energy_pj
        assert curr.write_energy_pj > prev.write_energy_pj
        assert curr.leakage_uw > prev.leakage_uw
        assert curr.max_freq_ghz < prev.max_freq_ghz

    widths = [16, 32, 64, 128, 256]
    by_width = [compute_metrics("m_w", 256, w, pdk, ports=1) for w in widths]
    for prev, curr in zip(by_width, by_width[1:]):
        assert curr.area_um2 > prev.area_um2
        assert curr.access_time_ps > prev.access_time_ps
        assert curr.read_energy_pj > prev.read_energy_pj
        assert curr.write_energy_pj > prev.write_energy_pj
        assert curr.leakage_uw > prev.leakage_uw

    # ASAP7 access_time_ps scales linearly with sqrt(depth * width).
    if pdk == "asap7":
        m1 = compute_metrics("s1", 64, 64, "asap7")
        m2 = compute_metrics("s2", 256, 64, "asap7")
        m3 = compute_metrics("s3", 256, 256, "asap7")
        delta_12 = m2.access_time_ps - m1.access_time_ps
        delta_23 = m3.access_time_ps - m2.access_time_ps
        # sqrt(256*64)-sqrt(64*64)=64, sqrt(256*256)-sqrt(256*64)=128 => exact 2:1 ratio.
        assert delta_23 == pytest.approx(2.0 * delta_12, rel=1e-3)


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
def test_dual_port_overhead(pdk: str) -> None:
    p1 = compute_metrics("m_1p", 256, 64, pdk, ports=1)
    p2 = compute_metrics("m_2p", 256, 64, pdk, ports=2)
    assert p2.area_um2 > p1.area_um2
    assert p2.access_time_ps > p1.access_time_ps
    assert p2.read_energy_pj > p1.read_energy_pj
    assert p2.write_energy_pj > p1.write_energy_pj
    assert p2.leakage_uw > p1.leakage_uw


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
@pytest.mark.parametrize("depth,width,ports", [(1, 8, 1), (100, 32, 1), (8, 256, 1), (256, 64, 2)])
def test_grid_snapping_and_lef_geometry(
    tmp_path: Path, pdk: str, depth: int, width: int, ports: int
) -> None:
    spec = PDKS[pdk]
    name = f"sram_{pdk}_{depth}x{width}_p{ports}"
    summary = generate_macro(name, depth, width, pdk, ports=ports, out_dir=tmp_path)

    _assert_multiple(summary["width_um"], spec.snap_w_um)
    _assert_multiple(summary["height_um"], spec.snap_h_um)
    _assert_multiple(summary["width_um"], spec.mfg_grid_um)
    _assert_multiple(summary["height_um"], spec.mfg_grid_um)
    _assert_multiple(summary["width_um"], spec.site_w_um)
    _assert_multiple(summary["height_um"], spec.site_h_um)

    lef_text = (tmp_path / f"{name}.lef").read_text(encoding="utf-8")
    assert "VERSION 5.8 ;" in lef_text
    assert f"MACRO {name}" in lef_text
    assert "CLASS BLOCK ;" in lef_text
    assert f"SIZE {summary['width_um']:.3f} BY {summary['height_um']:.3f} ;" in lef_text
    assert "PIN clk" in lef_text
    assert "PIN ce_in" in lef_text
    assert "PIN we_in" in lef_text
    assert "PIN VDD" in lef_text
    assert "PIN VSS" in lef_text
    assert "OBS" in lef_text
    assert f"END {name}" in lef_text
    assert "END LIBRARY" in lef_text

    addr_bits = max(1, (depth - 1).bit_length())
    for i in range(addr_bits):
        assert f"PIN addr_in[{i}]" in lef_text
    for i in range(width):
        assert f"PIN wd_in[{i}]" in lef_text
        assert f"PIN rd_out[{i}]" in lef_text
    if ports == 2:
        assert "PIN clk_b" in lef_text
        assert "PIN ce_b_in" in lef_text
        assert "PIN we_b_in" in lef_text
        assert "PIN addr_b_in[0]" in lef_text
        assert f"PIN wd_b_in[{width - 1}]" in lef_text
        assert f"PIN rd_b_out[{width - 1}]" in lef_text

    rects = re.findall(r"RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+;", lef_text)
    assert len(rects) > 0
    for x0_s, y0_s, x1_s, y1_s in rects:
        x0, y0, x1, y1 = float(x0_s), float(y0_s), float(x1_s), float(y1_s)
        assert 0.0 <= x0 < x1 <= summary["width_um"] + 1e-9
        assert 0.0 <= y0 < y1 <= summary["height_um"] + 1e-9
        for coord in (x0, y0, x1, y1):
            _assert_multiple(coord, spec.mfg_grid_um)


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
@pytest.mark.parametrize("ports", [1, 2])
def test_liberty_and_sv_syntax_tokens(tmp_path: Path, pdk: str, ports: int) -> None:
    name = f"neongrid_wt_{pdk}_p{ports}"
    summary = generate_macro(name, depth=512, width=128, pdk=pdk, ports=ports, out_dir=tmp_path)

    lib_text = (tmp_path / f"{name}.lib").read_text(encoding="utf-8")
    assert lib_text.count("{") == lib_text.count("}")
    assert "technology (cmos);" in lib_text
    assert "time_unit :" in lib_text
    assert "voltage_unit :" in lib_text
    assert "capacitive_load_unit (" in lib_text
    assert "type (addr_bus)" in lib_text
    assert "type (data_bus)" in lib_text
    assert f"cell ({name})" in lib_text
    assert f"area : {summary['area_um2']:.6f};" in lib_text
    assert "pin (clk)" in lib_text
    assert "bus (addr_in)" in lib_text
    assert "bus (wd_in)" in lib_text
    assert "bus (rd_out)" in lib_text
    assert "timing_type : rising_edge;" in lib_text
    assert "cell_rise(CELL_TABLE)" in lib_text
    assert "cell_fall(CELL_TABLE)" in lib_text
    assert "internal_power()" in lib_text
    if ports == 2:
        assert "pin (clk_b)" in lib_text
        assert "bus (addr_b_in)" in lib_text
        assert "bus (wd_b_in)" in lib_text
        assert "bus (rd_b_out)" in lib_text

    sv_text = (tmp_path / f"{name}.sv").read_text(encoding="utf-8")
    assert f"module {name} #(" in sv_text
    assert "parameter int DEPTH  = 512" in sv_text
    assert "parameter int WIDTH  = 128" in sv_text
    assert "parameter int ADDR_W = 9" in sv_text
    for port in ("clk", "ce_in", "we_in", "addr_in", "wd_in", "rd_out"):
        assert port in sv_text
    if ports == 2:
        for port in ("clk_b", "ce_b_in", "we_b_in", "addr_b_in", "wd_b_in", "rd_b_out"):
            assert port in sv_text
    else:
        assert "clk_b" not in sv_text
    assert "endmodule" in sv_text


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        compute_metrics("1bad_name", 64, 32, "asap7")
    with pytest.raises(ValueError):
        compute_metrics("good_name", 0, 32, "asap7")
    with pytest.raises(ValueError):
        compute_metrics("good_name", 64, 0, "sky130")
    with pytest.raises(ValueError):
        compute_metrics("good_name", 64, 32, "gf180")
    with pytest.raises(ValueError):
        compute_metrics("good_name", 64, 32, "asap7", ports=3)


def test_cli_execution_into_tmp_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "macros"
    json_path = tmp_path / "reports" / "sram_summary.json"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--name",
        "kv_bank_256x64",
        "--depth",
        "256",
        "--width",
        "64",
        "--pdk",
        "asap7",
        "--ports",
        "2",
        "--out-dir",
        str(out_dir),
        "--json",
        str(json_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(json_path.read_text(encoding="utf-8"))

    assert stdout_data == file_data
    assert REQUIRED_SUMMARY_KEYS.issubset(stdout_data.keys())
    assert stdout_data["macro_name"] == "kv_bank_256x64"
    assert stdout_data["model_kind"] == "proxy_fakeram"
    assert stdout_data["ports"] == 2
    assert (out_dir / "kv_bank_256x64.lef").is_file()
    assert (out_dir / "kv_bank_256x64.lib").is_file()
    assert (out_dir / "kv_bank_256x64.sv").is_file()

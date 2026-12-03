"""pytest entry for the cocotb testbenches: builds each DUT and runs its test module.

    python -m pytest tb/run_tests.py -q              # RTL on Verilator (V2, V3)
    HDL_COVERAGE=1 ...                               # + Verilator line/toggle coverage (COVERAGE is cocotb's own knob)
    GLS=1 NETLIST=build/syn/tt_um_neon_mxdot.v ...   # V6: only the top test, on a netlist, Icarus
Counts are environment knobs (FMA_JOBS, DOT_BLOCKS, TOP_STREAMS, ...) with defaults sized
for a few minutes per test; regress uses the defaults.
"""
from __future__ import annotations

import glob
import os

import pytest

try:
    from cocotb_tools.runner import get_runner, get_results
except ImportError:  # cocotb 1.x
    from cocotb.runner import get_runner, get_results

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RTL = os.path.join(ROOT, "rtl")
BUILD = os.path.join(ROOT, "build", "sim")
GLS = os.environ.get("GLS", "0") == "1"
COVERAGE = os.environ.get("HDL_COVERAGE", "0") == "1"


def rtl(*names: str) -> list[str]:
    return [os.path.join(RTL, n) for n in names]


ALL_RTL = rtl("mxdot_lane.sv", "mxdot_dotpath.sv", "mxdot_fma.sv", "mxdot_core.sv", "mxdot_bist.sv", "tt_um_neon_mxdot.sv")


def run(top: str, sources: list[str], module: str, tag: str, params: dict | None = None,
        env: dict | None = None, sim: str | None = None, defines: dict | None = None) -> None:
    sim = sim or os.environ.get("SIM", "verilator")
    runner = get_runner(sim)
    bdir = os.path.join(BUILD, tag)
    build_args: list[str] = []
    if sim == "verilator":
        build_args = ["--public-flat-rw", "-Wno-fatal", "-Wno-lint", "-Wno-style"]
        if COVERAGE:
            build_args += ["--coverage-line", "--coverage-toggle"]
    else:
        build_args = ["-g2012"]
    runner.build(sources=sources, hdl_toplevel=top, parameters=params or {}, defines=defines or {},
                 build_args=build_args, build_dir=bdir, always=True, timescale=("1ns", "1ps"))
    e = {"COV_DIR": os.path.join(ROOT, "build", "cov")}
    e.update(env or {})
    xml = runner.test(hdl_toplevel=top, test_module=module, test_dir=HERE, build_dir=bdir,
                      extra_env=e, results_xml=os.path.join(bdir, "results.xml"))
    dat = os.path.join(HERE, "coverage.dat")   # Verilator writes it in the test directory
    if COVERAGE and os.path.exists(dat):
        os.replace(dat, os.path.join(bdir, "coverage.dat"))
    n, failed = get_results(xml)
    assert n > 0 and failed == 0, f"{module} on {top}: {failed} of {n} tests failed"


@pytest.mark.skipif(GLS, reason="RTL only")
def test_lane():
    run("mxdot_lane", rtl("mxdot_lane.sv"), "test_lane", "lane")


@pytest.mark.skipif(GLS, reason="RTL only")
def test_dotpath():
    run("mxdot_dotpath", rtl("mxdot_lane.sv", "mxdot_dotpath.sv"), "test_dotpath", "dotpath")


@pytest.mark.skipif(GLS, reason="RTL only")
def test_fma():
    run("mxdot_fma", rtl("mxdot_fma.sv"), "test_fma", "fma", params={"ROW_W": 1})


@pytest.mark.skipif(GLS, reason="RTL only")
@pytest.mark.parametrize("rows", [4, 3, 1])
def test_top(rows):
    env = {"ROWS": str(rows), "COV_STRICT": "1" if rows == 4 else "0"}
    if rows != 4:   # the full coverage run is R = 4; other R are smoke-and-random runs
        env.update({"TOP_STREAMS": "15", "TOP_RESETS": "4", "ENGINE_N": str(rows)})
    run("tt_um_neon_mxdot", ALL_RTL, "test_top", f"top_r{rows}", params={"ROWS": rows}, env=env)


@pytest.mark.skipif(not GLS, reason="set GLS=1 and NETLIST=<file> for gate-level runs")
def test_top_gls():
    netlist = os.environ["NETLIST"]
    pdk = os.environ["PDK_ROOT"]
    cells = os.path.join(pdk, "sky130A", "libs.ref", "sky130_fd_sc_hd", "verilog")
    sources = [os.path.join(cells, "primitives.v"), os.path.join(cells, "sky130_fd_sc_hd.v"), netlist]
    env = {"GLS": "1", "ROWS": "4", "TOP_STREAMS": os.environ.get("TOP_STREAMS", "6"),
           "TOP_RESETS": os.environ.get("TOP_RESETS", "2"), "ENGINE_N": "4", "ENGINE_K": "320"}
    tag = "gls_" + os.path.splitext(os.path.basename(netlist))[0]
    run("tt_um_neon_mxdot", sources, "test_top", tag, env=env, sim="icarus",
        defines={"FUNCTIONAL": 1, "UNIT_DELAY": "#1"})


def teardown_module(module):
    # merge Verilator coverage files if any were written
    dats = glob.glob(os.path.join(BUILD, "*", "coverage.dat"))
    if dats:
        os.makedirs(os.path.join(ROOT, "build", "cov"), exist_ok=True)
        os.system("verilator_coverage --write " + os.path.join(ROOT, "build", "cov", "merged.dat")
                  + " " + " ".join(dats))

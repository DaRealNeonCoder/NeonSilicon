#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/tools/oss-cad-suite/bin:$HOME/tools/mxdot-venv/bin:$PATH"
unset VERILATOR_ROOT
PY="$HOME/tools/mxdot-venv/bin/python"
LIB="$HOME/tools/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"

echo "=== 1. router_top4 (gpt-oss-20b Top-4 of 32 MoE Router) ==="
cd "$ROOT"
verilator --lint-only -Wall --top-module router_top4 rtl/moe/router_top4.sv
(cd formal && sby -f router_top4.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/moe/router_top4.sv"],
    hdl_toplevel="router_top4",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/router_top4",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="router_top4",
    test_module="test_router_top4",
    test_dir="tb",
    build_dir="build/sim/router_top4",
    results_xml="build/sim/router_top4/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"router_top4 failed: {f}/{n}"
print(f"router_top4 cocotb: {n} passed")
EOF
mkdir -p build/syn_router
yosys -q -l build/syn_router/synth.log -p "read_liberty -lib $LIB; read_verilog -sv rtl/moe/router_top4.sv; synth -top router_top4; dfflibmap -liberty $LIB; abc -liberty $LIB -D 10000; opt_clean; tee -o build/syn_router/area.txt stat -liberty $LIB"
tail -n 10 build/syn_router/area.txt
grep -E "Delay =" build/syn_router/synth.log | tail -n 3 || true

echo "=== 2. M7 mxdot_wide_array (P=32 lanes x R=16 rows = 512 MACs/cycle) ==="
cd "$ROOT/neon_mxdot"
verilator --lint-only -Wall --top-module mxdot_wide_array rtl/mxdot_lane.sv rtl/mxdot_wide_row.sv rtl/mxdot_wide_array.sv
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/mxdot_lane.sv", "rtl/mxdot_wide_row.sv", "rtl/mxdot_wide_array.sv"],
    hdl_toplevel="mxdot_wide_array",
    parameters={"ROWS": 16},
    build_args=["-Wno-fatal"],
    build_dir="build/sim/wide_array",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="mxdot_wide_array",
    test_module="test_wide_array",
    test_dir="tb",
    build_dir="build/sim/wide_array",
    results_xml="build/sim/wide_array/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"wide_array failed: {f}/{n}"
print(f"mxdot_wide_array (P=32, R=16) cocotb: {n} passed")
EOF
LIB="$LIB" OUT=build/syn_wide yosys -q -l build/syn_wide.log -c syn/synth_wide.tcl
tail -n 10 build/syn_wide/area.txt
grep -E "Delay =" build/syn_wide.log | tail -n 5 || true

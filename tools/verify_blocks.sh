#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/tools/oss-cad-suite/bin:$HOME/tools/mxdot-venv/bin:/usr/local/bin:/usr/bin:/bin"
unset VERILATOR_ROOT
PY="$HOME/tools/mxdot-venv/bin/python"
LIB="$HOME/tools/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
cd "$ROOT"

echo "=== 1. swiglu_pwl64 (64-seg PWL Clamped SwiGLU) ==="
verilator --lint-only -Wall --top-module swiglu_pwl64 rtl/act/swiglu_pwl64.sv
(cd formal && sby -f swiglu_pwl64.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/act/swiglu_pwl64.sv"],
    hdl_toplevel="swiglu_pwl64",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/swiglu_pwl64",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="swiglu_pwl64",
    test_module="test_swiglu_pwl64",
    test_dir="tb",
    build_dir="build/sim/swiglu_pwl64",
    results_xml="build/sim/swiglu_pwl64/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"swiglu_pwl64 failed: {f}/{n}"
print(f"swiglu_pwl64 cocotb: {n} passed")
EOF

echo "=== 2. rmsnorm_lut (8-bit LUT + 2-Newton FP32 RMSNorm) ==="
verilator --lint-only -Wall --top-module rmsnorm_lut rtl/norm/rmsnorm_lut.sv
(cd formal && sby -f rmsnorm_lut.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/norm/rmsnorm_lut.sv"],
    hdl_toplevel="rmsnorm_lut",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/rmsnorm_lut",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="rmsnorm_lut",
    test_module="test_rmsnorm_lut",
    test_dir="tb",
    build_dir="build/sim/rmsnorm_lut",
    results_xml="build/sim/rmsnorm_lut/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"rmsnorm_lut failed: {f}/{n}"
print(f"rmsnorm_lut cocotb: {n} passed")
EOF
echo "=== BOTH BLOCKS VERIFIED ==="

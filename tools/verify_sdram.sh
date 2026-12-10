#!/usr/bin/env bash
# Verify rtl/mem/sdram_ctrl.sv: lint, formal, cocotb vs the chip model, synth.
set -euo pipefail

export PATH="$HOME/tools/mxdot-venv/bin:$HOME/tools/oss-cad-suite/bin:/opt/oss-cad-suite/bin:/usr/local/bin:/usr/bin:/bin"
unset VERILATOR_ROOT
PY="$HOME/tools/mxdot-venv/bin/python"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
cd "$ROOT"

echo "=== sdram_ctrl: lint ==="
verilator --lint-only -Wall --top-module sdram_ctrl rtl/mem/sdram_ctrl.sv
echo "lint clean"

echo "=== sdram_ctrl: formal (k-induction) ==="
(cd formal && sby -f sdram_ctrl.sby)

echo "=== sdram_ctrl: cocotb (Verilator + Python chip model) ==="
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results

r = get_runner("verilator")
r.build(
    sources=["rtl/mem/sdram_ctrl.sv"],
    hdl_toplevel="sdram_ctrl",
    build_args=["-Wno-fatal"],
    build_dir="tb/build/sim/sdram_ctrl",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="sdram_ctrl",
    test_module="test_sdram_ctrl",
    test_dir="tb",
    build_dir="tb/build/sim/sdram_ctrl",
    results_xml="tb/build/sim/sdram_ctrl/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"sdram_ctrl failed: {f}/{n}"
print(f"sdram_ctrl cocotb: {n} passed, 0 failed")
EOF

echo "=== sdram_ctrl: generic synthesis (Yosys) ==="
mkdir -p build
yosys -q -l build/synth_sdram_ctrl.log \
  -p "read_verilog -sv rtl/mem/sdram_ctrl.sv; synth -top sdram_ctrl; tee -o build/synth_sdram_ctrl.txt stat"
grep -E 'Number of cells|Number of wires|Number of wire bits' build/synth_sdram_ctrl.txt | head -3

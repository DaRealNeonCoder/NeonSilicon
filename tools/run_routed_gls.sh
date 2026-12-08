#!/usr/bin/env bash
# Run post-PnR routed gate-level simulation (Icarus + sky130_fd_sc_hd) on a hardened block.
# Usage: tools/run_routed_gls.sh <tt_um_neon_mxdot|swiglu_pwl64|rmsnorm_lut|router_top4|rope_yarn|online_softmax_sink> <netlist.nl.v>
set -euo pipefail

export PATH="$HOME/tools/mxdot-venv/bin:$HOME/tools/oss-cad-suite/bin:/opt/oss-cad-suite/bin:/usr/local/bin:/usr/bin:/bin"
export PDK_ROOT="${PDK_ROOT:-$HOME/tools/pdk}"
if [ -f /lib/x86_64-linux-gnu/libexpat.so.1 ]; then
    export LD_PRELOAD=/lib/x86_64-linux-gnu/libexpat.so.1
fi
PY="$HOME/tools/mxdot-venv/bin/python"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
CELLS="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog"

BLOCK="${1:?block name required}"
NETLIST="${2:?netlist path required}"

if [ "$BLOCK" = "tt_um_neon_mxdot" ]; then
    cd "$ROOT/neon_mxdot"
    GLS=1 NETLIST="$NETLIST" "$PY" -m pytest tb/run_tests.py -k test_top_gls -v
    exit 0
fi

cd "$ROOT"
case "$BLOCK" in
    swiglu_pwl64)        TEST_MOD="test_swiglu_pwl64"        ;;
    rmsnorm_lut)         TEST_MOD="test_rmsnorm_lut"         ;;
    router_top4)         TEST_MOD="test_router_top4"         ;;
    rope_yarn)           TEST_MOD="test_rope_yarn"           ;;
    online_softmax_sink) TEST_MOD="test_online_softmax_sink" ;;
    *) echo "Unknown block: $BLOCK" >&2; exit 1 ;;
esac

BLOCK="$BLOCK" TEST_MOD="$TEST_MOD" NETLIST="$NETLIST" CELLS="$CELLS" "$PY" - <<'EOF'
import os
from cocotb_tools.runner import get_runner, get_results

block = os.environ["BLOCK"]
test_mod = os.environ["TEST_MOD"]
netlist = os.environ["NETLIST"]
cells = os.environ["CELLS"]

r = get_runner("icarus")
bdir = f"build/sim/gls_{block}"
r.build(
    sources=[
        os.path.join(cells, "primitives.v"),
        os.path.join(cells, "sky130_fd_sc_hd.v"),
        netlist,
    ],
    hdl_toplevel=block,
    defines={"FUNCTIONAL": 1, "UNIT_DELAY": "#1"},
    build_args=["-g2012"],
    build_dir=bdir,
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel=block,
    test_module=test_mod,
    test_dir="tb",
    build_dir=bdir,
    results_xml=os.path.join(bdir, "results.xml"),
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"GLS {block} failed: {f}/{n}"
print(f"POST-PNR ROUTED GLS {block}: {n}/{n} PASSED")
EOF

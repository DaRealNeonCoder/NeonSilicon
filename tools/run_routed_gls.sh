#!/usr/bin/env bash
# Run post-PnR routed gate-level simulation (Icarus + sky130_fd_sc_hd) and/or
# Verilator X-prop reset verification on a hardened NeonSilicon block.
#
# Backwards-compatible positional usage (functional unit-delay GLS):
#   tools/run_routed_gls.sh <block> <netlist.nl.v>
#
# Phase B2 SDF-annotated timing GLS & X-prop usage:
#   tools/run_routed_gls.sh [--sdf <corner.sdf>] [--corner <ff|ss|tt|min|max|nom>]
#                           [--run-dir <dir>] [--xprop]
#                           [--clock-period-ns <ns>] [--input-delay-ns <ns>]
#                           [--build-dir <dir>]
#                           [--json-out <report.json>]
#                           <block> [<netlist.nl.v>]
#
# Supported blocks:
#   tt_um_neon_mxdot, swiglu_pwl64, rmsnorm_lut, router_top4, rope_yarn,
#   online_softmax_sink, vec_add_fp32, gpt_oss_top, sdram_ctrl, weight_dma,
#   layer_sequencer, kv_cache_ring
set -euo pipefail

# Preserve a caller's sourced toolchain and its matching VERILATOR_ROOT.
export PATH="$HOME/tools/mxdot-venv/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}:$HOME/tools/oss-cad-suite/bin:/opt/oss-cad-suite/bin:/opt/oss-cad-suite/py3bin"
export PDK_ROOT="${PDK_ROOT:-$HOME/tools/pdk}"
if [ -f /lib/x86_64-linux-gnu/libexpat.so.1 ]; then
    export LD_PRELOAD=/lib/x86_64-linux-gnu/libexpat.so.1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CELLS="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog"

# Pick a Python with cocotb available (prefer mxdot-venv, then oss-cad-suite, then PATH python3)
PY=""
for cand in "$HOME/tools/mxdot-venv/bin/python" "/opt/oss-cad-suite/py3bin/python3" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        if "$cand" -c "import cocotb" >/dev/null 2>&1; then
            PY="$cand"
            break
        fi
    fi
done
if [ -z "$PY" ]; then
    PY="$(command -v python3 || echo "$HOME/tools/mxdot-venv/bin/python")"
fi

usage() {
    cat <<'USAGE'
Usage:
  tools/run_routed_gls.sh <block> <netlist.nl.v>
  tools/run_routed_gls.sh [options] <block> [<netlist.nl.v>]

Options:
  --sdf <path.sdf>          Run SDF-annotated timing GLS via tools/neon_sdf_gls.py
  --corner <ff|ss|tt>       Timing corner (min/ff, max/ss, nom/tt)
  --run-dir <dir>           Post-route run dir (used with --sdf auto-gen or SDC lookup)
  --xprop                   Run Verilator --x-initial unique --x-assign unique reset check
  --clock-period-ns <ns>    Override clock period in ns (default: from SDC or 20.0)
  --input-delay-ns <ns>     Override wrapper input delay in ns (default: from SDC or 4.0)
  --build-dir <dir>        SDF and simulation output directory (default: build/gls_sdf)
  --sdf-timeout <seconds>  Icarus build and simulation budget per corner (default: 600)
  --json-out <path.json>    Write Gate-10-compatible JSON report
  -h, --help                Show this help message

Blocks:
  tt_um_neon_mxdot, swiglu_pwl64, rmsnorm_lut, router_top4, rope_yarn,
  online_softmax_sink, vec_add_fp32, gpt_oss_top, sdram_ctrl, weight_dma,
  layer_sequencer, kv_cache_ring
USAGE
}

SDF_PATH=""
CORNER=""
RUN_DIR=""
XPROP=0
CLK_NS=""
IN_DELAY_NS=""
BUILD_DIR=""
SDF_TIMEOUT=""
JSON_OUT=""
POSITIONAL=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --sdf)
            SDF_PATH="${2:?--sdf requires a file path}"
            shift 2
            ;;
        --corner)
            CORNER="${2:?--corner requires a corner name (ff|ss|tt|min|max|nom)}"
            shift 2
            ;;
        --run-dir)
            RUN_DIR="${2:?--run-dir requires a directory path}"
            shift 2
            ;;
        --xprop)
            XPROP=1
            shift
            ;;
        --clock-period-ns)
            CLK_NS="${2:?--clock-period-ns requires a numeric value}"
            shift 2
            ;;
        --input-delay-ns)
            IN_DELAY_NS="${2:?--input-delay-ns requires a numeric value}"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="${2:?--build-dir requires a directory path}"
            shift 2
            ;;
        --sdf-timeout)
            SDF_TIMEOUT="${2:?--sdf-timeout requires seconds}"
            shift 2
            ;;
        --json-out)
            JSON_OUT="${2:?--json-out requires a file path}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

BLOCK="${POSITIONAL[0]:-}"
NETLIST="${POSITIONAL[1]:-}"

if [ -z "$BLOCK" ]; then
    echo "Error: block name required" >&2
    usage >&2
    exit 1
fi

# Validate block name and map to cocotb test module
case "$BLOCK" in
    tt_um_neon_mxdot)    TEST_MOD="test_top"                 ;;
    swiglu_pwl64)        TEST_MOD="test_swiglu_pwl64"        ;;
    rmsnorm_lut)         TEST_MOD="test_rmsnorm_lut"         ;;
    router_top4)         TEST_MOD="test_router_top4"         ;;
    rope_yarn)           TEST_MOD="test_rope_yarn"           ;;
    online_softmax_sink) TEST_MOD="test_online_softmax_sink" ;;
    vec_add_fp32)        TEST_MOD="test_vec_add_fp32"        ;;
    gpt_oss_top)         TEST_MOD="test_gpt_oss_top"         ;;
    sdram_ctrl)          TEST_MOD="test_sdram_ctrl"          ;;
    weight_dma)          TEST_MOD="test_weight_dma"          ;;
    layer_sequencer)     TEST_MOD="test_layer_sequencer"     ;;
    kv_cache_ring)       TEST_MOD="test_kv_cache_ring"       ;;
    *)
        echo "Unknown block: $BLOCK" >&2
        exit 1
        ;;
esac

# Phase B2 path: delegate to the SDF driver whenever timing GLS options are supplied.
if [ -n "$SDF_PATH$CORNER$RUN_DIR$CLK_NS$IN_DELAY_NS$BUILD_DIR$SDF_TIMEOUT$JSON_OUT" ] || [ "$XPROP" -eq 1 ]; then
    CMD=("$PY" "$ROOT/tools/neon_sdf_gls.py" "--block" "$BLOCK")
    if [ -n "$NETLIST" ]; then
        CMD+=("--netlist" "$NETLIST")
    fi
    if [ -n "$SDF_PATH" ]; then
        CMD+=("--sdf" "$SDF_PATH")
    fi
    if [ -n "$CORNER" ]; then
        CMD+=("--corners" "$CORNER")
    fi
    if [ -n "$RUN_DIR" ]; then
        CMD+=("--run-dir" "$RUN_DIR")
    fi
    if [ "$XPROP" -eq 1 ]; then
        if [ -z "$SDF_PATH" ] && [ -z "$NETLIST" ] && [ -z "$RUN_DIR" ]; then
            CMD+=("--xprop-only")
        else
            CMD+=("--xprop")
        fi
    fi
    if [ -n "$CLK_NS" ]; then
        CMD+=("--clock-period-ns" "$CLK_NS")
    fi
    if [ -n "$IN_DELAY_NS" ]; then
        CMD+=("--input-delay-ns" "$IN_DELAY_NS")
    fi
    if [ -n "$BUILD_DIR" ]; then
        CMD+=("--build-dir" "$BUILD_DIR")
    fi
    if [ -n "$SDF_TIMEOUT" ]; then
        CMD+=("--sdf-timeout" "$SDF_TIMEOUT")
    fi
    if [ -n "$JSON_OUT" ]; then
        CMD+=("--json-out" "$JSON_OUT")
    fi
    cd "$ROOT"
    exec "${CMD[@]}"
fi

# Legacy positional functional unit-delay GLS path: <block> <netlist.nl.v>
if [ -z "$NETLIST" ]; then
    echo "Error: netlist path required for functional GLS (or pass --sdf / --xprop)" >&2
    exit 1
fi

if [ "$BLOCK" = "tt_um_neon_mxdot" ]; then
    cd "$ROOT/neon_mxdot"
    GLS=1 NETLIST="$NETLIST" "$PY" -m pytest tb/run_tests.py -k test_top_gls -v
    exit 0
fi

cd "$ROOT"
PYTHONPATH="$ROOT:$ROOT/tb:${PYTHONPATH:-}" \
BLOCK="$BLOCK" TEST_MOD="$TEST_MOD" NETLIST="$NETLIST" CELLS="$CELLS" "$PY" - <<'EOF'
import os
try:
    from cocotb_tools.runner import get_runner, get_results
except ImportError:
    from cocotb.runner import get_runner, get_results

block = os.environ["BLOCK"]
test_mod = os.environ["TEST_MOD"]
netlist = os.environ["NETLIST"]
cells = os.environ["CELLS"]

r = get_runner("icarus")
bdir = os.path.abspath(f"build/sim/gls_{block}")
r.build(
    sources=[
        os.path.join(cells, "primitives.v"),
        os.path.join(cells, "sky130_fd_sc_hd.v"),
        os.path.abspath(netlist),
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
    test_dir=os.path.abspath("tb"),
    build_dir=bdir,
    extra_env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    results_xml=os.path.join(bdir, "results.xml"),
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"GLS {block} failed: {f}/{n}"
print(f"POST-PNR ROUTED GLS {block}: {n}/{n} PASSED")
EOF

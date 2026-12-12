#!/usr/bin/env bash
# Benchmark NeonSilicon RTL blocks on ASAP7 (7nm FinFET RVT TT) via Yosys + ABC.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source env.sh

ASAP7_DIR="${ASAP7_DIR:-$HOME/.cache/asap7}"
L_SEQ="$ASAP7_DIR/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
L_SIM="$ASAP7_DIR/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib"
L_INV="$ASAP7_DIR/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib"
BASE_URL="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/asap7/lib/NLDM"

mkdir -p "$ASAP7_DIR"
if [[ ! -f "$L_SEQ" ]]; then
    curl -sSL -o "$L_SEQ" "$BASE_URL/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
fi
if [[ ! -f "$L_SIM" ]]; then
    curl -sSL "$BASE_URL/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz" | gunzip -c > "$L_SIM"
fi
if [[ ! -f "$L_INV" ]]; then
    curl -sSL "$BASE_URL/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz" | gunzip -c > "$L_INV"
fi

run_one() {
    local name="$1"; shift
    local top="$1"; shift
    local chp="$1"; shift
    local files="$*"

    cat <<YS > "$ASAP7_DIR/run_${name}.ys"
read_verilog -sv $files
$chp
synth -top $top -flatten
dfflibmap -liberty $L_SEQ
abc -D 300 -liberty $L_SIM -liberty $L_INV -script +strash;ifraig;dch;map;topo;stime
opt_clean
stat -liberty $L_SIM -liberty $L_INV -liberty $L_SEQ
YS
    echo "=== $name ($top) ==="
    yosys -s "$ASAP7_DIR/run_${name}.ys" 2>&1 | grep -E "Delay =|Chip area|sequential" | tail -n 5
}

run_one vec_add_p1 vec_add_fp32 "chparam -set PIPE_STAGES 1 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one vec_add_p2 vec_add_fp32 "chparam -set PIPE_STAGES 2 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one rms_pipe   rmsnorm_scale_pipe "" rtl/norm/rmsnorm_scale_pipe.sv
run_one mxdot_row  mxdot_wide_row "" neon_mxdot/rtl/mxdot_lane.sv neon_mxdot/rtl/mxdot_wide_row.sv
run_one swiglu     swiglu_pwl64 "" rtl/act/swiglu_pwl64.sv
run_one dma_burst  weight_dma_burst "" rtl/mem/weight_dma_burst.sv

#!/usr/bin/env bash
# Benchmark NeonSilicon RTL blocks on ASAP7 RVT TT via Yosys + ABC.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
source tools/asap7_assets.sh
asap7_assets synth

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

run_one() {
    local name="$1"; shift
    local top="$1"; shift
    local chp="$1"; shift
    local files="$*"
    local script="$work/${name}.ys" log="$work/${name}.log"

    cat > "$script" <<YS
read_verilog -sv $files
$chp
synth -top $top -flatten
dfflibmap -liberty "$ASAP7_SEQ"
abc -D 300 $ASAP7_COMB_ARGS -script +strash;ifraig;dch;map;topo;stime
opt_clean
stat $ASAP7_COMB_ARGS -liberty "$ASAP7_SEQ"
YS
    echo "=== $name ($top) ==="
    if ! yosys -s "$script" > "$log" 2>&1; then
        tail -30 "$log" >&2
        return 1
    fi
    grep -E 'Delay =|Chip area|sequential' "$log" | tail -n 5
}

run_one vec_add_p1 vec_add_fp32 "chparam -set PIPE_STAGES 1 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one vec_add_p2 vec_add_fp32 "chparam -set PIPE_STAGES 2 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one rms_pipe   rmsnorm_scale_pipe "" rtl/norm/rmsnorm_scale_pipe.sv
run_one mxdot_row  mxdot_wide_row "" neon_mxdot/rtl/mxdot_lane.sv neon_mxdot/rtl/mxdot_wide_row.sv
run_one swiglu     swiglu_pwl64 "" rtl/act/swiglu_pwl64.sv
run_one dma_burst  weight_dma_burst "" rtl/mem/weight_dma_burst.sv

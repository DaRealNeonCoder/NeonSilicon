#!/usr/bin/env bash
# Benchmark NeonSilicon RTL blocks on ASAP7 RVT TT via Yosys + ABC.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
source tools/asap7_assets.sh
asap7_assets synth

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Prefer yosys-slang (read_slang) when the plugin is available; fall back to
# read_verilog -sv. The probe only inspects Yosys help, so a missing plugin
# does not abort the benchmark.
use_slang=0
if yosys -m slang -p 'help' 2>&1 | grep read_slang >/dev/null; then
    use_slang=1
fi
echo "INFO: yosys frontend: $([[ $use_slang == 1 ]] && echo read_slang || echo read_verilog-sv)"

run_one() {
    local name="$1"; shift
    local top="$1"; shift
    local chp="$1"; shift
    local files="$*"
    local script="$work/${name}.ys" log="$work/${name}.log"
    local read_cmd
    local slang_ok=$use_slang

    # read_slang lowers weight_dma_burst's FIFO memory to registers, giving a
    # 3.6x slower mapped delay (10.3 ns vs 2.8 ns) than read_verilog -sv.
    # Keep the legacy frontend for this block so its benchmark stays comparable.
    if [[ $name == dma_burst ]]; then
        slang_ok=0
    fi

    if [[ $slang_ok == 1 && $chp == chparam* ]]; then
        # read_slang elaborates the top itself, so translate Yosys chparam
        # settings into -G overrides.
        local slang_args=(--top "$top")
        local parts
        read -ra parts <<< "$chp"
        local i
        for ((i = 1; i + 2 < ${#parts[@]}; i += 3)); do
            if [[ ${parts[i]} == -set ]]; then
                slang_args+=(-G "${parts[i + 1]}=${parts[i + 2]}")
            fi
        done
        read_cmd="read_slang ${slang_args[*]} $files"
    elif [[ $slang_ok == 1 ]]; then
        read_cmd="read_slang --top $top $files"
    else
        read_cmd="read_verilog -sv $files"
        [[ -n $chp ]] && read_cmd+=$'\n'"$chp"
    fi

    cat > "$script" <<YS
$read_cmd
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

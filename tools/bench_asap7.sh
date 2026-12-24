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
    local synth_flags=""
    local summary_lines=5
    local sizing=""
    if [[ $name == quant_pipe || $name == dual_row || $name == dual_tile || $name == loop_gate* || $name == sequencer ]]; then
        sizing="buffer;upsize;dnsize;"
    fi
    if [[ $name == glm54_simd || $name == glm54_rope || $name == glm54_dsa ]]; then
        slang_ok=0
        synth_flags=-noshare
        sizing="buffer;upsize;dnsize;"
    fi
    # Avoid quadratic SAT sharing across independent quantizer lanes.
    if [[ $top == act_quant_mxfp8* || $top == mxdot_dual_* ]]; then synth_flags=-noshare; fi

    # read_slang lowers weight_dma_burst's FIFO memory to registers, giving a
    # 3.6x slower mapped delay (10.3 ns vs 2.8 ns) than read_verilog -sv.
    # Keep the legacy frontend for this block so its benchmark stays comparable.
    if [[ $name == dma_burst || $name == dual_tile ]]; then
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

    if [[ $name == dual_tile ]]; then
        # Map the repeated row once. ABC reports independent module delays.
        summary_lines=10
        echo "INFO: using read_verilog -sv to preserve the dot-row hierarchy"
        read_cmd+=$'\nsetattr -mod -set keep_hierarchy 1 mxdot_dual_row'
    fi
    if [[ $name == glm54_simd || $name == glm54_rope || $name == glm54_dsa ]]; then
        echo "INFO: mapping repeated modules separately with read_verilog -sv"
        read_cmd+=$'\nhierarchy -top '"$top"$'\nsetattr -mod -set keep_hierarchy 1 *'
    fi
    cat > "$script" <<YS
$read_cmd
synth -top $top -flatten $synth_flags
dfflibmap -liberty "$ASAP7_SEQ"
abc -D 300 $ASAP7_COMB_ARGS -script +strash;ifraig;dch;map;topo;${sizing}stime
opt_clean
stat $ASAP7_COMB_ARGS -liberty "$ASAP7_SEQ"
YS
    echo "=== $name ($top) ==="
    if ! yosys -s "$script" > "$log" 2>&1; then
        tail -30 "$log" >&2
        return 1
    fi
    if [[ $name == glm54_simd || $name == glm54_rope || $name == glm54_dsa ]]; then
        awk '/Executing DFFLIBMAP/{n=0}
             /Extracting gate netlist of module/{block[++n]=$0}
             /Delay =/{print block[++i]; print}
             /Chip area/{print}' "$log"
    else
        grep -E 'Delay =|Chip area|sequential' "$log" | tail -n "$summary_lines"
    fi
}

if [[ ${1:-} == glm54-indexer ]]; then
    run_one glm54_dsa dsa_lightning_indexer "" rtl/mx/e2m1_mul.sv glm54/rtl/mx/{e4m3_mul,mxdot_dual_row}.sv glm54/rtl/vec/{loop_add_pipe,glm54_mul25,glm54_mul_ftz}.sv glm54/rtl/attn/dsa_{dot_fp32,lightning_indexer}.sv
    exit
fi
if [[ ${1:-} == glm54-rope ]]; then
    run_one glm54_rope mla_rope_unit "" glm54/rtl/vec/glm54_{mul25,rope_pair,rope_sum,vec_queue}.sv \
        glm54/rtl/attn/mla_{phase_rom,phase,rope_lane,rope_unit}.sv
    exit 0
fi

if [[ ${1:-} == glm54-simd ]]; then
    run_one glm54_simd glm54_vec_simd "" glm54/rtl/mx/act_quant_mxfp8_pipe.sv glm54/rtl/vec/*.sv
    exit 0
fi

if [[ ${1:-} == glm54-sequencer ]]; then
    run_one sequencer stage_loop_sequencer "" glm54/rtl/glm54_pkg.sv glm54/rtl/ctrl/stage_loop_sequencer.sv
    exit 0
fi

if [[ ${1:-} == glm54-gate ]]; then
    run_one loop_gate_add vec_add_fp32 "chparam -set PIPE_STAGES 2 vec_add_fp32" rtl/norm/vec_add_fp32.sv
    run_one loop_gate loop_gate_unit "" glm54/rtl/vec/{loop_add_pipe,loop_gate_unit}.sv
    exit 0
fi

if [[ ${1:-} == glm54-tile ]]; then
    run_one dual_tile mxdot_dual_tile "" rtl/mx/e2m1_mul.sv glm54/rtl/mx/{e4m3_mul,mxdot_dual_row,mxdot_dual_tile}.sv
    exit 0
fi

if [[ ${1:-} == glm54-dot ]]; then
    run_one dual_row mxdot_dual_row "" rtl/mx/e2m1_mul.sv glm54/rtl/mx/{e4m3_mul,mxdot_dual_row}.sv
    exit 0
fi

if [[ ${1:-} == glm54-quant-pipe ]]; then
    run_one quant_pipe act_quant_mxfp8_pipe "" glm54/rtl/mx/act_quant_mxfp8_pipe.sv
    exit 0
fi

if [[ ${1:-} == glm54-mx ]]; then
    run_one e4m3_mul e4m3_mul "" glm54/rtl/mx/e4m3_mul.sv
    run_one act_quant_mxfp8 act_quant_mxfp8 "" glm54/rtl/mx/act_quant_mxfp8.sv
    exit 0
fi

run_one vec_add_p1 vec_add_fp32 "chparam -set PIPE_STAGES 1 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one vec_add_p2 vec_add_fp32 "chparam -set PIPE_STAGES 2 vec_add_fp32" rtl/norm/vec_add_fp32.sv
run_one rms_pipe   rmsnorm_scale_pipe "" rtl/norm/rmsnorm_scale_pipe.sv
run_one mxdot_row  mxdot_wide_row "" neon_mxdot/rtl/mxdot_lane.sv neon_mxdot/rtl/mxdot_wide_row.sv
run_one swiglu     swiglu_pwl64 "" rtl/act/swiglu_pwl64.sv
run_one dma_burst  weight_dma_burst "" rtl/mem/weight_dma_burst.sv

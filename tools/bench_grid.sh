#!/usr/bin/env bash
# Technology mapping on the full ASAP7 RVT TT cell library.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
source tools/asap7_assets.sh
asap7_assets synth

# Prefer yosys-slang (read_slang) when the plugin is available; fall back to
# read_verilog -sv.
use_slang=0
if yosys -m slang -p 'help' 2>&1 | grep read_slang >/dev/null; then
    use_slang=1
fi

mkdir -p build/grid
if (( $# == 0 )); then set -- mxdot_fma grid_acc; fi
for top in "$@"; do
    yosys_args=()
    synth_flags=
    abc_script='-script +strash;ifraig;dch;map;topo;stime'
    cleanup=
    case "$top" in
        grid_acc) src=rtl/mx/grid_acc.sv ;;
        mxdot_fma) src=neon_mxdot/rtl/mxdot_fma.sv ;;
        vec_add_fp32) src=rtl/norm/vec_add_fp32.sv ;;
        weight_dma_burst|sdram_ctrl) src=rtl/mem/$top.sv ;;
        mxdot_gemm_tile)
            src=rtl/mx/mxdot_gemm_tile.sv
            # The default 8 x 16 tile otherwise spends the run comparing
            # thousands of independent shifters for resource sharing.
            synth_flags=-noshare
            # The full tile exhausts ABC's standard map on the Colab build.
            if [[ ${ASAP7_GEMM_FAST:-0} == 1 ]]; then abc_script=-fast; fi ;;
        gpt_oss_top)
            # Purge after splitting so unused bits of live buses disappear.
            cleanup="opt_clean -purge"
            src=$(python3 -c 'import json
with open("asic/gpt_oss_top/config.json") as config:
    print(" ".join(f.removeprefix("dir::../../") for f in json.load(config)["VERILOG_FILES"]))')
            ;;
        *) echo "Unknown ASAP7 design: $top" >&2; exit 1 ;;
    esac
    # Match the LibreLane benchmark variants, including FIFO size and pipeline.
    params=()
    case "$top" in
        vec_add_fp32) params=(PIPE_STAGES=2) ;;
        weight_dma_burst) params=(DATA_W=32 MAX_OUTSTANDING=4) ;;
    esac
    # The A1 FMA route uses read_verilog. Slang emits dangling X assignments
    # here that OpenROAD interprets as an unroutable ground net (DRT-0305).
    if [[ $use_slang == 1 && $top != mxdot_fma ]]; then
        yosys_args=(-m slang)
        read_cmd="read_slang --top $top"
        for param in "${params[@]}"; do read_cmd+=" -G $param"; done
        read_cmd+=" $src"
    else
        read_cmd="read_verilog -sv $src"
        for param in "${params[@]}"; do
            read_cmd+=$'\n'"chparam -set ${param%=*} ${param#*=} $top"
        done
    fi
    echo "INFO: $top frontend: ${read_cmd%% *}"
    cat > "build/grid/$top.ys" <<END
$read_cmd
synth -top $top -flatten $synth_flags
dfflibmap -liberty "$ASAP7_SEQ"
abc -D 300 $ASAP7_COMB_ARGS $abc_script
opt_clean
stat $ASAP7_COMB_ARGS -liberty "$ASAP7_SEQ"
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
splitnets -ports
$cleanup
write_verilog -noattr -noexpr -nohex -nodec build/grid/$top.v
END
    yosys "${yosys_args[@]}" -s "build/grid/$top.ys" > "build/grid/$top.log"
    grep -E 'Delay =|Chip area' "build/grid/$top.log"
done

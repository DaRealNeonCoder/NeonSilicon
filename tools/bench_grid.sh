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
echo "INFO: yosys frontend: $([[ $use_slang == 1 ]] && echo read_slang || echo read_verilog-sv)"

mkdir -p build/grid
for src in neon_mxdot/rtl/mxdot_fma.sv rtl/mx/grid_acc.sv; do
    top=$(basename "$src" .sv)
    if [[ $use_slang == 1 ]]; then
        read_cmd="read_slang --top $top $src"
    else
        read_cmd="read_verilog -sv $src"
    fi
    cat > "build/grid/$top.ys" <<END
$read_cmd
synth -top $top -flatten
dfflibmap -liberty "$ASAP7_SEQ"
abc -D 300 $ASAP7_COMB_ARGS -script +strash;ifraig;dch;map;topo;stime
opt_clean
stat $ASAP7_COMB_ARGS -liberty "$ASAP7_SEQ"
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
splitnets -ports
write_verilog -noattr -noexpr -nohex -nodec build/grid/$top.v
END
    yosys -s "build/grid/$top.ys" > "build/grid/$top.log"
    grep -E 'Delay =|Chip area' "build/grid/$top.log"
done

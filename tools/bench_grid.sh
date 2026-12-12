#!/usr/bin/env bash
# Technology mapping only. Reuses the open ASAP7 libraries from bench_asap7.sh.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
lib=${ASAP7_DIR:-$HOME/.cache/asap7}
seq=$lib/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
simple=$lib/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib
inv=$lib/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib
mkdir -p build/grid
for src in neon_mxdot/rtl/mxdot_fma.sv rtl/mx/grid_acc.sv; do
    top=$(basename "$src" .sv)
    cat > "build/grid/$top.ys" <<END
read_verilog -sv $src
synth -top $top -flatten
dfflibmap -liberty $seq
abc -D 300 -liberty $simple -liberty $inv -script +strash;ifraig;dch;map;topo;stime
opt_clean
stat -liberty $simple -liberty $inv -liberty $seq
END
    yosys -s "build/grid/$top.ys" > "build/grid/$top.log"
    grep -E 'Delay =|Chip area' "build/grid/$top.log"
done

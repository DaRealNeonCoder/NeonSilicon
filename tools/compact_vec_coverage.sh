#!/usr/bin/env bash
# Isolated candidate. Run from the repo in WSL, using previously measured
# RMSNorm coverage from the unchanged RTL. No toggle filtering or exclusions.
set -eo pipefail
source env.sh
export PATH="$HOME/tools/mxdot-venv/bin:$PATH"
root=$PWD
d=$(mktemp -d "$root/build/compact_vec.XXXXXXXX")
echo "$d"
mkdir -p "$d"/{tb,rtl/norm,raw}
cp tb/test_vec_add_fp32.py "$d/tb/"
cp build/coverage_pt2_norm/raw/rmsnorm_lut__*.dat "$d/raw"
rtl=rtl/norm/vec_add_fp32.sv
cp "$rtl" "$d/$rtl"
cd "$d"
patch -p1 < "$root/tools/compact_vec.patch"
for p in 1 2; do
    cat >"equiv$p.ys" <<EOF
read_verilog -sv $root/$rtl
chparam -set PIPE_STAGES $p vec_add_fp32
prep -top vec_add_fp32
async2sync
opt
rename vec_add_fp32 gold
design -stash reference
read_verilog -sv $rtl
chparam -set PIPE_STAGES $p vec_add_fp32
prep -top vec_add_fp32
async2sync
opt
rename vec_add_fp32 gate
design -copy-from reference gold
equiv_make gold gate equiv
hierarchy -top equiv
equiv_simple
equiv_induct -seq 3
equiv_status -assert
EOF
    yosys -ql "equiv$p.log" "equiv$p.ys"
done
export PYTHONPATH="$root:${PYTHONPATH:-}" COVERAGE=1 SIM=verilator NEON_COVERAGE_DIR="$d/raw"
while (( $(awk '/MemAvailable:/{print $2}' /proc/meminfo) < 615000 )); do sleep 30; done
mkdir bin
# Cocotb passes an explicit make -j value, overriding MAKEFLAGS.
printf '#!/bin/bash\nexec "%s" "$@" -j1\n' "$(command -v make)" >bin/make
chmod +x bin/make
export PATH="$d/bin:$PATH"
python -m pytest -q tb/test_vec_add_fp32.py
python "$root/tools/neon_verif.py" --raw-dir raw --out-dir report --repo-root "$root" \
    --min-line-pct 95 --min-toggle-pct 95 -o summary.json

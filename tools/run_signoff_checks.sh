#!/usr/bin/env bash
# Serial WSL follow-up for routed simulation, coverage and ATPG.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PATH="$HOME/tools/mxdot-venv/bin:$PATH"
out=$(mktemp -d "$PWD/build/checks.XXXXXXXX")
echo "$out"
stage() {
    local name=$1 rc=0
    shift
    "$@" >"$out/$name.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$name" "$rc" | tee -a "$out/status.tsv"
}
stage b2 bash tools/run_b2_matrix.sh
stage dft timeout 1800 python3 tools/neon_dft.py dft --rtl rtl/moe/router_top4.sv \
    --top router_top4 --chains 4 --out-dir "$out/dft" --json "$out/router.json"
export SIM=verilator COVERAGE=1 NEON_COVERAGE_DIR="$out/raw"
for t in router_top4 kv_cache_ring swiglu_pwl64 rope_yarn online_softmax_sink; do
    stage "$t" timeout 1800 python3 -m pytest -q tools/test_block_coverage.py -k "$t"
done
stage coverage python3 tools/neon_verif.py --raw-dir "$out/raw" --out-dir "$out/coverage" -o "$out/coverage.json"
awk '$2 != 0 {exit 1}' "$out/status.tsv"

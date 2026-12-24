#!/usr/bin/env bash
# Run serially from the repository root with OSS CAD Suite on PATH.
set -eu
out=${B1_OUT:-build/lec/b1_inventory}
mkdir -p "$out"
if (( $# == 0 )); then
    set -- asic/router_top4/runs/latest \
        asic/sdram_ctrl/runs/RUN_2026-12-10_17-07-29 \
        asic/kv_cache_ring/runs/RUN_2026-12-09_16-09-17 \
        asic/rmsnorm_lut/runs/rms_a5_final \
        asic/swiglu_pwl64/runs/v1_sky130 \
        asic/online_softmax_sink/runs/latest \
        asic/rope_yarn/runs/latest
fi
status=0
for run in "$@"; do
    top=$(basename "$(dirname "$(dirname "$run")")")
    log=$(mktemp "$out/$top.XXXXXX.log")
    options=()
    if [[ $top == vec_add_fp32 ]]; then
        options+=(--vec-pipe2 --splitnets)
    fi
    echo "$run -> $log"
    if python3 tools/neon_lec.py --run-dir "$run" --jobs "${B1_JOBS:-2}" \
        --timeout "${B1_TIMEOUT:-180}" --output-dir "$out" "${options[@]}" >"$log" 2>&1; then
        echo "PASS $run"
    else
        echo "UNPROVEN $run (exit $?)"
        status=1
    fi
done
exit "$status"

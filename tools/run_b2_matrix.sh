#!/usr/bin/env bash
# Run with OSS CAD, STA, PDK_ROOT and Python with cocotb and numpy.
# B2_OUT selects the parent directory. Each invocation creates fresh evidence.
set -eo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 )); then
    set -- rmsnorm_lut layer_sequencer weight_dma sdram_ctrl kv_cache_ring \
        router_top4 swiglu_pwl64 rope_yarn online_softmax_sink tt_um_neon_mxdot
fi
mkdir -p "${B2_OUT:-build/b2_matrix}"
out=$(mktemp -d "${B2_OUT:-build/b2_matrix}/run.XXXXXXXX")
echo "Evidence in $out"
printf 'block\tstage\texit\trun\n' > "$out/status.tsv"
failed=0
declare -A routes
for block in "$@"; do
    [[ $block =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
    case "$block" in
        rmsnorm_lut) run=asic/rmsnorm_lut/runs/rms_a5_final ;;
        tt_um_neon_mxdot) run=asic/neon_mxdot/runs/m5_9corner_d4 ;;
        vec_add_fp32) run=asic/vec_add_fp32/runs/vec_a5_colab_v2 ;;
        *) run=asic/$block/runs/latest ;;
    esac
    if [[ ! -d $run/final/nl ]]; then
        if ! run=$(python3 -c 'import sys; from tools.neon_sdf_gls import find_latest_run_dir; print(find_latest_run_dir(sys.argv[1]))' "$block"); then
            printf '%s\tdiscovery\t1\tmissing\n' "$block" >> "$out/status.tsv"
            failed=1
            continue
        fi
    fi
    routes[$block]=$(realpath "$run")
done
# Keep each stage report independent of later failures and timeouts.
for stage in xprop ff ss; do
    for block in "$@"; do
        run=${routes[$block]}
        [[ -n $run ]] || continue
        opts=(--corners "$stage" --sdf-timeout "${B2_SDF_TIMEOUT:-3600}")
        if [[ $stage == xprop ]]; then
            opts=(--xprop-only --xprop-timeout "${B2_XPROP_TIMEOUT:-1500}")
        fi
        rc=0
        python3 tools/neon_sdf_gls.py --block "$block" --run-dir "$run" \
            --build-dir "$out" --json-out "$out/$block.$stage.json" "${opts[@]}" \
            > "$out/$block.$stage.log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\t%s\n' "$block" "$stage" "$rc" "$run" | tee -a "$out/status.tsv"
        if (( rc != 0 )); then failed=1; fi
    done
done
exit "$failed"

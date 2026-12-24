#!/usr/bin/env bash
# Run in WSL/Linux. Cache a pinned ASAP7 platform outside the repository.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source tools/asap7_assets.sh
asap7_assets route

road=${OPENROAD:-$(command -v openroad || true)}
if [[ -z $road ]]; then
    for path in /nix/store/*-openroad-????-??-??/bin/openroad; do
        if [[ -x $path ]]; then road=$path; break; fi
    done
fi
[[ -x $road ]] || { echo "Set OPENROAD to an OpenROAD executable" >&2; exit 1; }
road=$(realpath "$road")
export THREADS=${THREADS:-4}
export ASAP7_TIMING_ECO=${ASAP7_TIMING_ECO:-1}
export ASAP7_ROUTE_TT_ONLY=${ASAP7_ROUTE_TT_ONLY:-0}
export ASAP7_REPAIR_DESIGN=${ASAP7_REPAIR_DESIGN:-1}
[[ $ASAP7_REPAIR_DESIGN =~ ^[01]$ ]] || { echo 'ASAP7_REPAIR_DESIGN must be 0 or 1' >&2; exit 1; }
[[ $ASAP7_ROUTE_TT_ONLY =~ ^[01]$ ]] || { echo 'ASAP7_ROUTE_TT_ONLY must be 0 or 1' >&2; exit 1; }
[[ $ASAP7_TIMING_ECO =~ ^[01]$ ]] || { echo "ASAP7_TIMING_ECO must be 0 or 1" >&2; exit 1; }

if [[ ${GLOBAL_ONLY:-0} == 1 && ${STA_ONLY:-0} == 1 ]]; then
    echo 'STA_ONLY=1 requires detailed-route artifacts' >&2
    exit 1
fi

mkdir -p build
exec 9>build/.asap7-route.lock
flock -n 9 || { echo 'An ASAP7 route or extracted STA run is already active in this worktree' >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp tools/grid_{route,detailed_route,sta,constraints}.tcl tools/asap7_openroad.tcl "$work/"
if [[ ${STA_ONLY:-0} != 1 ]]; then bash tools/bench_grid.sh "$@"; fi

run_phase() {
    local out=$1 key=$2 script=$3; shift 3
    local artifacts=("$@")
    local attempt="$work/$TOP"
    mkdir -p "$out"
    if [[ ${FORCE_ROUTE:-0} == 0 && -f $out/$key.sha256 ]] &&
       (cd "$out" && sha256sum --status -c "$key.sha256"); then
        echo "Reusing verified $TOP $script"
        return
    fi
    echo "Running $TOP $script"
    if ! (cd "$attempt" && "$road" -no_init -exit -threads "$THREADS" \
        -metrics route_metrics.json "$work/$script") > "$out/attempt.log" 2>&1; then
        tail -30 "$out/attempt.log" >&2
        return 1
    fi
    grep -Fxq "NEON_DONE" "$out/attempt.log"
    local file
    for file in "${artifacts[@]}" route_metrics.json; do
        [[ -f $attempt/$file ]] || { echo "Missing $TOP artifact: $file" >&2; return 1; }
    done
    for file in "${artifacts[@]}" route_metrics.json; do
        cp "$attempt/$file" "$out/"
    done
    mv "$out/attempt.log" "$out/route.log"
    (cd "$out" && sha256sum route.log route_metrics.json "${artifacts[@]}" > "$key.sha256")
    grep -E 'period_min|worst slack|NEON_' "$out/route.log"
}

timing() {
    local corner
    local metric_files=("$out/route_metrics.json")
    if [[ -f $out/global_metrics.json ]]; then
        metric_files=(--detailed-metrics "$out/route_metrics.json" "$out/global_metrics.json")
    fi
    for corner in TT SS FF; do
        if ! (cd "$out" && ASAP7_CORNER=$corner "$road" -no_init -exit \
            -threads "$THREADS" -metrics "$work/sta_$corner.json" "$work/grid_sta.tcl") \
            > "$work/sta_$corner.log" 2>&1; then
            tail -30 "$work/sta_$corner.log" >&2
            return 1
        fi
        grep -Fxq 'NEON_DONE' "$work/sta_$corner.log"
    done
    if [[ -s $out/route_metrics.json ]]; then
        python3 tools/asap7_metrics.py "$out/metrics.json" "${metric_files[@]}" \
            "$work/sta_TT.json" "$work/sta_SS.json" "$work/sta_FF.json"
    fi
    for corner in TT SS FF; do
        cp "$work/sta_$corner.json" "$out/"
        mv "$work/sta_$corner.log" "$out/"
        echo "Extracted $TOP $corner"
        grep -E 'period_min|worst slack|NEON_' "$out/sta_$corner.log"
    done
    # Historical projection tools consume the standalone TT STA log.
    cp "$out/sta_TT.log" "$out/sta.log"
}

if (( $# == 0 )); then set -- grid_acc mxdot_fma; fi
for TOP in "$@"; do
    [[ $TOP =~ ^[a-zA-Z0-9_]+$ ]] || exit 1
    export TOP NETLIST="$root/build/grid/$TOP.v"
    out="$root/build/route/$TOP"
    if [[ ${STA_ONLY:-0} == 1 ]]; then timing; continue; fi
    mkdir "$work/$TOP"
    global="$root/build/global-route/$TOP"
    global_key=$({
        sha256sum "$NETLIST" "$root/tools/asap7_assets.sha256"
        (cd "$work" && sha256sum grid_route.tcl grid_constraints.tcl asap7_openroad.tcl)
        "$road" -version
        printf '%s\n' "$THREADS" "${ASAP7_SETUP_MARGIN_PS-default}" "$ASAP7_TIMING_ECO"
        printf '%s\n' "$ASAP7_ROUTE_TT_ONLY" "$ASAP7_REPAIR_DESIGN"
    } | sha256sum | cut -d' ' -f1)
    export NEON_PLACEMENT_DB="$global/placed-$global_key.odb"
    run_phase "$global" "$global_key" grid_route.tcl global.odb route.guide
    python3 tools/asap7_metrics.py "$global/metrics.json" "$global/route_metrics.json"
    if [[ ${GLOBAL_ONLY:-0} == 1 ]]; then continue; fi

    cp "$global/global.odb" "$global/route.guide" "$work/$TOP/"
    detailed_key=$({
        (cd "$global" && sha256sum global.odb route.guide)
        sha256sum tools/asap7_assets.sha256
        (cd "$work" && sha256sum grid_detailed_route.tcl asap7_openroad.tcl)
        "$road" -version
        printf '%s\n' "$THREADS"
    } | sha256sum | cut -d' ' -f1)
    run_phase "$out" "$detailed_key" grid_detailed_route.tcl \
        routed.def routed.odb routed.spef drc.rpt antenna.rpt
    cp "$global/route_metrics.json" "$out/global_metrics.json"
    timing
done

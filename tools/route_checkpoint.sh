#!/usr/bin/env bash
# Run from a trusted placement produced with the same ASAP7 assets.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 2 || ( $# == 3 && $2 == --resume-global ) ]] || {
    echo "Usage: bash tools/route_checkpoint.sh TOP placed.odb" >&2
    echo "   or: bash tools/route_checkpoint.sh TOP --resume-global restart-dir" >&2
    exit 1
}
[[ $1 =~ ^[a-zA-Z0-9_]+$ ]] || {
    echo "Invalid top module" >&2
    exit 1
}
export TOP=$1
source tools/asap7_assets.sh
asap7_assets route
tools=$PWD/tools
out=$PWD/build/route/$TOP
mkdir -p "$out"
exec 9>build/.asap7-route.lock
flock -n 9 || exit 1
road=$(realpath "${OPENROAD:-$(command -v openroad)}")
if [[ $# == 3 ]]; then
    run_dir=$(realpath "$3")
    [[ -s $run_dir/cts.json && -s $run_dir/global.odb && -s $run_dir/route.guide ]] || {
        echo "Missing checkpoint file in $run_dir" >&2
        exit 1
    }
    cd "$run_dir"
    export NEON_PHASE=global_route
    if ! grep -Fxq NEON_DONE global_metrics.log 2>/dev/null; then
        "$road" -no_init -exit -threads "${THREADS:-1}" -metrics global_route.json "$tools/grid_global_metrics.tcl" >global_metrics.log 2>&1
        grep -Fxq NEON_DONE global_metrics.log
    fi
    if ! grep -Fxq NEON_DONE detailed_route.log 2>/dev/null; then
        "$road" -no_init -exit -threads "${THREADS:-1}" -metrics detailed_route.json "$tools/grid_detailed_route.tcl" >detailed_route.log 2>&1
        grep -Fxq NEON_DONE detailed_route.log
    fi
    for corner in TT SS FF; do
        export ASAP7_CORNER=$corner
        if ! grep -Fxq NEON_DONE "sta_$corner.log" 2>/dev/null; then
            "$road" -no_init -exit -threads "${THREADS:-1}" -metrics "sta_$corner.json" "$tools/grid_sta.tcl" >"sta_$corner.log" 2>&1
            grep -Fxq NEON_DONE "sta_$corner.log"
        fi
    done
    PYTHONPATH="$tools" python3 - <<'PY'
from pathlib import Path
from asap7_metrics import read_metrics, merge_stage, write_metrics, PRE_ROUTE
metrics = read_metrics(Path("cts.json"))
merge_stage(metrics, Path("global_route.json"), "global_route", PRE_ROUTE)
write_metrics(Path("route_metrics.json"), metrics)
PY
    PYTHONPATH="$tools" python3 "$tools/asap7_metrics.py" "$out/metrics.json" route_metrics.json sta_TT.json sta_SS.json sta_FF.json --detailed-metrics detailed_route.json
    cp route_metrics.json "$out/route_metrics.json"
    cp detailed_route.json "$out/detailed_metrics.json"
    exit
fi
NEON_PLACED=$(realpath "$2")
export NEON_PLACED
key=$({ sha256sum "$NEON_PLACED" tools/{grid_checkpoint.tcl,grid_constraints.tcl,asap7_assets.sha256,asap7_openroad.tcl}; "$road" -version; } | sha256sum | cut -d' ' -f1)
mkdir -p "build/restart/$TOP/$key"
cd "build/restart/$TOP/$key"
phase() {
    local name=$1 script=$2
    export NEON_PHASE=$name
    echo "Running $name in $PWD"
    "$road" -no_init -exit -threads "${THREADS:-1}" -metrics "$name.json" "$tools/$script" >"$name.log" 2>&1 || {
        tail -30 "$name.log" >&2
        return 1
    }
    grep -Fxq NEON_DONE "$name.log"
}
if ! sha256sum --status -c cts.sha256 2>/dev/null; then
    phase cts grid_checkpoint.tcl
    sha256sum cts.json cts.odb >cts.sha256
fi
if ! sha256sum --status -c global.sha256 2>/dev/null; then
    if [[ -s global.odb && -s route.guide ]]; then
        export NEON_PHASE=global_route
        "$road" -no_init -exit -threads "${THREADS:-1}" -metrics global_route.json "$tools/grid_global_metrics.tcl" >global_metrics.log 2>&1
        grep -Fxq NEON_DONE global_metrics.log
        sha256sum global_route.json global.odb route.guide cts.odb >global.sha256
    else
        phase global_route grid_checkpoint.tcl
        sha256sum global_route.json global.odb route.guide cts.odb >global.sha256
    fi
fi
PYTHONPATH="$tools" python3 - <<'PY'
from pathlib import Path
from asap7_metrics import read_metrics, merge_stage, write_metrics, PRE_ROUTE
metrics = read_metrics(Path('cts.json'))
merge_stage(metrics, Path('global_route.json'), 'global_route', PRE_ROUTE)
write_metrics(Path('global_metrics.json'), metrics)
PY
phase detailed_route grid_detailed_route.tcl
for corner in TT SS FF; do
    export ASAP7_CORNER=$corner
    phase "sta_$corner" grid_sta.tcl
done
python3 "$tools/asap7_metrics.py" "$out/metrics.json" --detailed-metrics detailed_route.json global_metrics.json sta_{TT,SS,FF}.json
